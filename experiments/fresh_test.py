"""
A one-shot final test of the models the app ships, on later Lichess months.

Nothing is retrained, tuned or changed. The three shipped predictors are
loaded as they are and scored once on the test positions built by
big_data_tools.build_parts (20,000 games from September 2021):

    (a) models/pregame_model_kaggle.joblib: the first pre-game model, rating gap only
    (b) live_model_with_ratings.joblib
    (c) live_model_position_only.joblib

The training parts (May and June 2021) are only summarised here, for a
later experiment; no model sees them.

Run it with:  python -m experiments.fresh_test
Writes docs/results/fresh_test_results.csv and docs/results/fresh_test_curve.png.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from experiments.general_experiments import (
    CLASSES, calibration_table, model_proba, multiclass_brier, multiclass_log_loss,
    paired_bootstrap, per_game_log_loss,
)
from chess_app.live_model_tools import load_bundle, ordered_features
from chess_app.paths import KAGGLE_PREGAME_MODEL, RESULTS_DIR

TRAIN_DIR = Path("data/biglichess/train_parts")
TEST_DIR = Path("data/biglichess/test_parts")
KAGGLE_RESULTS = RESULTS_DIR / "live_model_results.csv"
KAGGLE_CACHE = Path("data/live_features.csv")
RESULTS_PATH = RESULTS_DIR / "fresh_test_results.csv"
CURVE_PATH = RESULTS_DIR / "fresh_test_curve.png"
BANDS = [("5 to 20", 5, 20), ("25 to 40", 25, 40), ("45 to 60", 45, 60),
         ("65 to 90", 65, 90), ("95 to 120", 95, 120)]
MODELS = ["(a) pre-game, rating gap", "(b) live, with ratings", "(c) live, position only"]
# Okabe-Ito colours (colour-blind safe), plus a marker and line style each.
STYLE = {MODELS[0]: ("#E69F00", "s", "--"), MODELS[1]: ("#0072B2", "o", "-"),
         MODELS[2]: ("#009E73", "^", ":")}


def load_parts(folder):
    paths = sorted(Path(folder).glob("*.parquet"))
    if not paths:
        raise SystemExit(f"STOP: no parquet parts in {folder}.")
    return pd.concat((pd.read_parquet(p) for p in paths), ignore_index=True)


def summarise(name, rows):
    """Games, positions, shares and rating-gap percentiles of one set."""
    games = rows.drop_duplicates("game_idx")
    gap = games["rating_diff"]
    print(f"\n=== {name} ===")
    print(f"games {len(games)}, positions {len(rows)}, months {sorted(games['month'].unique())}")
    print("time groups:", games["time_group"].value_counts(normalize=True).round(3).to_dict())
    print(f"ends on time: {games['ends_on_time'].mean():.1%}")
    print("results:", games["winner"].value_counts(normalize=True).round(3).to_dict())
    print(f"rating gap (white minus black): 5th {gap.quantile(.05):.0f}, "
          f"median {gap.median():.0f}, 95th {gap.quantile(.95):.0f}")


def expected_calibration_error(p_white, is_white):
    """Mean |predicted - actual| over 5 equal-count bins of P(white wins), as in the experiment."""
    table = calibration_table(p_white, is_white)
    return float((table["games"] * (table["mean_predicted"] - table["mean_actual"]).abs()).sum()
                 / table["games"].sum())


def predict_all(rows, bundle, pre_game):
    """Probabilities in CLASSES order (black, draw, white) for each model."""
    meta = bundle["meta"]
    if [meta["classes"][str(i)] for i in range(3)] != CLASSES:
        raise SystemExit("STOP: the live models' label order is not black, draw, white.")
    proba = {MODELS[0]: model_proba(pre_game, pd.DataFrame({"rating_diff": rows["rating_diff"]}))}
    for name, key, features in ((MODELS[1], "with_ratings", "features_with_ratings"),
                                (MODELS[2], "position_only", "features_position_only")):
        model = bundle[key]
        proba[name] = model_proba(model, ordered_features(rows, meta[features], model))
    return proba


def slice_scores(y, p):
    """Log loss, Brier, accuracy and calibration error for one slice."""
    predicted = np.array(CLASSES)[p.argmax(axis=1)]
    return {"log_loss": multiclass_log_loss(y, p), "brier": multiclass_brier(y, p),
            "accuracy": float((predicted == y).mean()),
            "ece": expected_calibration_error(p[:, CLASSES.index("white")], y == "white")}


def per_row_brier(y, p):
    one_hot = (np.asarray(y)[:, None] == np.array(CLASSES)[None, :]).astype(float)
    return ((p - one_hot) ** 2).sum(axis=1)


def kaggle_pre_game(pre_game):
    """The pre-game model on the Kaggle test positions, if the cache is here."""
    if not KAGGLE_CACHE.exists():
        return None
    from experiments.general_experiments import split_like_original
    from chess_app.inplay_tools import split_rows
    from experiments.live_model_experiments import load_games
    games, _ = load_games()
    dev_games, test_games = split_like_original(games)
    _, test = split_rows(pd.read_csv(KAGGLE_CACHE), dev_games.index, test_games.index)
    p = model_proba(pre_game, pd.DataFrame({"rating_diff": test["rating_diff"]}))
    return slice_scores(test["winner"].to_numpy(), p) | {"n_positions": len(test)}


def chart(rows, proba, y):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plies = sorted(rows["ply"].unique())
    by = rows["ply"].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 5), dpi=130)
    for name in MODELS:
        colour, marker, line = STYLE[name]
        losses = [multiclass_log_loss(y[by == p], proba[name][by == p]) for p in plies]
        # Each line has its own colour, marker and line style, and the legend
        # names it, so nothing depends on colour alone.
        ax.plot(plies, losses, color=colour, marker=marker, linestyle=line, linewidth=2,
                markersize=6, label=name)
    ax.set_xlabel("Ply (half-moves played)")
    ax.set_ylabel("Log loss (lower is better)")
    ax.set_title("Shipped models on new games (Lichess, September 2021): log loss by ply")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    ax.set_xlim(0, max(plies) + 10)
    fig.text(0.01, 0.01, "Fewer games reach the later plies, so later points rest on fewer games.",
             fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(CURVE_PATH)
    print(f"\nSaved {CURVE_PATH}")


def main():
    pd.set_option("display.width", 220)
    train, test = load_parts(TRAIN_DIR), load_parts(TEST_DIR)
    summarise("TRAIN (May and June 2021; not used by any model here)", train)
    summarise("TEST (September 2021)", test)
    overlap_ids = set(train["game_idx"]) & set(test["game_idx"])
    overlap_months = set(train["month"]) & set(test["month"])
    print(f"\noverlap between train and test: {len(overlap_ids)} game_idx, months {sorted(overlap_months)}")
    if overlap_ids or overlap_months:
        raise SystemExit("STOP: train and test overlap.")

    test = test[test["ply"].between(5, 120)].reset_index(drop=True)
    y = test["winner"].to_numpy()
    bundle = load_bundle()
    proba = predict_all(test, bundle, joblib.load(KAGGLE_PREGAME_MODEL))

    # --- Scores by slice ------------------------------------------------------
    test["band"] = pd.cut(test["ply"], [0, 20, 40, 60, 90, 120], labels=[b for b, _, _ in BANDS])
    slices = [("overall", "all", np.ones(len(test), bool))]
    slices += [("ply band", b, (test["band"] == b).to_numpy()) for b, _, _ in BANDS]
    slices += [("time group", g, (test["time_group"] == g).to_numpy())
               for g in ("bullet", "blitz", "rapid", "classical")]
    slices += [("termination", "ends on time", test["ends_on_time"].to_numpy()),
               ("termination", "does not end on time", ~test["ends_on_time"].to_numpy())]
    out = []
    for slice_type, label, mask in slices:
        if mask.sum() == 0:
            continue
        for name in MODELS:
            out.append({"dataset": "fresh 2021-09", "slice_type": slice_type, "slice": label,
                        "model": name, "n_positions": int(mask.sum()),
                        "n_games": int(test.loc[mask, "game_idx"].nunique()),
                        **slice_scores(y[mask], proba[name][mask])})
    table = pd.DataFrame(out)
    print("\n=== Fresh test, September 2021 (positions at plies 5 to 120) ===")
    print(table.drop(columns="dataset").round(4).to_string(index=False))

    # --- Paired bootstrap by game, (b) minus (a) ---------------------------------
    per_game = pd.DataFrame({"game": test["game_idx"]})
    for name in MODELS[:2]:
        per_game[f"ll {name}"] = per_game_log_loss(y, proba[name])
        per_game[f"br {name}"] = per_row_brier(y, proba[name])
    per_game = per_game.groupby("game").mean()
    print("\n=== Paired bootstrap by game (1,000 resamples), (b) minus (a) ===")
    for metric, prefix in (("log loss", "ll"), ("Brier", "br")):
        r = paired_bootstrap(per_game[f"{prefix} {MODELS[1]}"].to_numpy(),
                             per_game[f"{prefix} {MODELS[0]}"].to_numpy())
        print(f"{metric}: {r['mean_diff']:+.4f} (95% range {r['low']:+.4f} to {r['high']:+.4f}; "
              "negative = the live model is better)")
        out.append({"dataset": "fresh 2021-09", "slice_type": "bootstrap (b) minus (a)",
                    "slice": metric, "model": "(b) minus (a)", "n_games": len(per_game),
                    "diff": r["mean_diff"], "diff_low": r["low"], "diff_high": r["high"]})

    # --- Share of the total loss from games that end on time ----------------------
    print("\n=== Share of the total log loss from games that end on time ===")
    on_time = test["ends_on_time"].to_numpy()
    print(f"(these games are {on_time.mean():.1%} of positions)")
    for name in MODELS:
        loss = per_game_log_loss(y, proba[name])
        share = loss[on_time].sum() / loss.sum()
        print(f"{name}: {share:.1%}")
        out.append({"dataset": "fresh 2021-09", "slice_type": "share of total log loss",
                    "slice": "ends on time", "model": name, "diff": share})

    # --- Kaggle test set next to the fresh overall numbers -------------------------
    kaggle = pd.read_csv(KAGGLE_RESULTS)
    kaggle = kaggle[kaggle["ply_bucket"] == "overall"].set_index("model")
    pre = kaggle_pre_game(joblib.load(KAGGLE_PREGAME_MODEL))
    print("\n=== Kaggle test set (2016 to 2017 games) against the fresh test (September 2021) ===")
    compare = []
    for name, kaggle_name in zip(MODELS, [None, "GB with ratings", "GB position only"]):
        fresh = table[(table["slice_type"] == "overall") & (table["model"] == name)].iloc[0]
        if kaggle_name is not None:
            k = kaggle.loc[kaggle_name]
            k_scores = {"log_loss": k["log_loss"], "brier": k["brier"], "accuracy": k["accuracy"]}
        else:
            k_scores = pre or {"log_loss": np.nan, "brier": np.nan, "accuracy": np.nan}
        compare.append({"model": name, "kaggle log loss": k_scores["log_loss"],
                        "fresh log loss": fresh["log_loss"], "kaggle Brier": k_scores["brier"],
                        "fresh Brier": fresh["brier"], "kaggle accuracy": k_scores["accuracy"],
                        "fresh accuracy": fresh["accuracy"]})
        for metric in ("log_loss", "brier", "accuracy"):
            out.append({"dataset": "kaggle test (positions)", "slice_type": "overall", "slice": "all",
                        "model": name, metric: k_scores[metric]})
    print(pd.DataFrame(compare).round(4).to_string(index=False))
    print("(Kaggle numbers for (b) and (c) come from docs/results/live_model_results.csv; for (a) they are "
          "computed here on the same Kaggle test positions.)")

    results = pd.DataFrame(out)
    results = results.groupby(["dataset", "slice_type", "slice", "model"], sort=False,
                              as_index=False).first()
    results.round(4).to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved {RESULTS_PATH}")
    chart(test, proba, y)


if __name__ == "__main__":
    main()
