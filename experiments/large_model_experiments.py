"""
Larger live models, trained on the big Lichess training set (May and June
2021) and tested once on a fresh month (October 2021).

The script runs in stages, so the final test month is never scored before
the models are fixed:

    python -m experiments.large_model_experiments build    # step 1: sample October 2021
    python -m experiments.large_model_experiments select   # step 3: grid on May, validate on June
    python -m experiments.large_model_experiments refit    # step 4: refit on May plus June, save
    python -m experiments.large_model_experiments final    # steps 5 to 7: the one final test

Every feature is known before or during the game. The result, the way the
game ended (ends_on_time, termination) and the dataset's rating-change
columns are never used as features.

Writes models/live_model_large_*.joblib, files under
data/biglichess/, docs/results/large_model_results.csv and docs/results/large_model_curve.png.
"""

import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.general_experiments import (
    CLASSES, calibration_table, model_proba, multiclass_brier, multiclass_log_loss,
    paired_bootstrap, per_game_log_loss,
)
from chess_app.live_model_tools import load_bundle, ordered_features, rows_at_plies
from chess_app.paths import KAGGLE_PREGAME_MODEL, MODELS_DIR, RESULTS_DIR

DATA = Path("data/biglichess")
TRAIN_DIR = DATA / "train_parts"
SEPT_DIR = DATA / "test_parts"
OCT_DIR = DATA / "test_oct_parts"
SELECTION_FILE = DATA / "large_model_selection.json"
REFIT_FILE = DATA / "large_model_refit.json"
RESULTS_PATH = RESULTS_DIR / "large_model_results.csv"
CURVE_PATH = RESULTS_DIR / "large_model_curve.png"
MODEL_FILES = {"with_ratings": MODELS_DIR / "live_model_large_with_ratings.joblib",
               "with_time": MODELS_DIR / "live_model_large_with_time_control.joblib",
               "position_only": MODELS_DIR / "live_model_large_position_only.joblib"}

LABELS = {"black": 0, "draw": 1, "white": 2}       # numeric labels, same order as CLASSES
assert [k for k, _ in sorted(LABELS.items(), key=lambda kv: kv[1])] == CLASSES
MIN_PLY, MAX_PLY = 5, 120
SEED = 42

# Never features: the result, how the game ended, ids, and post-game values.
FORBIDDEN = {"winner", "result", "Result", "ends_on_time", "termination", "Termination",
             "WhiteRatingDiff", "BlackRatingDiff", "game_idx", "game_index", "month",
             "board_fen", "time_group"}
TIME_COLUMNS = ["tc_bullet", "tc_blitz", "tc_rapid"]     # classical (and unknown) = all zero

GRID = [{"learning_rate": lr, "max_leaf_nodes": leaves}
        for lr in (0.05, 0.1) for leaves in (31, 63)]
FIXED = {"min_samples_leaf": 100, "max_iter": 800, "early_stopping": False,
         "random_state": SEED}

BANDS = [("5 to 20", 5, 20), ("25 to 40", 25, 40), ("45 to 60", 45, 60),
         ("65 to 90", 65, 90), ("95 to 120", 95, 120)]
RUY_LOPEZ = "1.e4 e5 2.Nf3 Nc6 3.Bb5 a6 4.Ba4 Nf6 5.O-O Be7"


# --- Data ---------------------------------------------------------------------------

def variants():
    """The feature columns of each variant, from the shipped models' metadata."""
    meta = json.loads((MODELS_DIR / "live_model_meta.json").read_text(encoding="utf-8"))
    out = {"with_ratings": list(meta["features_with_ratings"]),
           "with_time": list(meta["features_with_ratings"]) + TIME_COLUMNS,
           "position_only": list(meta["features_position_only"])}
    for name, columns in out.items():
        bad = FORBIDDEN.intersection(columns)
        if bad or any("diff" in c.lower() and c != "rating_diff" for c in columns):
            raise SystemExit(f"STOP: variant {name} has a forbidden column: {bad}")
    assert not {"rating_diff", "white_rating", "black_rating"} & set(out["position_only"])
    assert "ply" in out["position_only"] and not set(TIME_COLUMNS) & set(out["with_ratings"])
    return out


def load_parts(folder, columns=None):
    paths = sorted(Path(folder).glob("*.parquet"))
    if not paths:
        raise SystemExit(f"STOP: no parquet parts in {folder}.")
    rows = pd.concat((pd.read_parquet(p, columns=columns) for p in paths), ignore_index=True)
    rows = rows[rows["ply"].between(MIN_PLY, MAX_PLY)].reset_index(drop=True)
    for group, column in zip(("bullet", "blitz", "rapid"), TIME_COLUMNS):
        rows[column] = (rows["time_group"] == group).astype(float)
    return rows


def needed_columns():
    names = sorted({c for cols in variants().values() for c in cols} - set(TIME_COLUMNS))
    return names + ["winner", "game_idx", "month", "time_group", "ends_on_time"]


def month_of(game_idx):
    """The month encoded in game_idx (202105000123 -> "2021-05")."""
    code = (np.asarray(game_idx) // 1_000_000).astype(int)
    return pd.Series([f"{c // 100}-{c % 100:02d}" for c in code])


def numeric_labels(rows):
    return rows["winner"].map(LABELS).to_numpy()


# --- Step 1: build the October test month ---------------------------------------------

def build():
    os.environ.setdefault("HF_HOME", str(DATA / ".cache"))
    from experiments.big_data_tools import DOWNLOAD, build_parts
    start = time.perf_counter()
    build_parts("test", "2021-10", 20000, 31, OCT_DIR, max_bytes=1.5e9)
    print(f"Built in {time.perf_counter() - start:.0f} s, {DOWNLOAD['bytes'] / 1e6:.0f} MB read")

    # Only ids and months are compared here. Nothing is scored on October yet.
    ids = {}
    for name, folder in (("train", TRAIN_DIR), ("September test", SEPT_DIR), ("October test", OCT_DIR)):
        parts = pd.concat(pd.read_parquet(p, columns=["game_idx", "month", "time_group",
                                                      "ends_on_time"])
                          for p in sorted(folder.glob("*.parquet")))
        games = parts.drop_duplicates("game_idx")
        ids[name] = (set(games["game_idx"]), set(games["month"]))
        print(f"{name}: {len(games)} games, {len(parts)} positions, months {sorted(ids[name][1])}")
    octo_ids, octo_months = ids["October test"]
    for other in ("train", "September test"):
        shared_ids = octo_ids & ids[other][0]
        shared_months = octo_months & ids[other][1]
        print(f"October against {other}: {len(shared_ids)} shared games, "
              f"shared months {sorted(shared_months)}")
        if shared_ids or shared_months:
            raise SystemExit("STOP: the October test overlaps another set.")


# --- Step 3: model selection on validation only ----------------------------------------

def staged_log_loss(model, X, y):
    """Validation log loss after each boosting iteration (classes_ must be 0, 1, 2)."""
    if list(model.classes_) != [0, 1, 2]:
        raise SystemExit(f"STOP: unexpected class order {model.classes_}.")
    rows = np.arange(len(y))
    losses = []
    for proba in model.staged_predict_proba(X):
        losses.append(float(-np.log(np.clip(proba[rows, y], 1e-15, 1)).mean()))
    return np.array(losses)


def select():
    columns = variants()
    for name, cols in columns.items():
        print(f"{name} ({len(cols)} columns): {', '.join(cols)}")
    rows = load_parts(TRAIN_DIR, needed_columns())
    from_id = month_of(rows["game_idx"])
    if not (from_id == rows["month"]).all():
        raise SystemExit("STOP: month column and game_idx disagree.")
    train, valid = rows[from_id == "2021-05"], rows[from_id == "2021-06"]
    if set(train["game_idx"]) & set(valid["game_idx"]):
        raise SystemExit("STOP: a game is in both May and June.")
    print(f"\nTrain (May): {train['game_idx'].nunique()} games, {len(train)} positions")
    print(f"Validation (June): {valid['game_idx'].nunique()} games, {len(valid)} positions")
    y_train, y_valid = numeric_labels(train), numeric_labels(valid)

    table = []
    for variant, cols in columns.items():
        X_train, X_valid = train[cols].astype(float), valid[cols].astype(float)
        for setting in GRID:
            start = time.perf_counter()
            model = HistGradientBoostingClassifier(**setting, **FIXED).fit(X_train, y_train)
            losses = staged_log_loss(model, X_valid, y_valid)
            best = int(losses.argmin())
            table.append({"variant": variant, **setting, "best_iter": best + 1,
                          "valid_log_loss": float(losses[best]),
                          "valid_log_loss_at_800": float(losses[-1]),
                          "fit_seconds": round(time.perf_counter() - start)})
            print(f"  {variant:14s} lr {setting['learning_rate']:<4} leaves {setting['max_leaf_nodes']:<3} "
                  f"best iter {best + 1:>3}  log loss {losses[best]:.4f}  (at 800: {losses[-1]:.4f})  "
                  f"{table[-1]['fit_seconds']} s", flush=True)
    table = pd.DataFrame(table)
    chosen = table.loc[table.groupby("variant", sort=False)["valid_log_loss"].idxmin()]
    print("\n=== Validation log loss (train May, validate June) ===")
    print(table.round(4).to_string(index=False))
    print("\n=== Chosen setting per variant ===")
    print(chosen.round(4).to_string(index=False))
    SELECTION_FILE.write_text(json.dumps({"columns": columns, "grid": table.to_dict("records"),
                                          "chosen": chosen.to_dict("records")}, indent=1),
                              encoding="utf-8")
    print(f"\nSaved {SELECTION_FILE}")


# --- Step 4: refit on May plus June ----------------------------------------------------

def refit():
    selection = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
    rows = load_parts(TRAIN_DIR, needed_columns())
    y = numeric_labels(rows)
    print(f"Refit on May plus June: {rows['game_idx'].nunique()} games, {len(rows)} positions")
    info = []
    for chosen in selection["chosen"]:
        variant, cols = chosen["variant"], selection["columns"][chosen["variant"]]
        settings = {**FIXED, "learning_rate": chosen["learning_rate"],
                    "max_leaf_nodes": int(chosen["max_leaf_nodes"]), "max_iter": int(chosen["best_iter"])}
        start = time.perf_counter()
        model = HistGradientBoostingClassifier(**settings).fit(rows[cols].astype(float), y)
        seconds = time.perf_counter() - start
        assert list(model.classes_) == [0, 1, 2] and list(model.feature_names_in_) == cols
        joblib.dump(model, MODEL_FILES[variant])
        info.append({"variant": variant, "settings": settings, "train_seconds": round(seconds, 1),
                     "file": MODEL_FILES[variant].name})
        print(f"  {variant}: {settings['max_iter']} iterations, lr {settings['learning_rate']}, "
              f"leaves {settings['max_leaf_nodes']}, trained in {seconds:.0f} s -> {MODEL_FILES[variant]}",
              flush=True)
    REFIT_FILE.write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"Saved {REFIT_FILE}")


# --- Step 5 to 7: the final test ---------------------------------------------------------

MODELS = ["shipped pre-game (rating gap)", "shipped live, with ratings", "shipped live, position only",
          "large, with ratings", "large, with time control", "large, position only"]
# Okabe-Ito colours (colour-blind safe). Shipped models dashed, new models solid,
# and every line has its own marker.
STYLE = {MODELS[0]: ("#E69F00", "s", "--"), MODELS[1]: ("#56B4E9", "o", "--"),
         MODELS[2]: ("#009E73", "^", "--"), MODELS[3]: ("#0072B2", "o", "-"),
         MODELS[4]: ("#D55E00", "D", "-"), MODELS[5]: ("#000000", "v", "-")}


def expected_calibration_error(p_white, is_white):
    """Mean |predicted - actual| over 5 equal-count bins of P(white wins), as before."""
    table = calibration_table(p_white, is_white)
    return float((table["games"] * (table["mean_predicted"] - table["mean_actual"]).abs()).sum()
                 / table["games"].sum())


def slice_scores(y, p):
    predicted = np.array(CLASSES)[p.argmax(axis=1)]
    return {"log_loss": multiclass_log_loss(y, p), "brier": multiclass_brier(y, p),
            "accuracy": float((predicted == y).mean()),
            "ece": expected_calibration_error(p[:, CLASSES.index("white")], y == "white")}


def per_row_brier(y, p):
    one_hot = (np.asarray(y)[:, None] == np.array(CLASSES)[None, :]).astype(float)
    return ((p - one_hot) ** 2).sum(axis=1)


def load_large_models(columns):
    models = {}
    for variant, path in MODEL_FILES.items():
        model = joblib.load(path)
        if list(model.classes_) != [0, 1, 2]:
            raise SystemExit(f"STOP: {path} has class order {model.classes_}.")
        if list(model.feature_names_in_) != columns[variant]:
            raise SystemExit(f"STOP: {path} was trained on different columns.")
        models[variant] = model
    return models


def predict_all(rows, bundle, pre_game, large, columns):
    """Probabilities in CLASSES order (black, draw, white) for all six models."""
    meta = bundle["meta"]
    if [meta["classes"][str(i)] for i in range(3)] != CLASSES:
        raise SystemExit("STOP: the shipped live models' label order is not black, draw, white.")
    proba = {MODELS[0]: model_proba(pre_game, pd.DataFrame({"rating_diff": rows["rating_diff"]}))}
    for name, key, features in ((MODELS[1], "with_ratings", "features_with_ratings"),
                                (MODELS[2], "position_only", "features_position_only")):
        proba[name] = model_proba(bundle[key], ordered_features(rows, meta[features], bundle[key]))
    for name, variant in zip(MODELS[3:], ("with_ratings", "with_time", "position_only")):
        model = large[variant]
        proba[name] = model_proba(model, ordered_features(rows, columns[variant], model).astype(float))
    for name, p in proba.items():
        assert p.shape[1] == 3 and np.allclose(p.sum(axis=1), 1), name
    return proba


def extremes(bundle, large, columns):
    """P(Black) at ply 6 of the Ruy Lopez, White 1500, Black 1200 to 2100."""
    print(f"\n=== Ruy Lopez ({RUY_LOPEZ}), after ply 6, White rated 1500 ===")
    out = []
    for black in (1200, 1500, 1800, 2100):
        row = pd.DataFrame(rows_at_plies(0, RUY_LOPEZ, {"white_rating": 1500, "black_rating": black}, [6]))
        shipped = model_proba(bundle["with_ratings"],
                              ordered_features(row, bundle["meta"]["features_with_ratings"],
                                               bundle["with_ratings"]))[0]
        new = model_proba(large["with_ratings"],
                          ordered_features(row, columns["with_ratings"], large["with_ratings"]).astype(float))[0]
        b = CLASSES.index("black")
        print(f"  Black {black}: P(Black) shipped {shipped[b]:.3f}, large {new[b]:.3f}")
        for name, p in ((MODELS[1], shipped), (MODELS[3], new)):
            out.append({"dataset": "Ruy Lopez ply 6, White 1500", "slice_type": "P(black)",
                        "slice": f"Black {black}", "model": name, "p_black": p[b],
                        "p_draw": p[CLASSES.index("draw")], "p_white": p[CLASSES.index("white")]})
    return out


def chart(rows, proba, y):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plies = sorted(rows["ply"].unique())
    by = rows["ply"].to_numpy()
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=130)
    for name in MODELS:
        colour, marker, line = STYLE[name]
        losses = [multiclass_log_loss(y[by == p], proba[name][by == p]) for p in plies]
        ax.plot(plies, losses, color=colour, marker=marker, linestyle=line, linewidth=2,
                markersize=6, label=name)
    ax.set_xlabel("Ply (half-moves played)")
    ax.set_ylabel("Log loss (lower is better)")
    ax.set_title("Final test on new games (Lichess, October 2021): log loss by ply")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, ncol=2)
    ax.set_xlim(0, max(plies) + 5)
    fig.text(0.01, 0.01, "Dashed: models the app ships. Solid: larger models trained on May and June 2021. "
             "Later plies rest on fewer games.", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(CURVE_PATH)
    print(f"\nSaved {CURVE_PATH}")


def final():
    columns = variants()
    selection = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
    refit_info = json.loads(REFIT_FILE.read_text(encoding="utf-8"))
    bundle = load_bundle()
    large = load_large_models(columns)
    pre_game = joblib.load(KAGGLE_PREGAME_MODEL)

    test = load_parts(OCT_DIR)
    if set(test["month"]) != {"2021-10"}:
        raise SystemExit("STOP: the final test set is not October 2021.")
    y = test["winner"].to_numpy()
    proba = predict_all(test, bundle, pre_game, large, columns)
    print(f"FINAL TEST, October 2021: {test['game_idx'].nunique()} games, {len(test)} positions "
          f"(plies {MIN_PLY} to {MAX_PLY})")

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
            out.append({"dataset": "final test 2021-10", "slice_type": slice_type, "slice": label,
                        "model": name, "n_positions": int(mask.sum()),
                        "n_games": int(test.loc[mask, "game_idx"].nunique()),
                        **slice_scores(y[mask], proba[name][mask])})
    table = pd.DataFrame(out)
    show = table.drop(columns="dataset").round(4)
    for slice_type in show["slice_type"].unique():
        print(f"\n--- {slice_type} ---")
        print(show[show["slice_type"] == slice_type].drop(columns="slice_type").to_string(index=False))

    # Paired bootstrap by game.
    per_game = pd.DataFrame({"game": test["game_idx"]})
    for name in (MODELS[1], MODELS[3], MODELS[4]):
        per_game[f"ll {name}"] = per_game_log_loss(y, proba[name])
        per_game[f"br {name}"] = per_row_brier(y, proba[name])
    per_game = per_game.groupby("game").mean()
    print(f"\n=== Paired bootstrap by game ({len(per_game)} games, 1,000 resamples) ===")
    for a, b in ((MODELS[3], MODELS[1]), (MODELS[4], MODELS[3])):
        for metric, prefix in (("log loss", "ll"), ("Brier", "br")):
            r = paired_bootstrap(per_game[f"{prefix} {a}"].to_numpy(), per_game[f"{prefix} {b}"].to_numpy())
            print(f"{a} minus {b}, {metric}: {r['mean_diff']:+.4f} "
                  f"(95% range {r['low']:+.4f} to {r['high']:+.4f}; negative = the first is better)")
            out.append({"dataset": "final test 2021-10", "slice_type": "bootstrap", "slice": metric,
                        "model": f"{a} minus {b}", "n_games": len(per_game),
                        "diff": r["mean_diff"], "diff_low": r["low"], "diff_high": r["high"]})

    out += extremes(bundle, large, columns)

    # The model selection and refit, for the record.
    for row in selection["grid"]:
        out.append({"dataset": "validation 2021-06 (train 2021-05)", "slice_type": "grid",
                    "slice": f"lr {row['learning_rate']}, leaves {row['max_leaf_nodes']}",
                    "model": row["variant"], "log_loss": row["valid_log_loss"],
                    "best_iter": row["best_iter"], "log_loss_at_800": row["valid_log_loss_at_800"]})
    for row in refit_info:
        out.append({"dataset": "refit 2021-05 and 2021-06", "slice_type": "chosen setting",
                    "slice": f"lr {row['settings']['learning_rate']}, leaves {row['settings']['max_leaf_nodes']}",
                    "model": row["variant"], "best_iter": row["settings"]["max_iter"],
                    "train_seconds": row["train_seconds"]})

    results = pd.DataFrame(out)
    results.round(4).to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved {RESULTS_PATH}")
    chart(test, proba, y)


if __name__ == "__main__":
    stages = {"build": build, "select": select, "refit": refit, "final": final}
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        raise SystemExit(f"Usage: python -m experiments.large_model_experiments {{{'|'.join(stages)}}}")
    pd.set_option("display.width", 240)
    stages[sys.argv[1]]()
