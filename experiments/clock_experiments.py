"""
Do clock features help the live model?

The same Lichess games as the large models (train: 50,000 games from May
2021, seed 11, and 50,000 from June 2021, seed 12; final test: 20,000 from
October 2021, seed 31) are sampled again, this time keeping the clock
comments, and the clock features of clock_tools are added to the live
features. The script runs in stages, so October is scored only once, after
the models are fixed:

    python -m experiments.clock_experiments build 2021-05   # resumable; also 2021-06 and 2021-10
    python -m experiments.clock_experiments check           # live features equal the earlier cache
    python -m experiments.clock_experiments select          # train May, validate June
    python -m experiments.clock_experiments refit           # refit on May plus June, save the models
    python -m experiments.clock_experiments final           # the one final test, and the private check

Every feature is known at the ply it describes. The result and the way the
game ended are never features. The private PGN (PRIVATE_PGN, otherwise the
single .pgn in data/) is used only for aggregate scores; no name, id or path
is printed or saved.

Writes data/biglichess/clock_parts/, data/biglichess/clock_*.json,
models/live_model_clock_*.joblib, docs/results/clock_results.csv and
docs/results/clock_curve.png.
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

from experiments.big_data_tools import (
    DOWNLOAD, build_rows, count_plies, hf_filesystem, month_offset, month_shards, sample_games,
)
from chess_app.clock_tools import CLOCK_FEATURES, clock_rows, has_clocks, parse_clocks
from experiments.general_experiments import CLASSES, model_proba, paired_bootstrap, per_game_log_loss
from chess_app.inplay_tools import feature_groups
from experiments.large_model_experiments import (
    BANDS, MODEL_FILES as LARGE_FILES, OCT_DIR, TIME_COLUMNS, TRAIN_DIR, expected_calibration_error,
    per_row_brier, slice_scores, variants as large_variants,
)
from chess_app.live_model_tools import ordered_features
from chess_app.paths import MODELS_DIR, RESULTS_DIR

DATA = Path("data/biglichess")
CLOCK_DIR = DATA / "clock_parts"
SELECTION_FILE = DATA / "clock_selection.json"
REFIT_FILE = DATA / "clock_refit.json"
RESULTS_PATH = RESULTS_DIR / "clock_results.csv"
CURVE_PATH = RESULTS_DIR / "clock_curve.png"
MODEL_FILES = {"a_ratings_clock": MODELS_DIR / "live_model_clock_with_ratings.joblib",
               "b_position_clock": MODELS_DIR / "live_model_clock_position_only.joblib",
               "c_ratings_clock_time": MODELS_DIR / "live_model_clock_with_time.joblib"}
SPLITS = {"2021-05": ("train", 50000, 11), "2021-06": ("train", 50000, 12),
          "2021-10": ("test", 20000, 31)}
CHUNK = 5000
MAX_BYTES = 1.4e9            # per run; the whole task must stay under 1.5 GB
MIN_PLY, MAX_PLY = 5, 120
LABELS = {"black": 0, "draw": 1, "white": 2}
SEED = 42
GRID = [{"learning_rate": 0.05, "max_leaf_nodes": leaves} for leaves in (31, 63)]
FIXED = {"min_samples_leaf": 100, "max_iter": 800, "early_stopping": False, "random_state": SEED}
FORBIDDEN = {"winner", "result", "Result", "ends_on_time", "termination", "Termination"}
LIVE_FEATURES = feature_groups()["P3"]

# Names used in the results file and the chart.
NAMES = {"large_with_ratings": "large, with ratings (no clock)",
         "large_position_only": "large, position only (no clock)",
         "a_ratings_clock": "(a) ratings + clock",
         "b_position_clock": "(b) position only + clock",
         "c_ratings_clock_time": "(c) ratings + clock + time group"}
# Okabe-Ito colours (colour-blind safe); models without clocks dashed, with clocks solid,
# and every line has its own marker.
STYLE = {"large_with_ratings": ("#56B4E9", "o", "--"), "large_position_only": ("#009E73", "^", "--"),
         "a_ratings_clock": ("#0072B2", "s", "-"), "b_position_clock": ("#D55E00", "v", "-"),
         "c_ratings_clock_time": ("#000000", "D", ":")}


def variants():
    """The feature columns of the three clock variants."""
    large = large_variants()
    out = {"a_ratings_clock": large["with_ratings"] + CLOCK_FEATURES,
           "b_position_clock": large["position_only"] + CLOCK_FEATURES,
           "c_ratings_clock_time": large["with_ratings"] + CLOCK_FEATURES + TIME_COLUMNS}
    for name, columns in out.items():
        if FORBIDDEN & set(columns) or len(set(columns)) != len(columns):
            raise SystemExit(f"STOP: variant {name} has a forbidden or repeated column.")
    assert not {"rating_diff", "white_rating", "black_rating"} & set(out["b_position_clock"])
    return out


# --- Step 4: build the parts -------------------------------------------------------------

def clock_table(games, rows):
    """Clock features for every (game_idx, ply) in rows, from the commented move text."""
    plies = rows.groupby("game_idx")["ply"].apply(list).to_dict()
    out = []
    for game in games.itertuples(index=False):
        if game.game_idx not in plies:
            continue
        if len(parse_clocks(game.movetext)) != count_plies(game.movetext):
            raise SystemExit("STOP: the clock parser and count_plies disagree on a game.")
        with_clock = has_clocks(game.movetext)
        for row in clock_rows(game.movetext, plies[game.game_idx], game.base_seconds,
                              game.increment_seconds):
            out.append({"game_idx": game.game_idx, **row, "game_has_clocks": with_clock,
                        "base_seconds": game.base_seconds})
    return pd.DataFrame(out)


def build(month):
    """Sample one month exactly as big_data_tools.build_parts did, plus the clock features."""
    if month not in SPLITS:
        raise SystemExit(f"Usage: python -m experiments.clock_experiments build {{{'|'.join(SPLITS)}}}")
    os.environ.setdefault("HF_HOME", str(DATA / ".cache"))
    split, n_games, seed = SPLITS[month]
    CLOCK_DIR.mkdir(parents=True, exist_ok=True)
    fs = hf_filesystem()
    shards = month_shards(month, fs)
    n_parts = -(-n_games // CHUNK)
    shuffled = [shards[i] for i in np.random.default_rng(seed).permutation(len(shards))]
    start_all = time.perf_counter()
    for part in range(n_parts):
        path = CLOCK_DIR / f"{split}_{month}_part{part:02d}.parquet"
        if path.exists():
            print(f"  {path.name} exists, skipped", flush=True)
            continue
        start, before = time.perf_counter(), DOWNLOAD["bytes"]
        size = min(CHUNK, n_games - part * CHUNK)
        games = sample_games(month, size, seed * 1000 + part, shards=shuffled[part::n_parts],
                             fs=fs, max_bytes=MAX_BYTES)
        games["game_idx"] = month_offset(month) + part * CHUNK + games["game_idx"]
        rows = build_rows(games)
        rows = rows.merge(clock_table(games, rows), on=["game_idx", "ply"], how="left",
                          validate="one_to_one")
        tmp = path.with_suffix(".tmp")
        rows.drop(columns="board_fen").to_parquet(tmp, index=False)
        tmp.replace(path)
        print(f"  {path.name}: {size} games, {len(rows)} positions, "
              f"{(DOWNLOAD['bytes'] - before) / 1e6:.0f} MB read, {time.perf_counter() - start:.0f} s "
              f"(total {time.perf_counter() - start_all:.0f} s, {DOWNLOAD['bytes'] / 1e6:.0f} MB)",
              flush=True)


def load(prefix, columns=None):
    paths = sorted(CLOCK_DIR.glob(f"{prefix}_*.parquet"))
    if not paths:
        raise SystemExit(f"STOP: no {prefix} parts in {CLOCK_DIR}.")
    rows = pd.concat((pd.read_parquet(p, columns=columns) for p in paths), ignore_index=True)
    rows = rows[rows["ply"].between(MIN_PLY, MAX_PLY)].reset_index(drop=True)
    for group, column in zip(("bullet", "blitz", "rapid"), TIME_COLUMNS):
        rows[column] = (rows["time_group"] == group).astype(float)
    return rows


def check():
    """The rebuilt games and live features must equal the earlier cache."""
    for prefix, old_dir in (("train", TRAIN_DIR), ("test", OCT_DIR)):
        keys = ["game_idx", "ply"]
        new = pd.concat(pd.read_parquet(p, columns=keys + LIVE_FEATURES)
                        for p in sorted(CLOCK_DIR.glob(f"{prefix}_*.parquet")))
        old = pd.concat(pd.read_parquet(p, columns=keys + LIVE_FEATURES)
                        for p in sorted(Path(old_dir).glob("*.parquet")))
        same_rows = len(new) == len(old) and set(new["game_idx"]) == set(old["game_idx"])
        print(f"{prefix}: {new['game_idx'].nunique()} games, {len(new)} positions "
              f"(earlier cache: {old['game_idx'].nunique()} games, {len(old)} positions); "
              f"same games and row count: {same_rows}")
        sample = new.sample(1000, random_state=0)
        merged = sample.merge(old, on=keys, how="left", suffixes=("", "_old"), indicator=True)
        found = (merged["_merge"] == "both").sum()
        a = merged[LIVE_FEATURES].to_numpy(float)
        b = merged[[f"{c}_old" for c in LIVE_FEATURES]].to_numpy(float)
        equal = np.array_equal(a, b, equal_nan=True)
        print(f"  1,000 random rows: {found} found in the earlier cache; "
              f"all {len(LIVE_FEATURES)} live features equal: {equal}")
        if not (same_rows and found == 1000 and equal):
            raise SystemExit("STOP: the rebuilt data differ from the earlier cache.")


# --- Step 5: select on June, refit on May plus June -----------------------------------

def numeric_labels(rows):
    return rows["winner"].map(LABELS).to_numpy()


def staged_log_loss(model, X, y):
    if list(model.classes_) != [0, 1, 2]:
        raise SystemExit(f"STOP: unexpected class order {model.classes_}.")
    rows = np.arange(len(y))
    return np.array([float(-np.log(np.clip(p[rows, y], 1e-15, 1)).mean())
                     for p in model.staged_predict_proba(X)])


def log_loss_numeric(model, X, y):
    p = model.predict_proba(X)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean())


def permutation_importance(model, X, y, columns, repeats=3):
    """Rise in June log loss when one clock column (or all of them) is shuffled."""
    rng = np.random.default_rng(SEED)
    base = log_loss_numeric(model, X, y)
    out = []
    for name, group in [(c, [c]) for c in columns] + [("all clock features", columns)]:
        rises = []
        for _ in range(repeats):
            shuffled = X.copy()
            order = rng.permutation(len(X))
            for c in group:                   # shuffled together, rows kept aligned
                shuffled[c] = X[c].to_numpy()[order]
            rises.append(log_loss_numeric(model, shuffled, y) - base)
        out.append({"feature": name, "rise": float(np.mean(rises)), "rise_sd": float(np.std(rises))})
    return out


def select():
    columns = variants()
    for name, cols in columns.items():
        print(f"{name} ({len(cols)} columns)")
    rows = load("train")
    train, valid = rows[rows["month"] == "2021-05"], rows[rows["month"] == "2021-06"]
    if set(train["game_idx"]) & set(valid["game_idx"]):
        raise SystemExit("STOP: a game is in both May and June.")
    print(f"Train (May): {train['game_idx'].nunique()} games, {len(train)} positions")
    print(f"Validation (June): {valid['game_idx'].nunique()} games, {len(valid)} positions")
    y_train, y_valid = numeric_labels(train), numeric_labels(valid)
    table, importance = [], []
    for variant, cols in columns.items():
        fitted = {}
        for setting in GRID:
            start = time.perf_counter()
            model = HistGradientBoostingClassifier(**setting, **FIXED).fit(train[cols].astype(float), y_train)
            losses = staged_log_loss(model, valid[cols].astype(float), y_valid)
            best = int(losses.argmin())
            fitted[setting["max_leaf_nodes"]] = best + 1
            table.append({"variant": variant, **setting, "best_iter": best + 1,
                          "valid_log_loss": float(losses[best]), "valid_log_loss_at_800": float(losses[-1]),
                          "fit_seconds": round(time.perf_counter() - start)})
            print(f"  {variant:21s} leaves {setting['max_leaf_nodes']:<3} best iter {best + 1:>3}  "
                  f"log loss {losses[best]:.4f}  (at 800: {losses[-1]:.4f})  {table[-1]['fit_seconds']} s",
                  flush=True)
        # Permutation importance on June, with the chosen setting fitted on May only.
        mine = [r for r in table if r["variant"] == variant]
        chosen = min(mine, key=lambda r: r["valid_log_loss"])
        model = HistGradientBoostingClassifier(**{**FIXED, "learning_rate": chosen["learning_rate"],
                                                  "max_leaf_nodes": chosen["max_leaf_nodes"],
                                                  "max_iter": chosen["best_iter"]})
        model.fit(train[cols].astype(float), y_train)
        for row in permutation_importance(model, valid[cols].astype(float), y_valid, CLOCK_FEATURES):
            importance.append({"variant": variant, **row})
            print(f"    shuffle {row['feature']:24s} June log loss +{row['rise']:.4f}", flush=True)
    table = pd.DataFrame(table)
    chosen = table.loc[table.groupby("variant", sort=False)["valid_log_loss"].idxmin()]
    print("\n=== Chosen setting per variant ===")
    print(chosen.round(4).to_string(index=False))
    SELECTION_FILE.write_text(json.dumps({"columns": columns, "grid": table.to_dict("records"),
                                          "chosen": chosen.to_dict("records"),
                                          "importance": importance}, indent=1), encoding="utf-8")
    print(f"Saved {SELECTION_FILE}")


def refit():
    selection = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
    rows = load("train")
    y = numeric_labels(rows)
    print(f"Refit on May plus June: {rows['game_idx'].nunique()} games, {len(rows)} positions")
    info = []
    for chosen in selection["chosen"]:
        variant, cols = chosen["variant"], selection["columns"][chosen["variant"]]
        settings = {**FIXED, "learning_rate": chosen["learning_rate"],
                    "max_leaf_nodes": int(chosen["max_leaf_nodes"]), "max_iter": int(chosen["best_iter"])}
        start = time.perf_counter()
        model = HistGradientBoostingClassifier(**settings).fit(rows[cols].astype(float), y)
        assert list(model.classes_) == [0, 1, 2] and list(model.feature_names_in_) == cols
        joblib.dump(model, MODEL_FILES[variant])
        info.append({"variant": variant, "settings": settings,
                     "train_seconds": round(time.perf_counter() - start, 1), "file": MODEL_FILES[variant].name})
        print(f"  {variant}: leaves {settings['max_leaf_nodes']}, {settings['max_iter']} iterations "
              f"-> {MODEL_FILES[variant]}", flush=True)
    REFIT_FILE.write_text(json.dumps(info, indent=1), encoding="utf-8")


# --- Step 6 to 8: the final test, the private check, the files --------------------------------

def load_models():
    """The two large models without clocks and the three clock models, checked."""
    large_cols, clock_cols = large_variants(), variants()
    models, columns = {}, {}
    for key, variant in (("large_with_ratings", "with_ratings"), ("large_position_only", "position_only")):
        models[key], columns[key] = joblib.load(LARGE_FILES[variant]), large_cols[variant]
    for key, path in MODEL_FILES.items():
        models[key], columns[key] = joblib.load(path), clock_cols[key]
    for key, model in models.items():
        if list(model.classes_) != [0, 1, 2] or list(model.feature_names_in_) != columns[key]:
            raise SystemExit(f"STOP: the {key} model does not match its columns or labels.")
    return models, columns


def predict(rows, models, columns):
    proba = {}
    for key, model in models.items():
        proba[key] = model_proba(model, ordered_features(rows, columns[key], model).astype(float))
        assert proba[key].shape[1] == 3 and np.allclose(proba[key].sum(axis=1), 1)
    return proba


def white_score(p):
    return p[:, CLASSES.index("white")] + 0.5 * p[:, CLASSES.index("draw")]


def coverage(rows, label):
    games = rows.drop_duplicates("game_idx")
    missing = rows[["white_clock", "black_clock"]].isna().any(axis=1)
    out = {"games_with_clocks": float(games["game_has_clocks"].mean()),
           "positions_clock_missing": float(missing.mean())}
    print(f"{label}: {games['game_has_clocks'].mean():.2%} of {len(games)} games have clocks; "
          f"{missing.mean():.2%} of {len(rows)} positions miss a clock")
    return out


def chart(rows, proba, y):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.general_experiments import multiclass_log_loss
    plies = sorted(rows["ply"].unique())
    by = rows["ply"].to_numpy()
    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=130)
    for key in NAMES:
        colour, marker, line = STYLE[key]
        losses = [multiclass_log_loss(y[by == p], proba[key][by == p]) for p in plies]
        ax.plot(plies, losses, color=colour, marker=marker, linestyle=line, linewidth=2,
                markersize=6, label=NAMES[key])
    ax.set_xlabel("Ply (half-moves played)")
    ax.set_ylabel("Log loss (lower is better)")
    ax.set_title("Clock features, final test (Lichess, October 2021): log loss by ply")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, ncol=2)
    ax.set_xlim(0, max(plies) + 5)
    fig.text(0.01, 0.01, "Dashed: large models without clocks. Solid or dotted: with clock features. "
             "Later plies rest on fewer games.", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(CURVE_PATH)
    print(f"Saved {CURVE_PATH}")


def private_check(models, columns):
    """Aggregate scores on the private Chess.com games, if the file is there."""
    from experiments.external_check import NO_FILE, find_pgn, read_games
    path = find_pgn()
    if path is None:
        print(NO_FILE)
        return []
    games, _ = read_games(path.read_text(encoding="utf-8", errors="replace"))
    games["base_seconds"] = games["base_minutes"] * 60
    share = float(games["movetext"].map(has_clocks).mean())
    print(f"\n=== One player's Chess.com games ===\n{len(games)} games; {share:.1%} have clock comments")
    out = [{"dataset": "Chess.com, one player", "slice_type": "clock coverage", "slice": "games",
            "n_games": len(games), "games_with_clocks": share}]
    if share < 0.5:
        print("Fewer than half have clocks: model (a) is not scored on them.")
        return out
    games = games[games["movetext"].map(has_clocks)].reset_index(drop=True)
    rows = build_rows(games)
    rows = rows[rows["ply"].between(MIN_PLY, MAX_PLY)].reset_index(drop=True)
    rows = rows.merge(clock_table(games, rows), on=["game_idx", "ply"], how="left", validate="one_to_one")
    missing = float(rows[["white_clock", "black_clock"]].isna().any(axis=1).mean())
    y = rows["winner"].to_numpy()
    real = float(np.select([y == "white", y == "draw"], [1.0, 0.5], 0.0).mean())
    keys = ["large_with_ratings", "a_ratings_clock"]
    proba = predict(rows, {k: models[k] for k in keys}, columns)
    print(f"Scored: {rows['game_idx'].nunique()} games with clocks, {len(rows)} positions "
          f"({missing:.2%} miss a clock); real White score {real:.3f}")
    per_game = pd.DataFrame({"game": rows["game_idx"]})
    for key in keys:
        s = slice_scores(y, proba[key])
        mean_pred = float(white_score(proba[key]).mean())
        print(f"  {NAMES[key]:34s} log loss {s['log_loss']:.4f}  calibration error {s['ece']:.4f}  "
              f"predicted White score {mean_pred:.3f}")
        out.append({"dataset": "Chess.com, one player", "slice_type": "overall", "slice": "games with clocks",
                    "model": NAMES[key], "n_positions": len(rows), "n_games": int(rows["game_idx"].nunique()),
                    "positions_clock_missing": missing, **s,
                    "mean_predicted_white_score": mean_pred, "real_white_score": real})
        per_game[key] = per_game_log_loss(y, proba[key])
    per_game = per_game.groupby("game").mean()
    r = paired_bootstrap(per_game[keys[1]].to_numpy(), per_game[keys[0]].to_numpy())
    print(f"  (a) minus large with ratings, log loss by game: {r['mean_diff']:+.4f} "
          f"(95% range {r['low']:+.4f} to {r['high']:+.4f})")
    out.append({"dataset": "Chess.com, one player", "slice_type": "bootstrap", "slice": "log loss",
                "model": f"{NAMES[keys[1]]} minus {NAMES[keys[0]]}", "n_games": len(per_game),
                "diff": r["mean_diff"], "diff_low": r["low"], "diff_high": r["high"]})
    return out


def final():
    selection = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
    refit_info = json.loads(REFIT_FILE.read_text(encoding="utf-8"))
    models, columns = load_models()
    out = []
    train = load("train", columns=["game_idx", "ply", "time_group", "white_clock", "black_clock",
                                   "game_has_clocks"])
    test = load("test")
    if set(test["month"]) != {"2021-10"}:
        raise SystemExit("STOP: the final test set is not October 2021.")
    for label, rows in (("train 2021-05 and 2021-06", train), ("final test 2021-10", test)):
        out.append({"dataset": label, "slice_type": "clock coverage", "slice": "all",
                    "n_games": int(rows["game_idx"].nunique()), "n_positions": len(rows),
                    **coverage(rows, label)})

    y = test["winner"].to_numpy()
    proba = predict(test, models, columns)
    print(f"\nFINAL TEST, October 2021: {test['game_idx'].nunique()} games, {len(test)} positions")
    test["band"] = pd.cut(test["ply"], [0, 20, 40, 60, 90, 120], labels=[b for b, _, _ in BANDS])
    slices = [("overall", "all", np.ones(len(test), bool))]
    slices += [("ply band", b, (test["band"] == b).to_numpy()) for b, _, _ in BANDS]
    slices += [("time group", g, (test["time_group"] == g).to_numpy())
               for g in ("bullet", "blitz", "rapid", "classical")]
    slices += [("termination", "ends on time", test["ends_on_time"].to_numpy()),
               ("termination", "does not end on time", ~test["ends_on_time"].to_numpy())]
    for slice_type, label, mask in slices:
        if mask.sum() == 0:
            continue
        for key in NAMES:
            out.append({"dataset": "final test 2021-10", "slice_type": slice_type, "slice": label,
                        "model": NAMES[key], "n_positions": int(mask.sum()),
                        "n_games": int(test.loc[mask, "game_idx"].nunique()),
                        **slice_scores(y[mask], proba[key][mask])})
    table = pd.DataFrame(out)
    show = table[table["dataset"] == "final test 2021-10"].drop(columns="dataset")
    show = show.dropna(axis=1, how="all").round(4)
    for slice_type in show["slice_type"].unique():
        if slice_type == "clock coverage":
            continue
        print(f"\n--- {slice_type} ---")
        print(show[show["slice_type"] == slice_type].drop(columns="slice_type").to_string(index=False))

    per_game = pd.DataFrame({"game": test["game_idx"]})
    for key in NAMES:
        per_game[f"ll {key}"] = per_game_log_loss(y, proba[key])
        per_game[f"br {key}"] = per_row_brier(y, proba[key])
    per_game = per_game.groupby("game").mean()
    print(f"\n=== Paired bootstrap by game ({len(per_game)} games, 1,000 resamples) ===")
    for a, b in (("a_ratings_clock", "large_with_ratings"), ("b_position_clock", "large_position_only"),
                 ("c_ratings_clock_time", "a_ratings_clock")):
        for metric, prefix in (("log loss", "ll"), ("Brier", "br")):
            r = paired_bootstrap(per_game[f"{prefix} {a}"].to_numpy(), per_game[f"{prefix} {b}"].to_numpy())
            print(f"{NAMES[a]} minus {NAMES[b]}, {metric}: {r['mean_diff']:+.4f} "
                  f"(95% range {r['low']:+.4f} to {r['high']:+.4f}; negative = the first is better)")
            out.append({"dataset": "final test 2021-10", "slice_type": "bootstrap", "slice": metric,
                        "model": f"{NAMES[a]} minus {NAMES[b]}", "n_games": len(per_game),
                        "diff": r["mean_diff"], "diff_low": r["low"], "diff_high": r["high"]})

    print("\n=== Permutation importance on June (models fitted on May) ===")
    imp = pd.DataFrame(selection["importance"])
    print(imp.round(4).to_string(index=False))
    for row in selection["importance"]:
        out.append({"dataset": "validation 2021-06 (train 2021-05)", "slice_type": "permutation importance",
                    "slice": row["feature"], "model": NAMES[row["variant"]],
                    "log_loss_rise": row["rise"], "log_loss_rise_sd": row["rise_sd"]})
    for row in selection["grid"]:
        out.append({"dataset": "validation 2021-06 (train 2021-05)", "slice_type": "grid",
                    "slice": f"lr {row['learning_rate']}, leaves {row['max_leaf_nodes']}",
                    "model": NAMES[row["variant"]], "log_loss": row["valid_log_loss"],
                    "best_iter": row["best_iter"], "log_loss_at_800": row["valid_log_loss_at_800"]})
    for row in refit_info:
        out.append({"dataset": "refit 2021-05 and 2021-06", "slice_type": "chosen setting",
                    "slice": f"lr {row['settings']['learning_rate']}, leaves {row['settings']['max_leaf_nodes']}",
                    "model": NAMES[row["variant"]], "best_iter": row["settings"]["max_iter"],
                    "train_seconds": row["train_seconds"]})

    out += private_check(models, columns)
    pd.DataFrame(out).round(4).to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved {RESULTS_PATH}")
    chart(test, proba, y)


if __name__ == "__main__":
    pd.set_option("display.width", 240)
    stages = {"check": check, "select": select, "refit": refit, "final": final}
    if len(sys.argv) == 3 and sys.argv[1] == "build":
        build(sys.argv[2])
    elif len(sys.argv) == 2 and sys.argv[1] in stages:
        stages[sys.argv[1]]()
    else:
        raise SystemExit("Usage: python -m experiments.clock_experiments build MONTH | check | select | refit | final")
