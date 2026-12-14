"""
Does an engine evaluation make the live model less materialistic?

The live model sees material and simple position features, so it misses
tactics: a queen sacrifice that mates looks like a lost queen. This script
adds Stockfish's evaluation (engine_tools.EVAL_FEATURES) as an input.

Data: Lichess games from 2021 that were analysed on Lichess, so their move
text carries "[%eval ...]" after each move (about 7 to 9% of games). Train:
20,000 such games from May 2021 (seed 21) and 20,000 from June 2021
(seed 22); final test: 10,000 from October 2021 (seed 41). Analysed games
are not a random sample (someone asked for the analysis), so every model,
including the current app models, is scored on the same analysed test games.

Stages, so October is scored only once, after the models are fixed:

    python -m experiments.engine_eval_experiments build 2021-05   # resumable; also 2021-06 and 2021-10
    python -m experiments.engine_eval_experiments select          # train May, validate June
    python -m experiments.engine_eval_experiments refit           # refit on May plus June, save the models
    python -m experiments.engine_eval_experiments final           # the one final test
    python -m experiments.engine_eval_experiments engine-check    # needs a local Stockfish (see below)
    python -m experiments.engine_eval_experiments clock-compare   # the app's two engine models (see below)

The models compared on the October test:
    the current app models (large, with ratings / position only, 100,000 random games, no eval);
    control: the large with-ratings features, retrained on the analysed games (no eval),
        so the gain from the eval is not confused with the change of training games;
    eval + ratings, eval + position only (the new app models);
    eval small: only the eval, the ratings and the ply;
    eval + ratings + clock (in the app since the clock-compare stage, for games with
        clock times and both ratings).

engine-check: the app cannot read Lichess's evaluations for a pasted game
that was never analysed, so it runs Stockfish for a short time per position.
This stage scores the eval model on a sample of October positions twice, with
the Lichess evaluations and with a local Stockfish at a few think times,
to see how much is lost.

clock-compare: the app's engine-and-clock model against its eval + ratings
model, both loaded with live_model_tools.load_bundle (so the app's feature
lists and order guards are used), on the same October test games: all of
them, the games the app would give the clock model (a clock on every scored
position and a known base time), by ply band, time group and termination,
with a paired bootstrap by game. Then the same two models on the engine-check
games with a local Stockfish at the app's think time instead of the Lichess
evaluations (skipped if no Stockfish is found). Writes
docs/results/engine_clock_results.csv. Set STOCKFISH_PATH if stockfish is not on the PATH.

Every feature is known at the ply it describes (the evaluation is of the
position after that move). The result and the way the game ended are never
features. Writes data/biglichess/engine_parts/, data/biglichess/engine_*.json,
models/live_model_engine_*.joblib, docs/results/engine_results.csv,
docs/results/engine_curve.png, docs/results/engine_check_results.csv and
docs/results/engine_clock_results.csv.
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

from chess_app.clock_tools import CLOCK_FEATURES
from chess_app.engine_tools import (
    EVAL_FEATURES, THINK_TIME, eval_coverage, eval_features, eval_rows, find_stockfish, has_evals,
    parse_evals, stockfish_evals, stockfish_version,
)
from chess_app.inplay_tools import parse_moves
from chess_app.live_model_tools import clean_move_tokens, ordered_features
from chess_app.paths import MODELS_DIR, RESULTS_DIR
from experiments.big_data_tools import (
    DOWNLOAD, build_rows, count_plies, hf_filesystem, month_offset, month_shards, sample_games,
    strip_comments,
)
from experiments.clock_experiments import clock_table, numeric_labels, staged_log_loss
from experiments.general_experiments import CLASSES, model_proba, paired_bootstrap, per_game_log_loss
from experiments.large_model_experiments import (
    BANDS, FORBIDDEN, MODEL_FILES as LARGE_FILES, TIME_COLUMNS, per_row_brier, slice_scores,
    variants as large_variants,
)

DATA = Path("data/biglichess")
PARTS_DIR = DATA / "engine_parts"
GAMES_DIR = PARTS_DIR / "games"           # game_idx and the SAN moves, for the engine check
OTHER_MODELS_DIR = DATA / "engine_models" # experiment-only models (not in git)
SELECTION_FILE = DATA / "engine_selection.json"
REFIT_FILE = DATA / "engine_refit.json"
RESULTS_PATH = RESULTS_DIR / "engine_results.csv"
CURVE_PATH = RESULTS_DIR / "engine_curve.png"
CHECK_PATH = RESULTS_DIR / "engine_check_results.csv"
CLOCK_COMPARE_PATH = RESULTS_DIR / "engine_clock_results.csv"
BASELINES_PATH = MODELS_DIR / "live_model_baselines_engine.json"
APP_MODEL_FILES = {"eval_ratings": MODELS_DIR / "live_model_engine_with_ratings.joblib",
                   "eval_position": MODELS_DIR / "live_model_engine_position_only.joblib",
                   "eval_ratings_clock": MODELS_DIR / "live_model_engine_clock_with_ratings.joblib"}
SPLITS = {"2021-05": ("train", 20000, 21), "2021-06": ("train", 20000, 22),
          "2021-10": ("test", 10000, 41)}
CHUNK = 5000
MAX_BYTES = 1.4e9                 # per run
MIN_PLY, MAX_PLY = 5, 120
SEED = 42
GRID = [{"learning_rate": 0.05, "max_leaf_nodes": leaves} for leaves in (31, 63)]
# 300 rounds: in a first run with 800, the best round was always below 100.
FIXED = {"min_samples_leaf": 100, "max_iter": 300, "early_stopping": False, "random_state": SEED}
CHECK_GAMES = 300                 # October games used by the engine check
CHECK_TIMES = (0.02, 0.05, 0.1)   # seconds per position

NAMES = {"large_with_ratings": "current app model, with ratings",
         "large_position_only": "current app model, position only",
         "control_ratings": "control: with ratings, retrained on analysed games (no eval)",
         "eval_ratings": "eval + ratings",
         "eval_position": "eval + position only",
         "eval_small": "eval small (eval, ratings, ply)",
         "eval_ratings_clock": "eval + ratings + clock"}
# Okabe-Ito colours; models without the eval dashed, with the eval solid.
STYLE = {"large_with_ratings": ("#56B4E9", "o", "--"), "large_position_only": ("#009E73", "^", "--"),
         "control_ratings": ("#E69F00", "s", "--"), "eval_ratings": ("#0072B2", "D", "-"),
         "eval_position": ("#D55E00", "v", "-"), "eval_small": ("#CC79A7", "P", ":"),
         "eval_ratings_clock": ("#000000", "X", "-")}


def variants():
    """The feature columns of the models trained here."""
    large = large_variants()
    ratings = ["rating_diff", "white_rating", "black_rating"]
    out = {"control_ratings": large["with_ratings"],
           "eval_ratings": large["with_ratings"] + EVAL_FEATURES,
           "eval_position": large["position_only"] + EVAL_FEATURES,
           "eval_small": EVAL_FEATURES + ratings + ["ply"],
           "eval_ratings_clock": large["with_ratings"] + CLOCK_FEATURES + EVAL_FEATURES}
    for name, columns in out.items():
        if FORBIDDEN & set(columns) or len(set(columns)) != len(columns):
            raise SystemExit(f"STOP: variant {name} has a forbidden or repeated column.")
    assert not set(ratings) & set(out["eval_position"])
    return out


def model_path(variant):
    return APP_MODEL_FILES.get(variant, OTHER_MODELS_DIR / f"engine_{variant}.joblib")


# --- Build the parts ------------------------------------------------------------------------

def eval_table(games, rows):
    """Engine-eval features for every (game_idx, ply) in rows, from the [%eval] comments."""
    plies = rows.groupby("game_idx")["ply"].apply(list).to_dict()
    out = []
    for game in games.itertuples(index=False):
        if game.game_idx not in plies:
            continue
        if len(parse_evals(game.movetext)[0]) != count_plies(game.movetext):
            raise SystemExit("STOP: the eval parser and count_plies disagree on a game.")
        coverage = eval_coverage(game.movetext)
        for row in eval_rows(game.movetext, plies[game.game_idx]):
            out.append({"game_idx": game.game_idx, **row, "game_eval_coverage": coverage})
    return pd.DataFrame(out)


def build(month):
    """Sample analysed games from one month and save their features in parts."""
    if month not in SPLITS:
        raise SystemExit(f"Usage: python -m experiments.engine_eval_experiments build {{{'|'.join(SPLITS)}}}")
    os.environ.setdefault("HF_HOME", str(DATA / ".cache"))
    split, n_games, seed = SPLITS[month]
    GAMES_DIR.mkdir(parents=True, exist_ok=True)
    fs = hf_filesystem()
    shards = month_shards(month, fs)
    n_parts = -(-n_games // CHUNK)
    shuffled = [shards[i] for i in np.random.default_rng(seed).permutation(len(shards))]
    start_all = time.perf_counter()
    for part in range(n_parts):
        path = PARTS_DIR / f"{split}_{month}_part{part:02d}.parquet"
        if path.exists():
            print(f"  {path.name} exists, skipped", flush=True)
            continue
        start, before = time.perf_counter(), DOWNLOAD["bytes"]
        size = min(CHUNK, n_games - part * CHUNK)
        # Whole row groups (1,000 games each), keeping only analysed games.
        games = sample_games(month, size, seed * 1000 + part, per_group=1000, shards=shuffled[part::n_parts],
                             fs=fs, max_bytes=MAX_BYTES, keep=has_evals)
        games["game_idx"] = month_offset(month) + part * CHUNK + games["game_idx"]
        rows = build_rows(games)
        rows = rows.merge(clock_table(games, rows), on=["game_idx", "ply"], how="left", validate="one_to_one")
        rows = rows.merge(eval_table(games, rows), on=["game_idx", "ply"], how="left", validate="one_to_one")
        moves = pd.DataFrame({"game_idx": games["game_idx"],
                              "san": [" ".join(clean_move_tokens(strip_comments(m))) for m in games["movetext"]]})
        for frame, target in ((moves, GAMES_DIR / path.name), (rows.drop(columns="board_fen"), path)):
            tmp = target.with_suffix(".tmp")
            frame.to_parquet(tmp, index=False)
            tmp.replace(target)          # only complete files get the final name
        print(f"  {path.name}: {size} games, {len(rows)} positions, "
              f"{(DOWNLOAD['bytes'] - before) / 1e6:.0f} MB read, {time.perf_counter() - start:.0f} s "
              f"(total {time.perf_counter() - start_all:.0f} s, {DOWNLOAD['bytes'] / 1e6:.0f} MB)",
              flush=True)


def load(prefix, columns=None):
    paths = sorted(PARTS_DIR.glob(f"{prefix}_*.parquet"))
    if not paths:
        raise SystemExit(f"STOP: no {prefix} parts in {PARTS_DIR}.")
    rows = pd.concat((pd.read_parquet(p, columns=columns) for p in paths), ignore_index=True)
    rows = rows[rows["ply"].between(MIN_PLY, MAX_PLY)].reset_index(drop=True)
    for group, column in zip(("bullet", "blitz", "rapid"), TIME_COLUMNS):
        rows[column] = (rows["time_group"] == group).astype(float)
    return rows


# --- Select on June, refit on May plus June ----------------------------------------------

def select():
    columns = variants()
    rows = load("train")
    train, valid = rows[rows["month"] == "2021-05"], rows[rows["month"] == "2021-06"]
    if set(train["game_idx"]) & set(valid["game_idx"]):
        raise SystemExit("STOP: a game is in both May and June.")
    print(f"Train (May): {train['game_idx'].nunique()} games, {len(train)} positions")
    print(f"Validation (June): {valid['game_idx'].nunique()} games, {len(valid)} positions")
    print(f"Positions without an eval: {rows['engine_eval'].isna().mean():.2%}")
    y_train, y_valid = numeric_labels(train), numeric_labels(valid)
    table = []
    for variant, cols in columns.items():
        for setting in GRID:
            start = time.perf_counter()
            model = HistGradientBoostingClassifier(**setting, **FIXED).fit(train[cols].astype(float), y_train)
            losses = staged_log_loss(model, valid[cols].astype(float), y_valid)
            best = int(losses.argmin())
            table.append({"variant": variant, **setting, "best_iter": best + 1,
                          "valid_log_loss": float(losses[best]), "valid_log_loss_at_300": float(losses[-1]),
                          "fit_seconds": round(time.perf_counter() - start)})
            print(f"  {variant:19s} leaves {setting['max_leaf_nodes']:<3} best iter {best + 1:>3}  "
                  f"log loss {losses[best]:.4f}  (at 300: {losses[-1]:.4f})  {table[-1]['fit_seconds']} s",
                  flush=True)
    table = pd.DataFrame(table)
    chosen = table.loc[table.groupby("variant", sort=False)["valid_log_loss"].idxmin()]
    print("\n=== Chosen setting per variant ===")
    print(chosen.round(4).to_string(index=False))
    SELECTION_FILE.write_text(json.dumps({"columns": columns, "grid": table.to_dict("records"),
                                          "chosen": chosen.to_dict("records")}, indent=1), encoding="utf-8")
    print(f"Saved {SELECTION_FILE}")


def refit():
    selection = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
    rows = load("train")
    y = numeric_labels(rows)
    OTHER_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Refit on May plus June: {rows['game_idx'].nunique()} games, {len(rows)} positions")
    info = []
    for chosen in selection["chosen"]:
        variant, cols = chosen["variant"], selection["columns"][chosen["variant"]]
        settings = {**FIXED, "learning_rate": chosen["learning_rate"],
                    "max_leaf_nodes": int(chosen["max_leaf_nodes"]), "max_iter": int(chosen["best_iter"])}
        start = time.perf_counter()
        model = HistGradientBoostingClassifier(**settings).fit(rows[cols].astype(float), y)
        assert list(model.classes_) == [0, 1, 2] and list(model.feature_names_in_) == cols
        joblib.dump(model, model_path(variant))
        info.append({"variant": variant, "settings": settings,
                     "train_seconds": round(time.perf_counter() - start, 1), "file": model_path(variant).name})
        print(f"  {variant}: leaves {settings['max_leaf_nodes']}, {settings['max_iter']} iterations "
              f"-> {model_path(variant)}", flush=True)
    REFIT_FILE.write_text(json.dumps(info, indent=1), encoding="utf-8")
    # Typical values of the engine features, for the app's explanation (live_explain.py).
    medians = {name: float(rows[name].median()) for name in EVAL_FEATURES}
    BASELINES_PATH.write_text(json.dumps({
        "note": "Median of each engine feature over the training positions (analysed Lichess games, "
                "May and June 2021, plies 5 to 120), used as typical values for the engine group of "
                "the explanation. Missing evaluations are skipped. No ids or names.",
        "source_rows": len(rows), "source_games": int(rows["game_idx"].nunique()),
        "feature_order": EVAL_FEATURES, "medians": medians}, indent=2), encoding="utf-8")
    print(f"Saved {BASELINES_PATH}: {medians}")


# --- The final test ----------------------------------------------------------------------------

def load_models():
    """The current app models and the models trained here, checked against their columns."""
    large_cols, own_cols = large_variants(), variants()
    models, columns = {}, {}
    for key, variant in (("large_with_ratings", "with_ratings"), ("large_position_only", "position_only")):
        models[key], columns[key] = joblib.load(LARGE_FILES[variant]), large_cols[variant]
    for variant, cols in own_cols.items():
        models[variant], columns[variant] = joblib.load(model_path(variant)), cols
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


def material_slices(rows):
    """
    Positions where material alone misleads. material_balance is White's
    material minus Black's in pawns; engine_eval is in pawns too.
    """
    material, engine = rows["material_balance"].to_numpy(float), rows["engine_eval"].to_numpy(float)
    known = ~np.isnan(engine)
    return [
        ("material vs engine", "material level, engine sees 3+ pawns",
         known & (np.abs(material) <= 1) & (np.abs(engine) >= 3)),
        ("material vs engine", "material and engine point opposite ways",
         known & (np.abs(material) >= 2) & (np.abs(engine) >= 1) & (np.sign(material) != np.sign(engine))),
        ("material vs engine", "forced mate on the board", rows["engine_mate"].fillna(0).to_numpy() != 0),
        ("material vs engine", "material and engine agree (within 1.5 pawns)",
         known & (np.abs(material - engine) <= 1.5)),
    ]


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
                markersize=5, label=NAMES[key])
    ax.set_xlabel("Ply (half-moves played)")
    ax.set_ylabel("Log loss (lower is better)")
    ax.set_title("Engine evaluation as an input, final test (analysed Lichess games, October 2021)")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_xlim(0, max(plies) + 5)
    fig.text(0.01, 0.01, "Dashed: no engine evaluation. Solid or dotted: with the Lichess evaluation. "
             "Later plies rest on fewer games.", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(CURVE_PATH)
    print(f"Saved {CURVE_PATH}")


def final():
    selection = json.loads(SELECTION_FILE.read_text(encoding="utf-8"))
    refit_info = json.loads(REFIT_FILE.read_text(encoding="utf-8"))
    models, columns = load_models()
    test = load("test")
    if set(test["month"]) != {"2021-10"}:
        raise SystemExit("STOP: the final test set is not October 2021.")
    y = test["winner"].to_numpy()
    proba = predict(test, models, columns)
    out = [{"dataset": "final test 2021-10", "slice_type": "eval coverage", "slice": "all",
            "n_games": int(test["game_idx"].nunique()), "n_positions": len(test),
            "positions_without_eval": float(test["engine_eval"].isna().mean())}]
    print(f"\nFINAL TEST, October 2021 (analysed games): {test['game_idx'].nunique()} games, "
          f"{len(test)} positions; {test['engine_eval'].isna().mean():.2%} without an eval")

    test["band"] = pd.cut(test["ply"], [0, 20, 40, 60, 90, 120], labels=[b for b, _, _ in BANDS])
    slices = [("overall", "all", np.ones(len(test), bool))]
    slices += [("ply band", b, (test["band"] == b).to_numpy()) for b, _, _ in BANDS]
    slices += [("time group", g, (test["time_group"] == g).to_numpy())
               for g in ("bullet", "blitz", "rapid", "classical")]
    slices += [("termination", "ends on time", test["ends_on_time"].to_numpy()),
               ("termination", "does not end on time", ~test["ends_on_time"].to_numpy())]
    slices += material_slices(test)
    for slice_type, label, mask in slices:
        if mask.sum() == 0:
            continue
        for key in NAMES:
            out.append({"dataset": "final test 2021-10", "slice_type": slice_type, "slice": label,
                        "model": NAMES[key], "n_positions": int(mask.sum()),
                        "n_games": int(test.loc[mask, "game_idx"].nunique()),
                        **slice_scores(y[mask], proba[key][mask])})
    show = pd.DataFrame(out)
    show = show[show["slice_type"] != "eval coverage"].dropna(axis=1, how="all").round(4)
    for slice_type in show["slice_type"].unique():
        print(f"\n--- {slice_type} ---")
        print(show[show["slice_type"] == slice_type].drop(columns=["dataset", "slice_type"]).to_string(index=False))

    per_game = pd.DataFrame({"game": test["game_idx"]})
    for key in NAMES:
        per_game[f"ll {key}"] = per_game_log_loss(y, proba[key])
        per_game[f"br {key}"] = per_row_brier(y, proba[key])
    per_game = per_game.groupby("game").mean()
    print(f"\n=== Paired bootstrap by game ({len(per_game)} games, 1,000 resamples) ===")
    pairs = (("eval_ratings", "large_with_ratings"), ("eval_ratings", "control_ratings"),
             ("control_ratings", "large_with_ratings"), ("eval_position", "large_position_only"),
             ("eval_small", "eval_ratings"), ("eval_ratings_clock", "eval_ratings"))
    for a, b in pairs:
        for metric, prefix in (("log loss", "ll"), ("Brier", "br")):
            r = paired_bootstrap(per_game[f"{prefix} {a}"].to_numpy(), per_game[f"{prefix} {b}"].to_numpy())
            print(f"{NAMES[a]} minus {NAMES[b]}, {metric}: {r['mean_diff']:+.4f} "
                  f"(95% range {r['low']:+.4f} to {r['high']:+.4f}; negative = the first is better)")
            out.append({"dataset": "final test 2021-10", "slice_type": "bootstrap", "slice": metric,
                        "model": f"{NAMES[a]} minus {NAMES[b]}", "n_games": len(per_game),
                        "diff": r["mean_diff"], "diff_low": r["low"], "diff_high": r["high"]})

    for row in selection["grid"]:
        out.append({"dataset": "validation 2021-06 (train 2021-05)", "slice_type": "grid",
                    "slice": f"lr {row['learning_rate']}, leaves {row['max_leaf_nodes']}",
                    "model": NAMES[row["variant"]], "log_loss": row["valid_log_loss"],
                    "best_iter": row["best_iter"], "log_loss_at_300": row["valid_log_loss_at_300"]})
    for row in refit_info:
        out.append({"dataset": "refit 2021-05 and 2021-06", "slice_type": "chosen setting",
                    "slice": f"lr {row['settings']['learning_rate']}, leaves {row['settings']['max_leaf_nodes']}",
                    "model": NAMES[row["variant"]], "best_iter": row["settings"]["max_iter"],
                    "train_seconds": row["train_seconds"]})
    pd.DataFrame(out).round(4).to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved {RESULTS_PATH}")
    chart(test, proba, y)


# --- The engine check: Lichess evaluations against a quick local Stockfish --------------------

OPERA = ("e4 e5 Nf3 d6 d4 Bg4 dxe5 Bxf3 Qxf3 dxe5 Bc4 Nf6 Qb3 Qe7 Nc3 c6 Bg5 b5 Nxb5 cxb5 "
         "Bxb5+ Nbd7 O-O-O Rd8 Rxd7 Rxd7 Rd1 Qe6 Bxd7+ Nxd7 Qb8+ Nxb8 Rd8#")
OPERA_PLIES = {19: "10.Nxb5 (knight sacrifice)", 25: "13.Rxd7 (exchange sacrifice)",
               31: "16.Qb8+ (queen sacrifice)"}


def local_eval_columns(moves, plies, think_time, path):
    """eval_features from a local Stockfish at the given plies of one game."""
    pawns, mates = stockfish_evals(moves[:max(plies)], think_time=think_time, path=path)
    return {p: eval_features(pawns[p - 1], mates[p - 1]) for p in plies}


def engine_check():
    path = find_stockfish()
    if path is None:
        raise SystemExit("STOP: no Stockfish found. Install it or set STOCKFISH_PATH.")
    version = stockfish_version(path)
    print(f"Engine: {version}")
    models, columns = load_models()
    keys = ["large_with_ratings", "eval_ratings", "eval_position"]
    test = load("test")
    games = pd.concat(pd.read_parquet(p) for p in sorted(GAMES_DIR.glob("test_*.parquet")))
    chosen = np.random.default_rng(SEED).choice(test["game_idx"].unique(), CHECK_GAMES, replace=False)
    rows = test[test["game_idx"].isin(chosen)].reset_index(drop=True)
    san = games.set_index("game_idx")["san"]
    y = rows["winner"].to_numpy()
    out = []
    base = predict(rows, {k: models[k] for k in keys}, columns)
    print(f"{len(chosen)} October games, {len(rows)} positions")
    for key in keys:
        out.append({"engine": "Lichess [%eval] (training source)", "think_time": None, "model": NAMES[key],
                    "n_positions": len(rows), **slice_scores(y, base[key])})
        print(f"  Lichess evals          {NAMES[key]:34s} log loss {out[-1]['log_loss']:.4f}")
    for think_time in CHECK_TIMES:
        start = time.perf_counter()
        local = rows.copy()
        for game_idx, group in rows.groupby("game_idx"):
            moves = parse_moves(san[game_idx])
            values = local_eval_columns(moves, list(group["ply"]), think_time, path)
            for index, ply in zip(group.index, group["ply"]):
                for name in EVAL_FEATURES:
                    local.at[index, name] = values[ply][name]
        seconds = (time.perf_counter() - start) / len(rows)
        both = ~rows["engine_eval"].isna() & ~local["engine_eval"].isna()
        diff = (rows.loc[both, "engine_eval"] - local.loc[both, "engine_eval"]).abs()
        corr = float(np.corrcoef(rows.loc[both, "engine_eval"], local.loc[both, "engine_eval"])[0, 1])
        proba = predict(local, {k: models[k] for k in keys[1:]}, columns)
        for key in keys[1:]:
            out.append({"engine": version, "think_time": think_time, "model": NAMES[key],
                        "n_positions": len(rows), **slice_scores(y, proba[key]),
                        "eval_correlation": corr, "eval_mean_abs_diff": float(diff.mean()),
                        "seconds_per_position": seconds})
            print(f"  {version} {think_time:.2f} s  {NAMES[key]:34s} log loss {out[-1]['log_loss']:.4f}  "
                  f"(eval correlation {corr:.3f}, mean |diff| {diff.mean():.2f} pawns, "
                  f"{seconds:.3f} s per position)", flush=True)

    # The Opera Game, the app's example: P(White wins) at the sacrifices.
    print("\n=== The Opera Game (Morphy, 1858), no ratings ===")
    moves = parse_moves(OPERA)
    values = local_eval_columns(moves, list(OPERA_PLIES), THINK_TIME, path)
    from chess_app.live_model_tools import rows_at_plies
    table = pd.DataFrame(rows_at_plies(0, OPERA, {}, list(OPERA_PLIES)))
    for name in EVAL_FEATURES:
        table[name] = [values[p][name] for p in table["ply"]]
    for key in ("large_position_only", "eval_position"):
        p = model_proba(models[key], ordered_features(table, columns[key], models[key]).astype(float))
        for ply, row in zip(table["ply"], p):
            white = row[CLASSES.index("white")]
            print(f"  {NAMES[key]:34s} after {OPERA_PLIES[ply]:30s} P(White) {white:.2f}")
            out.append({"engine": version, "think_time": THINK_TIME, "model": NAMES[key],
                        "slice": f"Opera Game after {OPERA_PLIES[ply]}", "p_white": white,
                        "material_balance": float(table.loc[table["ply"] == ply, "material_balance"].iloc[0]),
                        "engine_eval": float(table.loc[table["ply"] == ply, "engine_eval"].iloc[0])})
    pd.DataFrame(out).round(4).to_csv(CHECK_PATH, index=False)
    print(f"\nSaved {CHECK_PATH}")


# --- The app's engine-and-clock model against its eval + ratings model ---------------------------

APP_PAIR = {"eval_ratings": "engine", "eval_ratings_clock": "engine_clock"}   # variant -> load_bundle set


def app_proba(rows, bundles):
    """Probabilities (CLASSES order) of the app's two with-ratings engine models."""
    from chess_app.live_model_tools import ordered_features as guard
    out = {}
    for key, bundle in bundles.items():
        names = bundle["meta"]["features_with_ratings"]
        model = bundle["with_ratings"]
        out[key] = model_proba(model, guard(rows, names, model).astype(float))
    return out


def clock_compare():
    from chess_app.live_model_tools import load_bundle
    bundles = {key: load_bundle(models=name) for key, name in APP_PAIR.items()}
    for key, bundle in bundles.items():
        if bundle["meta"]["features_with_ratings"] != variants()[key]:
            raise SystemExit(f"STOP: the app's {key} features differ from the experiment's.")
    test = load("test")
    if set(test["month"]) != {"2021-10"}:
        raise SystemExit("STOP: the test set is not October 2021.")
    y = test["winner"].to_numpy()
    proba = app_proba(test, bundles)
    # Games the app would give the clock model: a clock on every scored
    # position (both sides, ply 5 on) and a known base time.
    clocked = test.groupby("game_idx")[["white_clock", "black_clock"]].transform(
        lambda s: s.notna().all()).all(axis=1)
    routed = (clocked & (test["base_seconds"] > 0)).to_numpy()
    band = pd.cut(test["ply"], [0, 20, 40, 60, 90, 120], labels=[b for b, _, _ in BANDS])
    slices = [("overall", "all", np.ones(len(test), bool)),
              ("overall", "games the app gives the clock model", routed)]
    slices += [("ply band", b, (band == b).to_numpy()) for b, _, _ in BANDS]
    slices += [("time group", g, (test["time_group"] == g).to_numpy())
               for g in ("bullet", "blitz", "rapid", "classical")]
    slices += [("termination", "ends on time", test["ends_on_time"].to_numpy()),
               ("termination", "does not end on time", ~test["ends_on_time"].to_numpy())]
    out = []
    print(f"October 2021 analysed games: {test['game_idx'].nunique()} games, {len(test)} positions; "
          f"{test.loc[routed, 'game_idx'].nunique()} games would get the clock model")
    for slice_type, label, mask in slices:
        for key in APP_PAIR:
            out.append({"evals": "Lichess [%eval]", "slice_type": slice_type, "slice": label,
                        "model": NAMES[key], "n_games": int(test.loc[mask, "game_idx"].nunique()),
                        "n_positions": int(mask.sum()), **slice_scores(y[mask], proba[key][mask])})
    show = pd.DataFrame(out).round(4)
    print(show.drop(columns="evals").to_string(index=False))

    a, b = "eval_ratings_clock", "eval_ratings"
    for label, mask in (("all", np.ones(len(test), bool)), ("games the app gives the clock model", routed)):
        per_game = pd.DataFrame({"game": test.loc[mask, "game_idx"].to_numpy()})
        for key in APP_PAIR:
            per_game[f"ll {key}"] = per_game_log_loss(y[mask], proba[key][mask])
            per_game[f"br {key}"] = per_row_brier(y[mask], proba[key][mask])
        per_game = per_game.groupby("game").mean()
        for metric, prefix in (("log loss", "ll"), ("Brier", "br")):
            r = paired_bootstrap(per_game[f"{prefix} {a}"].to_numpy(), per_game[f"{prefix} {b}"].to_numpy())
            print(f"{label}: {NAMES[a]} minus {NAMES[b]}, {metric}: {r['mean_diff']:+.4f} "
                  f"(95% range {r['low']:+.4f} to {r['high']:+.4f}; negative = the clock model is better)")
            out.append({"evals": "Lichess [%eval]", "slice_type": "bootstrap", "slice": f"{metric}, {label}",
                        "model": f"{NAMES[a]} minus {NAMES[b]}", "n_games": len(per_game),
                        "diff": r["mean_diff"], "diff_low": r["low"], "diff_high": r["high"]})

    # The same games as the engine check, with a quick local Stockfish.
    path = find_stockfish()
    if path is None:
        print("\nNo Stockfish found: the quick-Stockfish part is skipped (set STOCKFISH_PATH).")
    else:
        version = stockfish_version(path)
        games = pd.concat(pd.read_parquet(p) for p in sorted(GAMES_DIR.glob("test_*.parquet")))
        san = games.set_index("game_idx")["san"]
        chosen = np.random.default_rng(SEED).choice(test["game_idx"].unique(), CHECK_GAMES, replace=False)
        rows = test[test["game_idx"].isin(chosen)].reset_index(drop=True)
        local = rows.copy()
        start = time.perf_counter()
        for game_idx, group in rows.groupby("game_idx"):
            for attempt in range(3):     # an engine start can time out on a busy machine
                try:
                    values = local_eval_columns(parse_moves(san[game_idx]), list(group["ply"]),
                                                THINK_TIME, path)
                    break
                except TimeoutError:
                    if attempt == 2:
                        raise
                    print(f"  engine start timed out on game {game_idx}, retrying", flush=True)
            for index, ply in zip(group.index, group["ply"]):
                for name in EVAL_FEATURES:
                    local.at[index, name] = values[ply][name]
        print(f"\n{version} at {THINK_TIME:g} s on {len(chosen)} October games ({len(rows)} positions), "
              f"{time.perf_counter() - start:.0f} s")
        y_rows = rows["winner"].to_numpy()
        for evals, table in (("Lichess [%eval]", rows), (f"{version}, {THINK_TIME:g} s", local)):
            p = app_proba(table, bundles)
            for key in APP_PAIR:
                out.append({"evals": evals, "slice_type": "engine check", "slice": f"{CHECK_GAMES} games",
                            "model": NAMES[key], "n_games": CHECK_GAMES, "n_positions": len(rows),
                            **slice_scores(y_rows, p[key])})
                print(f"  {evals:28s} {NAMES[key]:24s} log loss {out[-1]['log_loss']:.4f}  "
                      f"accuracy {out[-1]['accuracy']:.4f}")
    pd.DataFrame(out).round(4).to_csv(CLOCK_COMPARE_PATH, index=False)
    print(f"\nSaved {CLOCK_COMPARE_PATH}")


if __name__ == "__main__":
    pd.set_option("display.width", 240)
    stages = {"select": select, "refit": refit, "final": final, "engine-check": engine_check,
              "clock-compare": clock_compare}
    if len(sys.argv) == 3 and sys.argv[1] == "build":
        build(sys.argv[2])
    elif len(sys.argv) == 2 and sys.argv[1] in stages:
        stages[sys.argv[1]]()
    else:
        raise SystemExit("Usage: python -m experiments.engine_eval_experiments "
                         "build MONTH | select | refit | final | engine-check | clock-compare")
