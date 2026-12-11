"""
An out-of-platform check: the shipped models and the large Lichess models
scored on one player's Chess.com games (all as White). Read-only: nothing is
retrained or tuned.

The PGN file is read from the PRIVATE_PGN environment variable; if it is not
set, the single .pgn file in data/ is used. Neither the file name nor any
player name is printed or written. Only aggregates are printed, and only
aggregate rows go to docs/results/external_check_results.csv.

Run it with:  python -m experiments.external_check
"""

import os
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from experiments.big_data_tools import RESULTS, build_rows, time_group
from experiments.general_experiments import CLASSES, model_proba, paired_bootstrap, per_game_log_loss
from experiments.large_model_experiments import (
    BANDS, MAX_PLY, MIN_PLY, MODEL_FILES, MODELS, TIME_COLUMNS, per_row_brier, slice_scores,
    variants,
)
from chess_app.live_model_tools import load_bundle, ordered_features
from chess_app.pgn_tools import GAME_SPLIT_RE, HEADER_RE, parse_time_control
from chess_app.paths import KAGGLE_PREGAME_MODEL, RESULTS_DIR

RESULTS_PATH = RESULTS_DIR / "external_check_results.csv"
NO_FILE = "Skipped: the private PGN file was not found (set PRIVATE_PGN to its path)"


def find_pgn():
    """The private PGN path, or None. The path itself is never printed."""
    if os.environ.get("PRIVATE_PGN"):
        path = Path(os.environ["PRIVATE_PGN"])
        return path if path.is_file() else None
    found = sorted(Path("data").glob("*.pgn"))
    return found[0] if len(found) == 1 else None


def read_games(text):
    """
    One row per game, from the PGN text split with pgn_tools' patterns.
    Only ratings, result, time control, date, termination and moves are
    kept: player names are never read into the table.
    """
    rows, dropped = [], {"no rating": 0, "no result": 0}
    for chunk in GAME_SPLIT_RE.split(text):
        headers = dict(HEADER_RE.findall(chunk))
        if not headers:
            continue
        try:
            white, black = int(headers.get("WhiteElo", "")), int(headers.get("BlackElo", ""))
        except ValueError:
            dropped["no rating"] += 1
            continue
        if headers.get("Result") not in RESULTS:
            dropped["no result"] += 1
            continue
        value = headers.get("TimeControl", "-")
        clock = None if "/" in value else parse_time_control(value)   # daily games: no clock
        base, inc = (clock[0] / 60, clock[1]) if clock else (np.nan, np.nan)
        date = headers.get("UTCDate") or headers.get("Date") or ""
        year = date[:4] if re.fullmatch(r"\d{4}\.\d\d\.\d\d", date) else "unknown"
        rows.append({"white_rating": white, "black_rating": black, "result": headers["Result"],
                     "base_minutes": base, "increment_seconds": inc,
                     "time_group": time_group(base, inc), "month": year,
                     "ends_on_time": "on time" in headers.get("Termination", ""),
                     "movetext": HEADER_RE.sub("", chunk).strip()})
    games = pd.DataFrame(rows)
    games.insert(0, "game_idx", np.arange(len(games)))
    return games, dropped


def predict(rows, bundle, pre_game, large, columns):
    """Probabilities in CLASSES order; the time-control model only where the group is known."""
    meta = bundle["meta"]
    if [meta["classes"][str(i)] for i in range(3)] != CLASSES:
        raise SystemExit("STOP: the shipped live models' label order is not black, draw, white.")
    proba = {MODELS[0]: model_proba(pre_game, pd.DataFrame({"rating_diff": rows["rating_diff"]}))}
    for name, key, features in ((MODELS[1], "with_ratings", "features_with_ratings"),
                                (MODELS[2], "position_only", "features_position_only")):
        proba[name] = model_proba(bundle[key], ordered_features(rows, meta[features], bundle[key]))
    known = (rows["time_group"] != "unknown").to_numpy()
    for name, variant in zip(MODELS[3:], ("with_ratings", "with_time", "position_only")):
        model = large[variant]
        if list(model.classes_) != [0, 1, 2] or list(model.feature_names_in_) != columns[variant]:
            raise SystemExit(f"STOP: {MODEL_FILES[variant]} does not match its saved columns or labels.")
        p = np.full((len(rows), 3), np.nan)
        use = known if variant == "with_time" else np.ones(len(rows), bool)
        p[use] = model_proba(model, ordered_features(rows[use], columns[variant], model).astype(float))
        proba[name] = p
    return proba, known


def main():
    path = find_pgn()
    if path is None:
        print(NO_FILE)
        sys.exit(0)
    pd.set_option("display.width", 240)
    games, dropped = read_games(path.read_text(encoding="utf-8", errors="replace"))
    total = len(games) + sum(dropped.values())
    print(f"Games in the file: {total}. Kept (both ratings and a result): {len(games)}. "
          f"Dropped: {sum(dropped.values())} ({dropped['no rating']} without both ratings, "
          f"{dropped['no result']} without a result).")

    rows = build_rows(games)
    rows = rows[rows["ply"].between(MIN_PLY, MAX_PLY)].reset_index(drop=True)
    for group, column in zip(("bullet", "blitz", "rapid"), TIME_COLUMNS):
        rows[column] = (rows["time_group"] == group).astype(float)
    print(f"Positions at plies {MIN_PLY}, {MIN_PLY + 5}, ..., {MAX_PLY}: {len(rows)} "
          f"from {rows['game_idx'].nunique()} games ({len(games) - rows['game_idx'].nunique()} kept games "
          "give no position: unreadable moves or fewer than 6 plies).")
    scored = games[games["game_idx"].isin(rows["game_idx"])]
    print("Time groups (games):", scored["time_group"].value_counts().to_dict())
    print("Years (games):", scored["month"].value_counts().sort_index().to_dict())

    columns = variants()
    large = {v: joblib.load(f) for v, f in MODEL_FILES.items()}
    proba, known = predict(rows, load_bundle(), joblib.load(KAGGLE_PREGAME_MODEL), large, columns)
    y = rows["winner"].to_numpy()

    # --- Scores by slice ----------------------------------------------------------------
    rows["band"] = pd.cut(rows["ply"], [0, 20, 40, 60, 90, 120], labels=[b for b, _, _ in BANDS])
    slices = [("overall", "all", np.ones(len(rows), bool))]
    slices += [("ply band", b, (rows["band"] == b).to_numpy()) for b, _, _ in BANDS]
    slices += [("time group", g, (rows["time_group"] == g).to_numpy())
               for g in ("bullet", "blitz", "rapid", "classical", "unknown")]
    slices += [("year", yr, (rows["month"] == yr).to_numpy()) for yr in sorted(rows["month"].unique())]
    slices += [("termination", "ends on time", rows["ends_on_time"].to_numpy()),
               ("termination", "does not end on time", ~rows["ends_on_time"].to_numpy())]
    out = []
    for slice_type, label, mask in slices:
        for name in MODELS:
            use = mask & ~np.isnan(proba[name][:, 0])
            if use.sum() == 0:
                continue
            out.append({"dataset": "Chess.com, one player as White", "slice_type": slice_type,
                        "slice": label, "model": name, "n_positions": int(use.sum()),
                        "n_games": int(rows.loc[use, "game_idx"].nunique()),
                        **slice_scores(y[use], proba[name][use])})
    table = pd.DataFrame(out)
    show = table.drop(columns="dataset").round(4)
    for slice_type in show["slice_type"].unique():
        print(f"\n--- {slice_type} ---")
        print(show[show["slice_type"] == slice_type].drop(columns="slice_type").to_string(index=False))
    if (~known).any():
        print(f"\n(The time-control model skips {int((~known).sum())} positions with no readable clock.)")

    # --- Paired bootstrap by game ---------------------------------------------------------
    per_game = pd.DataFrame({"game": rows["game_idx"]})
    for name in (MODELS[1], MODELS[2], MODELS[3], MODELS[5]):
        per_game[f"ll {name}"] = per_game_log_loss(y, proba[name])
        per_game[f"br {name}"] = per_row_brier(y, proba[name])
    per_game = per_game.groupby("game").mean()
    print(f"\n=== Paired bootstrap by game ({len(per_game)} games, 1,000 resamples) ===")
    for a, b in ((MODELS[3], MODELS[1]), (MODELS[5], MODELS[2])):
        for metric, prefix in (("log loss", "ll"), ("Brier", "br")):
            r = paired_bootstrap(per_game[f"{prefix} {a}"].to_numpy(), per_game[f"{prefix} {b}"].to_numpy())
            print(f"{a} minus {b}, {metric}: {r['mean_diff']:+.4f} "
                  f"(95% range {r['low']:+.4f} to {r['high']:+.4f}; negative = the first is better)")
            out.append({"dataset": "Chess.com, one player as White", "slice_type": "bootstrap",
                        "slice": metric, "model": f"{a} minus {b}", "n_games": len(per_game),
                        "diff": r["mean_diff"], "diff_low": r["low"], "diff_high": r["high"]})

    # --- Bias: mean predicted against real, and the result shares ----------------------------
    white_score = rows["winner"].map({"white": 1.0, "draw": 0.5, "black": 0.0}).to_numpy()
    white_win = (y == "white").astype(float)
    print("\n=== Mean prediction against reality (over all scored positions) ===")
    print(f"real: White wins {white_win.mean():.3f} of positions' games, White score {white_score.mean():.3f}")
    w, d = CLASSES.index("white"), CLASSES.index("draw")
    for name in MODELS:
        ok = ~np.isnan(proba[name][:, 0])
        p_white = proba[name][ok, w].mean()
        expected = (proba[name][ok, w] + 0.5 * proba[name][ok, d]).mean()
        print(f"  {name:32s} mean P(White wins) {p_white:.3f} (real {white_win[ok].mean():.3f}); "
              f"expected White score {expected:.3f} (real {white_score[ok].mean():.3f})")
        out.append({"dataset": "Chess.com, one player as White", "slice_type": "bias", "slice": "all",
                    "model": name, "n_positions": int(ok.sum()), "mean_p_white": p_white,
                    "real_white_win_rate": white_win[ok].mean(), "mean_expected_score": expected,
                    "real_white_score": white_score[ok].mean()})
    shares = scored["result"].map({"1-0": "white", "0-1": "black", "1/2-1/2": "draw"}) \
        .value_counts(normalize=True)
    print("Share of games: " + ", ".join(f"{k} {shares.get(k, 0):.1%}" for k in ("white", "draw", "black")))
    for k in ("white", "draw", "black"):
        out.append({"dataset": "Chess.com, one player as White", "slice_type": "result share",
                    "slice": k, "model": "all games", "n_games": len(scored), "diff": shares.get(k, 0.0)})

    pd.DataFrame(out).round(4).to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved {RESULTS_PATH}")


if __name__ == "__main__":
    main()
