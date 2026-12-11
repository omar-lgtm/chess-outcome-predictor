"""
Post-hoc calibration of the large with-ratings live model (the one the app
uses), and a platform-shift check on one player's Chess.com games.

    python -m experiments.calibration_experiments build   # step 1: sample August 2021 as a calibration set
    python -m experiments.calibration_experiments run     # steps 2 to 5

The model itself is never retrained. Three calibrators are fitted on August
2021 only and one is chosen by 5-fold cross-validation grouped by game within
August. October 2021 is then used a second time, for analysis only: nothing
is chosen on it.

The private PGN is read from PRIVATE_PGN, or else the single .pgn file in
data/. Neither its name nor any player name is printed or written; only
aggregates are printed and saved.
"""

import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

from experiments.big_data_tools import RESULTS, build_rows, time_group
from experiments.general_experiments import CLASSES, model_proba, paired_bootstrap, per_game_log_loss
from experiments.large_model_experiments import OCT_DIR, SEPT_DIR, TRAIN_DIR, load_parts, per_row_brier, slice_scores
from chess_app.live_model_tools import APP_MODELS, load_bundle, ordered_features
from chess_app.pgn_tools import GAME_SPLIT_RE, HEADER_RE, parse_time_control
from chess_app.paths import RESULTS_DIR

DATA = Path("data/biglichess")
CALIB_DIR = DATA / "calib_parts"
RESULTS_PATH = RESULTS_DIR / "calibration_results.csv"
W, D, B = CLASSES.index("white"), CLASSES.index("draw"), CLASSES.index("black")
EPS = 1e-12


# --- Step 1: the August calibration set ------------------------------------------------------

def build():
    os.environ.setdefault("HF_HOME", str(DATA / ".cache"))
    from experiments.big_data_tools import DOWNLOAD, build_parts
    start = time.perf_counter()
    build_parts("calib", "2021-08", 15000, 41, CALIB_DIR, max_bytes=1.5e9)
    print(f"Built in {time.perf_counter() - start:.0f} s, {DOWNLOAD['bytes'] / 1e6:.0f} MB read")
    sets = {}
    for name, folder in (("train (May, June)", TRAIN_DIR), ("September test", SEPT_DIR),
                         ("October test", OCT_DIR), ("August calibration", CALIB_DIR)):
        parts = pd.concat(pd.read_parquet(p, columns=["game_idx", "month"]) for p in sorted(folder.glob("*.parquet")))
        sets[name] = (set(parts["game_idx"]), set(parts["month"]))
        print(f"{name}: {len(sets[name][0])} games, {len(parts)} positions, months {sorted(sets[name][1])}")
    ids, months = sets["August calibration"]
    for other in ("train (May, June)", "September test", "October test"):
        shared_ids, shared_months = ids & sets[other][0], months & sets[other][1]
        print(f"August against {other}: {len(shared_ids)} shared games, shared months {sorted(shared_months)}")
        if shared_ids or shared_months:
            raise SystemExit("STOP: the calibration set overlaps another set.")


# --- Calibrators --------------------------------------------------------------------------------

def _loss(y_num, p):
    return float(-np.log(np.clip(p[np.arange(len(y_num)), y_num], EPS, 1)).mean())


class Temperature:
    """p' proportional to p ** (1 / T): one parameter, applied to the log probabilities."""
    name = "temperature scaling"

    def fit(self, p, y_num):
        logp = np.log(np.clip(p, EPS, 1))
        self.T = minimize_scalar(lambda t: _loss(y_num, self._apply(logp, t)),
                                 bounds=(0.2, 5.0), method="bounded").x
        return self

    @staticmethod
    def _apply(logp, t):
        z = logp / t
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def transform(self, p):
        return self._apply(np.log(np.clip(p, EPS, 1)), self.T)

    def describe(self):
        return f"T = {self.T:.4f}"


class Isotonic:
    """One isotonic regression per class on that class's probability, then renormalised."""
    name = "per-class isotonic"

    def fit(self, p, y_num):
        self.models = [IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p[:, k], y_num == k)
                       for k in range(3)]
        return self

    def transform(self, p):
        q = np.column_stack([m.predict(p[:, k]) for k, m in enumerate(self.models)])
        q = np.clip(q, 1e-6, 1)
        return q / q.sum(axis=1, keepdims=True)

    def describe(self):
        return "3 isotonic curves"


class LogitShift:
    """Adds delta to log P(White) - log P(Black) (half to each side), draw untouched, renormalised."""
    name = "logit shift (White against Black)"

    def fit(self, p, y_num):
        self.delta = minimize_scalar(lambda d: _loss(y_num, self._apply(p, d)),
                                     bounds=(-3, 3), method="bounded").x
        return self

    @staticmethod
    def _apply(p, d):
        q = p.copy()
        q[:, W] *= np.exp(d / 2)
        q[:, B] *= np.exp(-d / 2)
        return q / q.sum(axis=1, keepdims=True)

    def transform(self, p):
        return self._apply(p, self.delta)

    def describe(self):
        return f"delta = {self.delta:+.4f}"


CALIBRATORS = [Temperature, Isotonic, LogitShift]


# --- Helpers ---------------------------------------------------------------------------------------

def predict(model, names, rows):
    return model_proba(model, ordered_features(rows, names, model).astype(float))   # CLASSES order


def numeric(y):
    return np.array([CLASSES.index(v) for v in y])


def bootstrap_rows(label, y, games, p_new, p_old):
    """Paired bootstrap by game of (calibrated minus uncalibrated), log loss and Brier."""
    per_game = pd.DataFrame({"game": games, "ll_new": per_game_log_loss(y, p_new), "ll_old": per_game_log_loss(y, p_old),
                             "br_new": per_row_brier(y, p_new), "br_old": per_row_brier(y, p_old)})
    per_game = per_game.groupby("game").mean()
    out = []
    for metric, a, b in (("log loss", "ll_new", "ll_old"), ("Brier", "br_new", "br_old")):
        r = paired_bootstrap(per_game[a].to_numpy(), per_game[b].to_numpy())
        print(f"{label}, {metric}: {r['mean_diff']:+.4f} (95% range {r['low']:+.4f} to {r['high']:+.4f}; "
              "negative = calibrated is better)")
        out.append({"slice_type": "bootstrap", "slice": metric, "n_games": len(per_game), "diff": r["mean_diff"],
                    "diff_low": r["low"], "diff_high": r["high"]})
    return out


# --- Chess.com games ---------------------------------------------------------------------------------

def find_pgn():
    if os.environ.get("PRIVATE_PGN"):
        path = Path(os.environ["PRIVATE_PGN"])
        return path if path.is_file() else None
    found = sorted(Path("data").glob("*.pgn"))
    return found[0] if len(found) == 1 else None


def read_private_games(text):
    """One row per game with ratings, result, date and moves only (no names)."""
    rows = []
    for chunk in GAME_SPLIT_RE.split(text):
        headers = dict(HEADER_RE.findall(chunk))
        if not headers:
            continue
        try:
            white, black = int(headers.get("WhiteElo", "")), int(headers.get("BlackElo", ""))
        except ValueError:
            continue
        if headers.get("Result") not in RESULTS:
            continue
        value = headers.get("TimeControl", "-")
        clock = None if "/" in value else parse_time_control(value)
        base, inc = (clock[0] / 60, clock[1]) if clock else (np.nan, np.nan)
        date = (headers.get("UTCDate") or headers.get("Date") or "") + " " + (headers.get("UTCTime") or "")
        rows.append({"white_rating": white, "black_rating": black, "result": headers["Result"],
                     "base_minutes": base, "increment_seconds": inc, "time_group": time_group(base, inc),
                     "month": "private", "ends_on_time": False, "sort_key": date.strip(),
                     "movetext": HEADER_RE.sub("", chunk).strip()})
    games = pd.DataFrame(rows)
    if not games["sort_key"].map(lambda s: bool(re.match(r"\d{4}\.\d\d\.\d\d", s))).all():
        raise SystemExit("STOP: some games have no readable date, so they cannot be split by date.")
    games = games.sort_values("sort_key", kind="stable").reset_index(drop=True)
    games.insert(0, "game_idx", np.arange(len(games)))       # 0 = oldest
    return games


def platform_check(model, names, chosen, out):
    path = find_pgn()
    if path is None:
        print("\nSkipped step 4: the private PGN file was not found (set PRIVATE_PGN to its path).")
        return
    games = read_private_games(path.read_text(encoding="utf-8", errors="replace"))
    rows = build_rows(games.drop(columns="sort_key"))
    rows = rows[rows["ply"].between(5, 120)].reset_index(drop=True)
    y = rows["winner"].to_numpy()
    p = predict(model, names, rows)
    pc = chosen.transform(p)
    score = rows["winner"].map({"white": 1.0, "draw": 0.5, "black": 0.0}).to_numpy()
    print(f"\n=== Step 4: one player's Chess.com games (all as White), {rows['game_idx'].nunique()} games, "
          f"{len(rows)} positions ===")

    def report(label, probs, mask, group):
        s = slice_scores(y[mask], probs[mask])
        expected = (probs[mask, W] + 0.5 * probs[mask, D]).mean()
        print(f"  {label:44s} log loss {s['log_loss']:.4f}, calibration error {s['ece']:.4f}, "
              f"mean expected White score {expected:.3f} (real {score[mask].mean():.3f})")
        out.append({"dataset": "Chess.com, one player as White", "slice_type": group, "slice": label,
                    "model": label, "n_positions": int(mask.sum()),
                    "n_games": int(rows.loc[mask, "game_idx"].nunique()), **s,
                    "mean_expected_score": expected, "real_white_score": score[mask].mean()})

    everything = np.ones(len(rows), bool)
    report("uncalibrated", p, everything, "all games")
    report(f"August-calibrated ({chosen.name})", pc, everything, "all games")

    # Earlier half of the games (by date) to fit a one-parameter shift, later half to score it.
    cut = games["game_idx"].iloc[len(games) // 2]
    early = (rows["game_idx"] < cut).to_numpy()
    late = ~early
    shift = LogitShift().fit(p[early], numeric(y[early]))
    ps = shift.transform(p)
    print(f"  Personal logit shift fitted on the earlier half ({rows.loc[early, 'game_idx'].nunique()} games): "
          f"{shift.describe()}; scored on the later half ({rows.loc[late, 'game_idx'].nunique()} games):")
    report("later half, uncalibrated", p, late, "later half")
    report("later half, August-calibrated", pc, late, "later half")
    report("later half, personal shift from earlier half", ps, late, "later half")
    out.append({"dataset": "Chess.com, one player as White", "slice_type": "personal shift",
                "slice": "fitted on the earlier half", "model": "logit shift", "diff": shift.delta})
    for row in bootstrap_rows("  later half, personal shift minus uncalibrated", y[late],
                              rows.loc[late, "game_idx"].to_numpy(), ps[late], p[late]):
        out.append({"dataset": "Chess.com, one player as White", "model": "personal shift minus uncalibrated",
                    **row})


# --- Steps 2 to 5 ------------------------------------------------------------------------------------

def run():
    bundle = load_bundle(models=APP_MODELS)
    model, names = bundle["with_ratings"], bundle["meta"]["features_with_ratings"]
    out = []

    # Step 2: fit and choose on August only.
    calib = load_parts(CALIB_DIR)
    if set(calib["month"]) != {"2021-08"}:
        raise SystemExit("STOP: the calibration set is not August 2021.")
    y_cal = numeric(calib["winner"].to_numpy())
    p_cal = predict(model, names, calib)
    groups = calib["game_idx"].to_numpy()
    print(f"=== Step 2: calibrators fitted on August 2021 ({len(np.unique(groups))} games, {len(calib)} positions) ===")
    print(f"Uncalibrated log loss on August: {_loss(y_cal, p_cal):.4f}")
    cv = {"none": []}
    cv.update({c.name: [] for c in CALIBRATORS})
    for fit_idx, check_idx in GroupKFold(n_splits=5).split(p_cal, y_cal, groups):
        assert not set(groups[fit_idx]) & set(groups[check_idx])
        cv["none"].append(_loss(y_cal[check_idx], p_cal[check_idx]))
        for cls in CALIBRATORS:
            fitted = cls().fit(p_cal[fit_idx], y_cal[fit_idx])
            cv[cls.name].append(_loss(y_cal[check_idx], fitted.transform(p_cal[check_idx])))
    print("5-fold cross-validated log loss on August (grouped by game):")
    for name, losses in cv.items():
        print(f"  {name:36s} {np.mean(losses):.5f}")
        out.append({"dataset": "August 2021, 5-fold CV by game", "slice_type": "calibrator choice",
                    "slice": "mean of folds", "model": name, "log_loss": float(np.mean(losses))})
    best = min(CALIBRATORS, key=lambda c: np.mean(cv[c.name]))
    chosen = best().fit(p_cal, y_cal)
    print(f"Chosen (lowest cross-validated log loss among the three): {chosen.name}, refit on all of August: "
          f"{chosen.describe()}")
    if np.mean(cv["none"]) <= np.mean(cv[best.name]):
        print("Note: no calibration scored as well or better than the chosen calibrator in cross-validation.")

    # Step 3: October, second use, analysis only.
    print("\n=== Step 3: October 2021, the second use of this month, for analysis only "
          "(no choice is made on it) ===")
    octo = load_parts(OCT_DIR)
    y = octo["winner"].to_numpy()
    p = predict(model, names, octo)
    pc = chosen.transform(p)
    slices = [("overall", "all", np.ones(len(octo), bool))]
    slices += [("time group", g, (octo["time_group"] == g).to_numpy()) for g in ("bullet", "blitz", "rapid", "classical")]
    slices += [("termination", "ends on time", octo["ends_on_time"].to_numpy()),
               ("termination", "does not end on time", ~octo["ends_on_time"].to_numpy())]
    table = []
    for slice_type, label, mask in slices:
        for name, probs in (("uncalibrated", p), (f"calibrated ({chosen.name})", pc)):
            table.append({"dataset": "October 2021 (second use, analysis only)", "slice_type": slice_type,
                          "slice": label, "model": name, "n_positions": int(mask.sum()),
                          "n_games": int(octo.loc[mask, "game_idx"].nunique()), **slice_scores(y[mask], probs[mask])})
    shown = pd.DataFrame(table).drop(columns=["dataset", "accuracy"]).round(4)
    print(shown.to_string(index=False))
    out += table
    for row in bootstrap_rows("October, calibrated minus uncalibrated", y, octo["game_idx"].to_numpy(), pc, p):
        out.append({"dataset": "October 2021 (second use, analysis only)", "model": "calibrated minus uncalibrated",
                    **row})

    # Step 4: the platform shift.
    platform_check(model, names, chosen, out)

    pd.DataFrame(out).round(4).to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved {RESULTS_PATH} (aggregate rows only)")


if __name__ == "__main__":
    stages = {"build": build, "run": run}
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        raise SystemExit("Usage: python -m experiments.calibration_experiments {build|run}")
    pd.set_option("display.width", 240)
    stages[sys.argv[1]]()
