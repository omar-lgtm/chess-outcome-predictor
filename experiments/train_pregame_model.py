"""
Train the pre-game model the app uses: a logistic regression on one
feature, the rating gap (White's rating minus Black's), that gives the
chances of a white win, a draw and a black win.

Data: the same 2021 Lichess games the live models use (Hugging Face copy of
the Lichess database, sampled by experiments/big_data_tools.py).
    Train: 99,887 rated games from May and June 2021.
    Test:  19,978 rated games from October 2021, never used for training.
The parquet parts hold one row per position; this script keeps one row per
game. Only the two pre-game ratings and the result are read.

There is nothing to tune (one feature, default settings), so the test month
is scored once, for the report. The first pre-game model (trained on the
Kaggle games in a notebook that is not in this repository) is scored on the
same games for comparison, and on the Kaggle test split if data/games.csv
is here.

Writes:
    models/pregame_model.joblib                  the model the app loads
    docs/results/pregame_results.csv             the scores
    docs/results/pregame_accuracy_by_gap.png     the chart in the app

Run from the project folder:  python -m experiments.train_pregame_model
"""

import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning
from sklearn.linear_model import LogisticRegression

from chess_app.paths import DATA_DIR, KAGGLE_PREGAME_MODEL, PREGAME_MODEL, RESULTS_DIR
from experiments.general_experiments import (
    CLASSES, drop_duplicate_ids, model_proba, paired_bootstrap, per_game_log_loss, scores,
    split_like_original,
)

TRAIN_DIR = DATA_DIR / "biglichess" / "train_parts"     # May and June 2021
TEST_DIR = DATA_DIR / "biglichess" / "test_oct_parts"   # October 2021
KAGGLE_CSV = DATA_DIR / "games.csv"
RESULTS_PATH = RESULTS_DIR / "pregame_results.csv"
CHART_PATH = RESULTS_DIR / "pregame_accuracy_by_gap.png"

COLUMNS = ["game_idx", "winner", "rating_diff", "white_rating", "black_rating"]
GAP_BANDS = [(0, 50), (50, 100), (100, 200), (200, 400), (400, None)]
NEW_MODEL = "2021 model (in the app)"
OLD_MODEL = "Kaggle model (before)"
NO_RATINGS = "Class shares, no ratings"

HOW_TO_GET_DATA = """\
STOP: the 2021 Lichess games are not in {folder}.
They are sampled from the Hugging Face copy of the Lichess database (about 1 GB is
downloaded; needs pyarrow, huggingface_hub and fsspec). From the project folder:

    pip install pyarrow huggingface_hub fsspec
    python -c "from experiments.big_data_tools import build_parts as b; b('train', '2021-05', 50000, 11, 'data/biglichess/train_parts'); b('train', '2021-06', 50000, 12, 'data/biglichess/train_parts')"
    python -m experiments.large_model_experiments build     # October 2021, the test month

Then run this script again."""


def load_games(folder):
    """One row per game (the parts have one row per position) with the rating gap and result."""
    paths = sorted(folder.glob("*.parquet"))
    if not paths:
        raise SystemExit(HOW_TO_GET_DATA.format(folder=folder))
    rows = pd.concat((pd.read_parquet(p, columns=COLUMNS) for p in paths), ignore_index=True)
    games = rows.drop_duplicates("game_idx").reset_index(drop=True)
    if not (games["rating_diff"] == games["white_rating"] - games["black_rating"]).all():
        raise SystemExit("STOP: rating_diff is not White's rating minus Black's.")
    if not games["winner"].isin(CLASSES).all():
        raise SystemExit("STOP: unexpected results in the winner column.")
    return games


def train(games):
    """The logistic regression on the rating gap, with text labels as the app expects."""
    model = LogisticRegression(max_iter=1000)
    model.fit(games[["rating_diff"]], games["winner"])
    assert list(model.classes_) == CLASSES
    return model


def score_rows(dataset, y, probas):
    """One results row per model: accuracy, log loss and Brier score, per game."""
    rows = []
    for name, proba in probas.items():
        s = scores(y, proba)
        rows.append({"dataset": dataset, "model": name, "games": len(y),
                     "accuracy": round(s["test_accuracy"], 4), "log_loss": round(s["test_log_loss"], 4),
                     "brier": round(s["test_brier"], 4)})
    return rows


def band_label(low, high):
    return f"{low}+" if high is None else f"{low} to {high}"


def accuracy_by_gap(games, proba):
    """Accuracy of the model by the size of the rating gap (either colour)."""
    gap = games["rating_diff"].abs().to_numpy()
    right = np.array(CLASSES)[proba.argmax(axis=1)] == games["winner"].to_numpy()
    table = []
    for low, high in GAP_BANDS:
        inside = (gap >= low) & ((gap < high) if high is not None else True)
        table.append({"band": band_label(low, high), "games": int(inside.sum()),
                      "accuracy": float(right[inside].mean())})
    return pd.DataFrame(table)


def chart(table, always_white, path):
    """Bar chart of accuracy by rating gap, with the 'always White' line for reference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#1F2933", "#5F6B76"
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    x = np.arange(len(table))
    ax.bar(x, table["accuracy"], width=0.6, color="#2F6F5E", zorder=2)
    for i, row in table.iterrows():
        ax.text(i, row["accuracy"] + 0.015, f"{row['accuracy']:.0%}", ha="center", va="bottom",
                fontsize=9, color=ink)
    ax.axhline(always_white, color=muted, linestyle="--", linewidth=1, zorder=3)
    ax.text(-0.45, 0.95, f"Dashed line: always guessing White ({always_white:.0%})",
            ha="left", va="top", fontsize=8, color=muted)
    ax.set_xticks(x, [f"{b}\n({n:,} games)" for b, n in zip(table["band"], table["games"])],
                  fontsize=8, color=ink)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.tick_params(axis="y", labelsize=8, colors=muted)
    ax.set_xlabel("Rating gap between the players (points)", fontsize=9, color=ink)
    ax.set_ylabel("Results predicted correctly", fontsize=9, color=ink)
    ax.grid(axis="y", color="#E4E7EB", linewidth=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#C9CED4")
    ax.tick_params(axis="x", length=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    # scikit-learn 1.6.1 with the installed SciPy warns "Unknown solver options: iprint"; harmless.
    warnings.filterwarnings("ignore", category=OptimizeWarning)

    train_games = load_games(TRAIN_DIR)
    test_games = load_games(TEST_DIR)
    if set(train_games["game_idx"]) & set(test_games["game_idx"]):
        raise SystemExit("STOP: a game is in both the training and the test month.")
    print(f"Training games (May and June 2021): {len(train_games):,}")
    print(f"Test games (October 2021): {len(test_games):,}")

    model = train(train_games)
    old = joblib.load(KAGGLE_PREGAME_MODEL)
    X_test, y_test = test_games[["rating_diff"]], test_games["winner"].to_numpy()
    shares = train_games["winner"].value_counts(normalize=True).reindex(CLASSES).to_numpy()

    probas = {NO_RATINGS: np.tile(shares, (len(test_games), 1)),
              OLD_MODEL: model_proba(old, X_test),
              NEW_MODEL: model_proba(model, X_test)}
    rows = score_rows("Lichess, October 2021", y_test, probas)
    diff = paired_bootstrap(per_game_log_loss(y_test, probas[NEW_MODEL]),
                            per_game_log_loss(y_test, probas[OLD_MODEL]))

    # The Kaggle test split the first model was measured on (optional).
    if KAGGLE_CSV.exists():
        kaggle, _ = drop_duplicate_ids(pd.read_csv(KAGGLE_CSV))
        _, kaggle_test = split_like_original(kaggle)
        X_k = pd.DataFrame({"rating_diff": kaggle_test["white_rating"] - kaggle_test["black_rating"]})
        rows += score_rows("Kaggle test split", kaggle_test["winner"].to_numpy(),
                           {OLD_MODEL: model_proba(old, X_k), NEW_MODEL: model_proba(model, X_k)})
    else:
        print(f"({KAGGLE_CSV} is not here, so the Kaggle comparison is skipped.)")

    results = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    print("\n" + results.to_string(index=False))
    print(f"\nNew minus old log loss on October 2021: {diff['mean_diff']:+.4f} "
          f"(95% range {diff['low']:+.4f} to {diff['high']:+.4f})")

    by_gap = accuracy_by_gap(test_games, probas[NEW_MODEL])
    print("\nAccuracy by rating gap (October 2021):\n" + by_gap.to_string(index=False))
    chart(by_gap, float((y_test == "white").mean()), CHART_PATH)

    PREGAME_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, PREGAME_MODEL)
    print(f"\nSaved {PREGAME_MODEL.name}, {RESULTS_PATH.name} and {CHART_PATH.name}.")


if __name__ == "__main__":
    main()
