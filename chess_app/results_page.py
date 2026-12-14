"""
The "How accurate is it?" tab: how well the models work, read from the results files
in docs/results/. Nothing here computes a new result; every number comes from a csv
file written by the experiment scripts.

A missing file gives a short note instead of an error.
"""

import pandas as pd
import streamlit as st

from chess_app import paths

# The folder with the results files. Tests may point it elsewhere.
RESULTS_DIR = paths.RESULTS_DIR

COLUMNS = {"log_loss": "Log loss", "brier": "Brier", "accuracy": "Accuracy", "ece": "Calibration error"}
DECIMALS = {"Log loss": 4, "Brier": 4, "Accuracy": 3, "Calibration error": 4,
            "Mean expected White score": 3, "Real White score": 3}

SECTIONS = {
    "september": "Fresh test: the first live models on September 2021",
    "october": "Larger models on a final month, October 2021",
    "network": "Neural network comparison, October 2021",
    "clock": "Clock times",
    "engine": "Engine evaluation",
    "chesscom": "One player's Chess.com games",
}

FRESH_NAMES = {
    "(a) pre-game, rating gap": "Pre-game, rating gap only",
    "(b) live, with ratings": "First live model, with ratings",
    "(c) live, position only": "First live model, position only",
}
LARGE_NAMES = {
    "shipped pre-game (rating gap)": "Pre-game, rating gap only",
    "shipped live, with ratings": "First live model, with ratings",
    "shipped live, position only": "First live model, position only",
    "large, with ratings": "Large, with ratings (in the app)",
    "large, position only": "Large, position only (in the app)",
    "large, with time control": "Large, with time control (not in the app)",
}
NETWORK_NAMES = {
    "network A board": "Network A: board only",
    "network B ratings": "Network B: board and ratings",
    "network C hybrid": "Network C: board, ratings and hand-made features",
    "boosting, position only": "Large boosting, position only",
    "boosting, with ratings": "Large boosting, with ratings (in the app)",
    "pre-game, rating gap": "Pre-game, rating gap only",
    "ensemble: best network + boosting with ratings": "Average of network C and large boosting with ratings",
}

CLOCK_NAMES = {
    "large, with ratings (no clock)": "Large, with ratings (no clock)",
    "large, position only (no clock)": "Large, position only (no clock)",
    "(a) ratings + clock": "With ratings plus clock (in the app for games with clocks)",
    "(b) position only + clock": "Position only plus clock (in the app for games with clocks)",
    "(c) ratings + clock + time group": "With ratings plus clock plus time group",
}

ENGINE_NAMES = {
    "current app model, with ratings": "Large, with ratings (no engine)",
    "current app model, position only": "Large, position only (no engine)",
    "control: with ratings, retrained on analysed games (no eval)": "With ratings, retrained on analysed games (no engine)",
    "eval + ratings": "With ratings plus engine (in the app with an engine, no clock times)",
    "eval + position only": "Position only plus engine (in the app with an engine)",
    "eval small (eval, ratings, ply)": "Engine, ratings and ply only",
    "eval + ratings + clock": "With ratings, engine and clock (in the app with an engine and clock times)",
}
OPPOSITE = "material and engine point opposite ways"

# The caveats list from the README ("Caveats for these tests").
CAVEATS = [
    "**One test month per platform.** October 2021 for Lichess and one player's games for "
    "Chess.com. The bootstrap ranges show game-to-game noise, not how much results move from "
    "month to month.",
    "**More data alone is not proven.** Between the first and the large models, the data source "
    "(Kaggle against the 2021 Lichess database), the amount of data and the settings all changed at once.",
    "**The Chess.com bias is unexplained.** Every model expects White to score about 5 points less "
    "than real on these games. I cannot tell whether that comes from the player's rating lagging "
    "behind their play, the scale difference between the two sites, or simply one unusual player.",
    "**Games are not fully independent.** The bootstrap treats games as independent, but players "
    "repeat, especially in one player's own games, so the real uncertainty is wider than the ranges shown.",
    "**Games that end on the clock** cannot be predicted from the board. The clock models help "
    "there, but only for games that have a clock time on every move.",
    "**The clock models were tested on one Lichess month only.** One player's Chess.com file has "
    "no clock comments, so they are untested on Chess.com games.",
    "**Classical games are too few to read.**",
    "**The calibration error is the 5-bin version on P(White wins)** only; it says nothing direct about draws.",
]


def read_results(name):
    """The csv as a DataFrame, or None (with a short note on the page) if it cannot be read."""
    path = RESULTS_DIR / name
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        st.caption(f"The results file {name} is not available, so this table is not shown.")
        return None


def overall_table(df, dataset, names, extra=None):
    """Overall rows of one dataset, models renamed plainly, in the order of names."""
    rows = df[(df["dataset"] == dataset) & (df["slice_type"] == "overall")]
    rows = rows[rows["model"].isin(names)].copy()
    rows["order"] = rows["model"].map({m: i for i, m in enumerate(names)})
    rows = rows.sort_values("order")
    table = pd.DataFrame({"Model": rows["model"].map(names).to_numpy()})
    for column, label in COLUMNS.items():
        if column in rows:
            table[label] = rows[column].to_numpy()
    if extra is not None:
        table = table.merge(extra, on="Model", how="left")
    return table


def show_table(table):
    if table is None or table.empty:
        st.caption("No overall rows were found in the results file.")
        return
    rounded = table.copy()
    for column, places in DECIMALS.items():
        if column in rounded:
            rounded[column] = rounded[column].round(places)
    st.dataframe(rounded, hide_index=True, width="stretch")


def show_image(name, alt):
    path = RESULTS_DIR / name
    if path.is_file():
        st.image(str(path), width="stretch", alt=alt)


def headline_numbers():
    """
    The three accuracies at the top of the tab and the README, all on October 2021
    Lichess games the models never saw: before the game (per game), and during
    the game without and with clock times (per position). None if a file is missing.
    """
    try:
        pre = pd.read_csv(RESULTS_DIR / "pregame_results.csv")
        large = pd.read_csv(RESULTS_DIR / "large_model_results.csv")
        clock = pd.read_csv(RESULTS_DIR / "clock_results.csv")
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return None

    def overall(df, dataset, model):
        row = df[(df["dataset"] == dataset) & (df["slice_type"] == "overall") & (df["model"] == model)]
        return float(row["accuracy"].iloc[0])

    pre_oct = pre[pre["dataset"] == "Lichess, October 2021"].set_index("model")["accuracy"]
    return {
        "before_game": float(pre_oct["2021 model (in the app)"]),
        "always_white": float(pre_oct["Class shares, no ratings"]),
        "move_by_move": overall(large, "final test 2021-10", "large, with ratings"),
        "with_clock": overall(clock, "final test 2021-10", "(a) ratings + clock"),
    }


def render():
    """Draw the whole "How accurate is it?" tab."""
    st.header("How well does it work?")
    numbers = headline_numbers()
    if numbers is not None:
        st.markdown(
            "**In short**, on Lichess games from October 2021 that the models never saw:\n"
            f"- **Before the game**, the ratings alone call {numbers['before_game']:.0%} of results "
            f"correctly (always guessing White: {numbers['always_white']:.0%}). Most games are between "
            "players of similar strength, which is hard to call.\n"
            f"- **Move by move**, the position and ratings call {numbers['move_by_move']:.0%} of "
            "results correctly, counted over positions from move 3 to move 60.\n"
            f"- **With clock times**, that rises to {numbers['with_clock']:.0%}, mostly because the "
            "model can see who is running out of time."
        )
    st.subheader("The details")
    st.write(
        "These tables come from the results files of the experiments in this repository. "
        "Each test month was scored once, every row is per position (one every 5 plies, from "
        "ply 5 to 120), and lower log loss, Brier score and calibration error are better. "
        "The pre-game rows are the first pre-game model, trained on Kaggle games; the one in "
        "the app now, retrained on 2021 games, scores almost the same."
    )

    st.subheader(SECTIONS["september"])
    st.write("The first live models, trained on Kaggle Lichess games, on 19,980 new games "
             "from September 2021.")
    df = read_results("fresh_test_results.csv")
    if df is not None:
        show_table(overall_table(df, "fresh 2021-09", FRESH_NAMES))
        show_image("fresh_test_curve.png", "Log loss by ply of the first live models on September 2021")

    st.subheader(SECTIONS["october"])
    st.write("The app now uses the large models, trained on about 100,000 Lichess games from "
             "May and June 2021. The time-control variant is not in the app.")
    df = read_results("large_model_results.csv")
    if df is not None:
        show_table(overall_table(df, "final test 2021-10", LARGE_NAMES))
        show_image("large_model_curve.png", "Log loss by ply of the first and the large models on October 2021")

    st.subheader(SECTIONS["network"])
    st.write("A small convolutional network on the board, trained on half of the training games "
             "with one seed and no tuning, next to the large gradient boosting models.")
    df = read_results("nn_results.csv")
    if df is not None:
        show_table(overall_table(df, "final test 2021-10", NETWORK_NAMES))
        show_image("nn_curve.png", "Validation log loss per epoch of the three networks")

    st.subheader(SECTIONS["clock"])
    st.write("The same games with the time left on each clock added, scored once on October 2021. "
             "The clock models are much better, almost entirely on games that end on time: the gain "
             "comes from seeing who is short of time, not from judging positions better.")
    df = read_results("clock_results.csv")
    if df is not None:
        show_table(overall_table(df, "final test 2021-10", CLOCK_NAMES))
        show_image("clock_curve.png", "Log loss by ply on October 2021, with and without clock features")

    st.subheader(SECTIONS["engine"])
    st.write("The live models only see material and simple position features, so they miss tactics. "
             "These models also see Stockfish's evaluation of each position, learned from about "
             "40,000 Lichess games from May and June 2021 that had been analysed on Lichess, and "
             "were scored once on 10,000 analysed games from October 2021. Analysed games are not a "
             "random sample, so every model here, including the ones without an engine, is scored "
             "on the same analysed games.")
    df = read_results("engine_results.csv")
    if df is not None:
        show_table(overall_table(df, "final test 2021-10", ENGINE_NAMES))
        rows = df[(df["slice_type"] == "material vs engine") & (df["slice"] == OPPOSITE)]
        names = {"current app model, with ratings": "the large model with ratings",
                 "eval + ratings": "the engine model with ratings"}
        rows = rows[rows["model"].isin(names)].set_index("model")
        if len(rows) == 2:
            old, new = rows.loc["current app model, with ratings"], rows.loc["eval + ratings"]
            st.write(f"The gain is largest where material misleads. In the {int(new['n_positions']):,} "
                     "positions where material and the engine point opposite ways (for example "
                     f"after a sacrifice), {names['current app model, with ratings']} picks the "
                     f"winner {old['accuracy']:.0%} of the time and "
                     f"{names['eval + ratings']} {new['accuracy']:.0%}.")
        show_image("engine_curve.png", "Log loss by ply on October 2021, with and without the engine evaluation")
        st.write("With an engine evaluation, clock times and both ratings, the app uses the model "
                 "with the engine and the clock. Almost all of its gain over the engine model with "
                 "ratings comes from games decided on time; in games that do not end on time the "
                 "two score about the same.")

    st.subheader(SECTIONS["chesscom"])
    st.write("This is one player's games, all as White. It is not a general result for Chess.com.")
    df = read_results("external_check_results.csv")
    if df is not None:
        dataset = "Chess.com, one player as White"
        bias = df[(df["dataset"] == dataset) & (df["slice_type"] == "bias")]
        extra = pd.DataFrame({"Model": bias["model"].map(LARGE_NAMES).to_numpy(),
                              "Mean expected White score": bias["mean_expected_score"].to_numpy(),
                              "Real White score": bias["real_white_score"].to_numpy()})
        table = overall_table(df, dataset, LARGE_NAMES, extra)
        show_table(table.drop(columns=["Accuracy"], errors="ignore"))

    st.subheader("Reliability of the large model with ratings")
    if (RESULTS_DIR / "reliability.png").is_file():
        show_image("reliability.png", "Predicted against observed rates for White wins, draws and "
                                      "Black wins, October 2021, in 10 equal-count bins")
    else:
        st.caption("The reliability chart is not available.")

    st.subheader("What this does not show")
    st.markdown("\n".join(f"- {item}" for item in CAVEATS))
