"""
"Your odds against an opponent", shown at the bottom of the "Your games"
tab once games are uploaded. Three answers side by side: the general
model, a personal curve fitted on the user's own games, and the user's
actual record in similar past games.
"""

import streamlit as st

from chess_app.calculator_tools import (
    MIN_GAMES, MIN_SIMILAR, bootstrap_param_sets, default_rating, general_odds,
    option_summary, personal_prediction, similar_record,
)
from chess_app.pregame_page import load_model
from chess_app.style import outcome_bar

# Where the personal curve's fitted parameters are kept for this session,
# with the fingerprint of the games they were fitted on.
PARAMS_KEY = "my_games_params"


def personal_params(stored):
    """
    The bootstrap fits for the stored games, computed once per file.

    They are kept in session state next to the games' fingerprint (number
    of games plus first and last date), so a rerun only compares that small
    fingerprint instead of hashing the whole table. Returns (param_info,
    error message or None). param_info is None when there are too few games.
    """
    games = stored["games"]
    saved = st.session_state.get(PARAMS_KEY)
    if saved is None or saved["fingerprint"] != stored["fingerprint"]:
        param_info, error = None, None
        if len(games) >= MIN_GAMES:
            with st.spinner("Fitting your personal curve..."):
                try:
                    param_info = bootstrap_param_sets(games)
                except ValueError as problem:
                    error = str(problem)
        saved = {"fingerprint": stored["fingerprint"], "param_info": param_info, "error": error}
        st.session_state[PARAMS_KEY] = saved
    return saved["param_info"], saved["error"]


def render(stored):
    """Draw the section for the games stored in this session (see analysis_page.GAMES_KEY)."""
    st.header("Your odds against an opponent")
    games = stored["games"]
    summary = option_summary(games)

    # --- Choices -----------------------------------------------------------
    colour_label = st.radio("Your colour", ["White", "Black"], horizontal=True,
                            key="odds_colour")
    colour = colour_label.lower()

    counts = dict(summary["time_groups"])
    time_label = st.selectbox(
        "Time control",
        ["Any"] + list(counts),
        format_func=lambda g: (
            f"Any ({summary['n_games']} games)" if g == "Any" else f"{g} ({counts[g]} games)"
        ),
        key="odds_time",
    )
    time_group = None if time_label == "Any" else time_label

    # The keys include the time group and colour, so the boxes are
    # pre-filled again whenever those choices change.
    start = min(max(default_rating(games, time_group), 100), 3000)
    left, right = st.columns(2)
    my_rating = left.number_input(
        "Your rating", min_value=100, max_value=3000, value=start, step=10,
        key=f"odds_my_{time_label}_{colour}",
    )
    opp_rating = right.number_input(
        "Opponent rating", min_value=100, max_value=3000, value=start, step=10,
        key=f"odds_opp_{time_label}_{colour}",
    )
    gap = my_rating - opp_rating
    st.caption(f"Rating gap (your rating minus your opponent's): {gap:+d}")

    # --- The three answers -------------------------------------------------
    param_info, fit_error = personal_params(stored)
    general = general_odds(load_model(), my_rating, opp_rating, colour)
    personal = personal_prediction(games, param_info, gap, colour)
    similar = similar_record(games, colour, time_group, gap)

    col1, col2, col3 = st.columns(3)
    with col1, st.container(border=True):
        st.subheader("General model")
        st.metric("Expected score", f"{general['expected_score']:.1%}")
        outcome_bar([
            ("Win", general["win"], "win"),
            ("Draw", general["draw"], "draw"),
            ("Loss", general["loss"], "loss"),
        ])
        st.caption("Trained on about 100,000 Lichess games, not on your own games.")

    with col2, st.container(border=True):
        st.subheader("Your personal curve")
        if fit_error:
            st.warning(fit_error)
        elif personal["status"] == "ok":
            st.metric("Expected score", f"{personal['point']:.1%}")
            st.caption(
                f"Likely range {personal['low']:.1%} to {personal['high']:.1%}, "
                f"from {personal['n_games']} of your games."
            )
        else:
            st.info(personal["message"])

    with col3, st.container(border=True):
        st.subheader("Your record in similar games")
        where = f"as {colour_label}" + (f", {time_group}" if time_group else "")
        if similar["enough"]:
            st.metric("Score", f"{similar['score']:.1%}")
            st.caption(
                f"Range {similar['low']:.1%} to {similar['high']:.1%}, from "
                f"{similar['n']} games {where} with a rating gap within "
                f"{similar['window_used']} points of this one."
            )
        else:
            st.info(
                f"Not enough similar games: {similar['n']} games {where} with a "
                f"rating gap within {similar['window_used']} points of this one, "
                f"and at least {MIN_SIMILAR} are needed."
            )

    with st.expander("How to read this"):
        st.markdown(
            "- **Expected score** counts a win as 1 point and a draw as half a "
            "point, so 60% means about 0.6 points per game on average.\n"
            "- **Your personal curve** uses only the rating gap, not the time "
            "control, because testing showed that time control and other "
            "features added nothing measurable.\n"
            "- **The range** comes from refitting the curve on many resampled "
            "versions of your own games.\n"
            f"- The personal number is hidden when you have fewer than {MIN_GAMES} "
            "games, or when the rating gap is outside the range where you have "
            "most of your games.\n"
            "- **Your record in similar games** is simply your average score in "
            "past games like this one.\n"
            "- Chess.com and Lichess ratings are on different scales, so the "
            "general model may not fit Chess.com ratings well."
        )
