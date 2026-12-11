"""
The "Before the game" tab: enter two ratings and see the chances of a
white win, a draw and a black win.

The model is a logistic regression on one feature, White's rating minus
Black's, trained by experiments/train_pregame_model.py on about 100,000
rated Lichess games from May and June 2021.
"""

import joblib
import pandas as pd
import streamlit as st

from chess_app.paths import PREGAME_MODEL, RESULTS_DIR
from chess_app.style import outcome_bar

CHART_PATH = RESULTS_DIR / "pregame_accuracy_by_gap.png"

# From docs/results/pregame_results.csv (October 2021, 19,978 games the
# model never saw). tests/test_pregame_page.py checks they still match.
TEST_ACCURACY = 0.5417
ALWAYS_WHITE_ACCURACY = 0.4993


# st.cache_resource loads the model once, not on every change of an input.
@st.cache_resource
def load_model():
    return joblib.load(PREGAME_MODEL)


def probabilities(model, white_rating, black_rating):
    """{"white": p, "draw": p, "black": p} for one pair of ratings."""
    features = pd.DataFrame({"rating_diff": [white_rating - black_rating]})
    return dict(zip(model.classes_, model.predict_proba(features)[0]))


def render():
    """Draw the whole "Before the game" tab."""
    model = load_model()

    left, right = st.columns(2)
    white_rating = left.number_input("White rating", min_value=100, max_value=3000, value=1500, step=10)
    black_rating = right.number_input("Black rating", min_value=100, max_value=3000, value=1500, step=10)
    st.caption(f"Rating difference (White minus Black): {white_rating - black_rating:+d}")

    p = probabilities(model, white_rating, black_rating)
    col1, col2, col3 = st.columns(3)
    col1.metric("White wins", f"{p['white']:.1%}")
    col2.metric("Draw", f"{p['draw']:.1%}")
    col3.metric("Black wins", f"{p['black']:.1%}")
    outcome_bar([
        ("White wins", p["white"], "win"),
        ("Draw", p["draw"], "draw"),
        ("Black wins", p["black"], "loss"),
    ])

    # Only White and Black are compared: a draw is almost never the most likely result.
    if p["white"] > p["black"]:
        st.success(f"White is more likely to win ({p['white']:.1%}).")
    elif p["black"] > p["white"]:
        st.success(f"Black is more likely to win ({p['black']:.1%}).")
    else:
        st.info("White and Black are equally likely to win.")

    st.caption(
        "Want odds based on your own past games? Upload them in the \"Your games\" tab."
    )

    with st.expander("How good is this prediction?"):
        st.markdown(
            "- **Model:** logistic regression on one number, the rating difference, "
            "trained on about 100,000 rated Lichess games from 2021.\n"
            f"- **Accuracy:** {TEST_ACCURACY:.0%} of results predicted correctly on "
            "20,000 later games it never saw (always guessing White gets "
            f"{ALWAYS_WHITE_ACCURACY:.0%}). Most of those games were between "
            "players with similar ratings, which is hard to call.\n"
            "- **Draws:** only about 4% of these games were draws, and ratings alone "
            "cannot tell which ones. Treat the draw chance as a rough base rate."
        )
        st.image(
            str(CHART_PATH),
            caption="The bigger the rating gap, the easier the result is to predict "
            "(October 2021 Lichess games).",
        )
