"""
Chess Outcome Predictor: who is likely to win a chess game?

Start it with:  streamlit run app.py

Each tab lives in its own module in chess_app/.
"""

import streamlit as st

from chess_app import analysis_page, live_game_page, pregame_page, results_page

# Must be the first Streamlit command on the page.
st.set_page_config(page_title="Chess outcome predictor", layout="centered")

st.title("Chess Outcome Predictor")
st.write(
    "Estimates the chances of a white win, a draw and a black win: **before a game** "
    "from the two players' ratings, or **move by move** for a game you paste. "
    "The models learned from about 100,000 rated Lichess games from 2021."
)

before, yours, moves, accuracy = st.tabs(
    ["Before the game", "Your games", "Move by move", "How accurate is it?"]
)
with before:
    pregame_page.render()
with yours:
    analysis_page.render()
with moves:
    live_game_page.render()
with accuracy:
    results_page.render()
