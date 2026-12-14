"""
Checks for the engine-and-clock model in the "Move by move" tab (the
evaluation, the clock times and the ratings together), on made-up games with
made-up clock times and made-up evaluations only (no real games, no real
names). Stockfish is switched off, so the game's own [%eval] comments are the
evaluation.

Run it with:  python -m tests.test_live_engine_clock
"""

import os

os.environ["STOCKFISH_PATH"] = "none"

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from chess_app.clock_tools import CLOCK_FEATURES, clock_features, parse_clocks
from chess_app.engine_tools import EVAL_FEATURES, eval_features, parse_evals
from chess_app.live_game_page import CLOCK_EXAMPLE_MOVES, TEXT_KEY, clock_text, game_clocks, game_evals
from chess_app.live_model_tools import (
    MODEL_FILES, load_bundle, ordered_features, predict_curve, rows_at_plies,
)

N = len(CLOCK_EXAMPLE_MOVES)
MOVES_TEXT = " ".join(CLOCK_EXAMPLE_MOVES)


def made_up_game(white_left, black_left, evals, ratings=("1600", "1500"), time_control="180"):
    """The example moves with a clock and an [%eval] comment after every move."""
    parts = []
    for ply, san in enumerate(CLOCK_EXAMPLE_MOVES, start=1):
        k = (ply + 1) // 2
        left = white_left(k) if ply % 2 == 1 else black_left(k)
        number = f"{k}. " if ply % 2 == 1 else f"{k}... "
        parts.append(f"{number}{san} {{ [%eval {evals[ply - 1]}] [%clk {clock_text(left)}] }}")
    headers = '[Event "Made-up game"]\n[White "Zebedee Testplayer"]\n[Black "Quentin Madeupname"]\n'
    if ratings is not None:
        headers += f'[WhiteElo "{ratings[0]}"]\n[BlackElo "{ratings[1]}"]\n'
    headers += f'[TimeControl "{time_control}"]\n'
    return headers + "\n" + " ".join(parts) + " *"


def movetext(text):
    """The text after the headers."""
    return text.split("\n\n", 1)[1]


def steady(k):
    return 180 - 2 * (k - 1)


def short(k):
    """Down to 3 seconds by move 20."""
    return max(3, 180 - 9 * k)


LEVEL = [f"{0.05 * (i % 3):.2f}" for i in range(N)]          # a level game, made-up evaluations
TEXT = made_up_game(steady, short, LEVEL)

# Test 1: the bundle loads the shipped model with the training feature order
# (live features, then clock, then engine) and has no position-only model.
bundle = load_bundle(models="engine_clock")
names = bundle["meta"]["features_with_ratings"]
base = load_bundle(models="large")["meta"]["features_with_ratings"]
assert names == base + CLOCK_FEATURES + EVAL_FEATURES
assert list(bundle["with_ratings"].feature_names_in_) == names
assert bundle["position_only"] is None and MODEL_FILES["engine_clock"][1] is None
print("Test 1 passed: the engine-and-clock model loads with its 62 features in training order")

# Test 2: predict_curve gives the same numbers as building the features by hand.
clocks = parse_clocks(movetext(TEXT))
pawns, mates = parse_evals(movetext(TEXT))
assert len(clocks) == N and not np.isnan(clocks).any()
clock_info = {"clocks": clocks, "base_seconds": 180.0, "increment_seconds": 0.0}
eval_info = {"pawns": pawns, "mates": mates}
curve = predict_curve(MOVES_TEXT, 1600, 1500, bundle=bundle, clock_info=clock_info, eval_info=eval_info)
assert len(curve) == N + 1
plies = [5, 20, 33, N]
rows = pd.DataFrame(rows_at_plies(0, MOVES_TEXT, {"white_rating": 1600, "black_rating": 1500}, plies))
for name in CLOCK_FEATURES + EVAL_FEATURES:
    rows[name] = [{**clock_features(clocks, p, 180.0, 0.0), **eval_features(pawns[p - 1], mates[p - 1])}[name]
                  for p in plies]
model = bundle["with_ratings"]
by_hand = model.predict_proba(ordered_features(rows.astype(float), names, model))
classes = [bundle["meta"]["classes"][str(int(c))] for c in model.classes_]
for i, ply in enumerate(plies):
    for label in ("black", "draw", "white"):
        assert abs(curve.loc[ply, f"p_{label}"] - by_hand[i, classes.index(label)]) < 1e-12, (ply, label)
print("Test 2 passed: predict_curve matches the features built by hand at plies 5, 20, 33 and the last")

# Test 3: the model needs both ratings.
try:
    predict_curve(MOVES_TEXT, None, None, bundle=bundle, clock_info=clock_info, eval_info=eval_info)
    raise AssertionError("predict_curve should refuse a game without ratings")
except ValueError as problem:
    assert "both ratings" in str(problem)
print("Test 3 passed: without ratings, the engine-and-clock model refuses")

# Test 4: the clock matters in a level position. Black down to 3 seconds
# should be better for White than White down to 3 seconds.
level = {"pawns": np.zeros(N), "mates": np.full(N, np.nan)}
black_short = predict_curve(MOVES_TEXT, 1500, 1500, bundle=bundle, eval_info=level,
                            clock_info={**clock_info, "clocks": parse_clocks(movetext(made_up_game(steady, short, LEVEL)))})
white_short = predict_curve(MOVES_TEXT, 1500, 1500, bundle=bundle, eval_info=level,
                            clock_info={**clock_info, "clocks": parse_clocks(movetext(made_up_game(short, steady, LEVEL)))})
gap = black_short["expected_score_white"].iloc[N] - white_short["expected_score_white"].iloc[N]
assert gap > 0.2, gap
print(f"Test 4 passed: with the same level evaluation, whose clock is low moves White's expected score by {gap:.0%}")

# Test 5: the page uses the engine-and-clock model for a game with ratings,
# clocks and evaluations, and explains the estimate with the clock group.
assert game_clocks(TEXT, N)["use"] and game_evals(TEXT, N)["use"]


def paste(text):
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    at.text_area(key=TEXT_KEY).input(text).run()
    assert not at.exception and not at.error, (at.exception, at.error)
    return at


at = paste(TEXT)
infos = " ".join(i.value for i in at.tabs[2].info)
assert "Using the engine-and-clock model" in infos and "time left on each clock" in infos, infos
assert "Lichess engine evaluation" in infos, infos
at.slider[0].set_value(N).run()
assert not at.exception
assert any("Clock (time left)" in m.value for m in at.tabs[2].markdown), "no clock group in the explanation"
print("Test 5 passed: the page uses the engine-and-clock model and its explanation includes the clock")

# Test 6: without ratings the page uses the position-only engine model and
# says the clock times are left out.
at = paste(made_up_game(steady, short, LEVEL, ratings=None))
infos = " ".join(i.value for i in at.tabs[2].info)
assert "Using the position-only engine model" in infos, infos
assert any("clock times are not used" in c.value for c in at.tabs[2].caption)
print("Test 6 passed: without ratings, the position-only engine model is used and the clock is left out")

# Test 7: with the engine switched off, the clock model comes back.
at = paste(TEXT)
box = [c for c in at.checkbox if c.label == "Use the engine evaluation"][0]
box.uncheck().run()
assert not at.exception
assert "Using the clock model" in " ".join(i.value for i in at.tabs[2].info)
print("Test 7 passed: switching the engine off gives the clock model")

print("All engine-and-clock tests passed.")
