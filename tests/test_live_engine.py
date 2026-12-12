"""
Checks for the engine models in the "Move by move" tab, on the public-domain
Opera Game and made-up evaluations only (no real games, no real names).
The Stockfish part runs only if a Stockfish binary is installed.

Run it with:  python -m tests.test_live_engine
"""

import os

import numpy as np
from streamlit.testing.v1 import AppTest

from chess_app.engine_tools import EVAL_FEATURES, eval_features, find_stockfish
from chess_app.live_game_page import OPERA_GAME, TEXT_KEY, game_evals, parse_game_text
from chess_app.live_model_tools import load_bundle, predict_curve

STOCKFISH = find_stockfish()            # looked up before any test switches it off
OPERA_MOVES = parse_game_text(OPERA_GAME)["san"]
N = len(OPERA_MOVES)


def with_evals(values, moves=OPERA_MOVES):
    """The moves as Lichess-style text with an [%eval] comment after each one (None: no comment)."""
    out = []
    for ply, (san, value) in enumerate(zip(moves, values), start=1):
        prefix = f"{(ply + 1) // 2}. " if ply % 2 else ""
        comment = "" if value is None else f" {{ [%eval {value}] }}"
        out.append(f"{prefix}{san}{comment}")
    return " ".join(out) + " 1-0"


# Made-up evaluations: White slowly better, mate in 2 before the end, nothing on the mating move.
EVALS = [f"{0.1 * i:.2f}" for i in range(1, N - 2)] + ["#2", "#1", None]
TEXT = with_evals(EVALS)

# Test 1: the game's own evaluations are used only when (almost) every move has one.
own = game_evals(TEXT, N)
assert own["use"] and len(own["pawns"]) == N
assert own["pawns"][0] == 0.1 and own["mates"][N - 3] == 2 and np.isnan(own["pawns"][N - 1])
assert not game_evals(OPERA_GAME, N)["use"]                            # no comments
sparse = with_evals([EVALS[i] if i % 2 else None for i in range(N)])
assert not game_evals(sparse, N)["use"]                                 # half the moves only
assert not game_evals(TEXT, N + 1)["use"]                               # count does not match
print("Test 1 passed: a game's own [%eval] comments are used only when nearly every move has one")

# Test 2: predict_curve puts the evaluation after each move into that ply's row,
# and the engine model follows the evaluation, whatever the material says.
bundle = load_bundle(models="engine")
assert bundle["meta"]["features_with_ratings"][-len(EVAL_FEATURES):] == EVAL_FEATURES
moves_text = " ".join(OPERA_MOVES)
curve = predict_curve(moves_text, 1500, 1500, bundle=bundle,
                      eval_info={"pawns": own["pawns"], "mates": own["mates"]})
assert len(curve) == N + 1 and curve["terminal_result"].iloc[-1] == "white"
ply = 20
for value, sign in ((8.0, 1), (-8.0, -1)):
    pawns = np.zeros(N)
    pawns[ply - 1] = value
    flipped = predict_curve(moves_text, 1500, 1500, bundle=bundle,
                            eval_info={"pawns": pawns, "mates": np.full(N, np.nan)})
    score = flipped["expected_score_white"].iloc[ply]
    assert (score > 0.75) if sign > 0 else (score < 0.25), (value, score)
none = predict_curve(moves_text, None, None, bundle=bundle,
                     eval_info={"pawns": np.full(N, np.nan), "mates": np.full(N, np.nan)})
assert np.allclose(none[["p_black", "p_draw", "p_white"]].sum(axis=1), 1)
assert eval_features(np.nan)["engine_eval"] != eval_features(np.nan)["engine_eval"]   # NaN stays NaN
print("Test 2 passed: the engine model follows the evaluation (+8 -> White, -8 -> Black)")

# Test 3: the page uses the game's own evaluations, with Stockfish switched off.
os.environ["STOCKFISH_PATH"] = "none"
pgn = '[WhiteElo "1600"]\n[BlackElo "1500"]\n\n' + TEXT
at = AppTest.from_file("../app.py", default_timeout=60)
at.session_state[TEXT_KEY] = pgn
at.run()
assert not at.exception, at.exception
infos = " ".join(i.value for i in at.info)
assert "Using the engine model" in infos and "Lichess engine evaluation" in infos, infos
at.slider[0].set_value(N - 2).run()                # mate in 2 on the board
assert not at.exception, at.exception
assert any("White mates in 2" in c.value for c in at.caption)
print("Test 3 passed: a game with [%eval] comments uses the engine model on the page")

# Test 4: no comments and no Stockfish: the page says so and uses the model without an engine.
at = AppTest.from_file("../app.py", default_timeout=60)
at.session_state[TEXT_KEY] = OPERA_GAME
at.run()
assert not at.exception, at.exception
assert "Using the position-only model" in " ".join(i.value for i in at.info)
assert any("No engine evaluation" in c.value for c in at.caption)
print("Test 4 passed: without an evaluation the page falls back to the model without an engine")

# Test 5: switching the engine off with the checkbox gives the old models back.
at = AppTest.from_file("../app.py", default_timeout=60)
at.session_state[TEXT_KEY] = pgn
at.run()
box = [c for c in at.checkbox if c.label == "Use the engine evaluation"][0]
box.uncheck().run()
assert not at.exception, at.exception
assert "Using the ratings model" in " ".join(i.value for i in at.info)
print("Test 5 passed: the checkbox switches the engine evaluation off")

# Test 6 (only with a real Stockfish): a pasted game without comments is analysed.
if STOCKFISH is None:
    print("Test 6 skipped: Stockfish is not installed")
else:
    os.environ["STOCKFISH_PATH"] = STOCKFISH
    at = AppTest.from_file("../app.py", default_timeout=120)
    at.session_state[TEXT_KEY] = OPERA_GAME
    at.run()
    assert not at.exception, at.exception
    infos = " ".join(i.value for i in at.info)
    assert "engine model" in infos and "quick" in infos, infos
    print("Test 6 passed: Stockfish evaluates a game without comments and the engine model is used")

print("All live engine tests passed.")
