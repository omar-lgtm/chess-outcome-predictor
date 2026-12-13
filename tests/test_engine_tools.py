"""
Checks for engine_tools, on made-up move text only (no real games or names).
The Stockfish checks run only if a Stockfish binary is installed.

Run it with:  python -m tests.test_engine_tools
"""

import math
import os
import tempfile
from pathlib import Path

import chess
import chess.engine
import numpy as np

from chess_app.clock_tools import parse_clocks
from chess_app.engine_tools import (
    EVAL_CAP, EVAL_FEATURES, eval_coverage, eval_features, eval_rows, find_stockfish, has_evals,
    parse_evals, score_to_eval, stockfish_evals,
)
from experiments.big_data_tools import count_plies

# A made-up game with Lichess-style comments, annotations and NAGs:
#   ply:   1     2      3      4       5     6
#   eval: 0.2  0.36   #4    -12.5   (none)  #-1
GAME = ("1. e4 { [%eval 0.2] [%clk 0:03:00] } 1... e5?! { [%eval 0.36] [%clk 0:03:00] } "
        "2. Qh5 $2 { [%eval #4] } 2... Nc6 { [%eval -12.5] } 3. Bc4 3... Nf6?? { [%eval #-1] } 1-0")


def same(a, b):
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) < 1e-9


# Test 1: one value per ply, counted exactly like count_plies and parse_clocks.
pawns, mates = parse_evals(GAME)
assert len(pawns) == len(mates) == count_plies(GAME) == len(parse_clocks(GAME)) == 6
for got, want in zip(pawns, [0.2, 0.36, np.nan, -12.5, np.nan, np.nan]):
    assert same(got, want), (got, want)
for got, want in zip(mates, [np.nan, np.nan, 4, np.nan, np.nan, -1]):
    assert same(got, want), (got, want)
assert has_evals(GAME) and not has_evals("1. e4 { [%clk 0:03:00] } e5 *")
assert abs(eval_coverage(GAME) - 5 / 6) < 1e-9
assert eval_coverage("1. e4 e5 *") == 0.0 and eval_coverage("") == 0.0
print("Test 1 passed: [%eval] comments become one value per half-move, mates kept apart")

# Test 2: the features: clipped pawns, mate as the cap with a sign, NaN when unknown.
assert list(eval_features(0.5)) == EVAL_FEATURES
assert eval_features(0.5) == {"engine_eval": 0.5, "engine_mate": 0.0}
assert eval_features(-37.2) == {"engine_eval": -EVAL_CAP, "engine_mate": 0.0}
assert eval_features(None, 3) == {"engine_eval": EVAL_CAP, "engine_mate": 1.0}
assert eval_features(np.nan, -2.0) == {"engine_eval": -EVAL_CAP, "engine_mate": -1.0}
for value in eval_features(None).values():
    assert math.isnan(value)
for value in eval_features(np.nan, np.nan).values():
    assert math.isnan(value)
print("Test 2 passed: features are clipped, mates count as the cap, missing stays NaN")

# Test 3: eval_rows gives the evaluation after each wanted ply, NaN beyond the game.
rows = {r["ply"]: r for r in eval_rows(GAME, [1, 3, 4, 5, 6, 9])}
assert rows[1]["engine_eval"] == 0.2 and rows[1]["engine_mate"] == 0
assert rows[3]["engine_eval"] == EVAL_CAP and rows[3]["engine_mate"] == 1
assert rows[4]["engine_eval"] == -EVAL_CAP and rows[4]["engine_mate"] == 0
assert math.isnan(rows[5]["engine_eval"]) and math.isnan(rows[9]["engine_eval"])
assert rows[6]["engine_mate"] == -1
print("Test 3 passed: eval_rows reads the evaluation of the position after each ply")

# Test 4: python-chess scores become White's point of view, whoever is to move.
assert score_to_eval(chess.engine.PovScore(chess.engine.Cp(-80), chess.BLACK)) == (0.8, None)
assert score_to_eval(chess.engine.PovScore(chess.engine.Cp(150), chess.WHITE)) == (1.5, None)
assert score_to_eval(chess.engine.PovScore(chess.engine.Mate(2), chess.BLACK)) == (None, -2)
print("Test 4 passed: engine scores are turned to White's point of view")

# Test 5: STOCKFISH_PATH is honoured when it names a file.
with tempfile.TemporaryDirectory() as folder:
    fake = Path(folder) / "my-engine"
    fake.write_text("not really an engine", encoding="utf-8")
    old = os.environ.get("STOCKFISH_PATH")
    os.environ["STOCKFISH_PATH"] = str(fake)
    try:
        assert find_stockfish() == str(fake)
        os.environ["STOCKFISH_PATH"] = "none"
        assert find_stockfish() is None
    finally:
        if old is None:
            del os.environ["STOCKFISH_PATH"]
        else:
            os.environ["STOCKFISH_PATH"] = old
print("Test 5 passed: STOCKFISH_PATH is used when it names a file; \"none\" switches it off")

# Test 6 (only with a real Stockfish): a quick evaluation sees a mate and a won queen.
path = find_stockfish()
if path is None:
    print("Test 6 skipped: Stockfish is not installed")
else:
    # Scholar's mate set-up: after 4.Qxf7# the game is over and is not analysed;
    # after 3...Nf6?? White mates in 1.
    board = chess.Board()
    moves = [board.push_san(san) for san in ("e4", "e5", "Qh5", "Nc6", "Bc4", "Nf6")]
    moves.append(chess.Move.from_uci("h5f7"))
    pawns, mates = stockfish_evals(moves, think_time=0.05, path=path)
    assert len(pawns) == len(mates) == 7
    assert mates[5] == 1, mates                       # after 3...Nf6?? White mates in 1
    assert np.isnan(pawns[6]) and np.isnan(mates[6])   # checkmate on the board: not analysed
    assert abs(pawns[0]) < 1.5                         # 1.e4 is about level
    print("Test 6 passed: a quick Stockfish evaluation finds the mate in one")

print("All engine_tools tests passed.")
