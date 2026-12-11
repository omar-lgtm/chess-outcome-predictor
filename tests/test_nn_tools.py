"""
Checks for nn_tools on made-up positions only (no data files needed).

Run it with:  python -m tests.test_nn_tools
"""

import numpy as np
import pandas as pd

from experiments.nn_tools import (
    N_PLANES, PLANE, encode_fen, encode_many, fit_standardiser, hand_features, labels, scalars,
)

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
NO_CASTLING = "4k3/8/8/3q4/8/2N5/8/4K2R w - - 0 1"
E2, E4 = (1, 4), (3, 4)                       # [rank - 1, file]

# Test 1: the start position.
start = encode_fen(START)
assert start.shape == (N_PLANES, 8, 8) and start.dtype == np.uint8
assert start[PLANE["P"]].sum() == 8 and start[PLANE["p"]].sum() == 8
assert start[PLANE["N"]].sum() == 2 and start[PLANE["n"]].sum() == 2
assert start[PLANE["K"]].sum() == 1 and start[PLANE["k"]].sum() == 1
assert start[PLANE["K"], 0, 4] == 1 and start[PLANE["k"], 7, 4] == 1    # e1 and e8, White's view
assert all(start[12 + i].sum() == 64 for i in range(4))                   # K, Q, k, q all available
assert start[16].sum() == 64                                               # White to move
print("Test 1 passed: the start position has the right pieces, castling planes and side to move")

# Test 2: after 1.e4 (also from the 3-field form stored in the big Lichess parts).
for fen in (AFTER_E4, " ".join(AFTER_E4.split()[:3])):
    planes = encode_fen(fen)
    assert planes[PLANE["P"]][E4] == 1 and planes[PLANE["P"]][E2] == 0
    assert planes[PLANE["P"]].sum() == 8
    assert planes[16].sum() == 0                                           # Black to move
print("Test 2 passed: after 1.e4 the pawn is on e4, e2 is empty and Black is to move")

# Test 3: no castling rights gives empty castling planes; the piece count matches the FEN.
no_castling = encode_fen(NO_CASTLING)
assert no_castling[12:16].sum() == 0
for fen in (START, AFTER_E4, NO_CASTLING, "8/8/8/8/8/8/8/K6k w - - 0 1"):
    pieces = sum(ch.isalpha() for ch in fen.split()[0])
    assert encode_fen(fen)[:12].sum() == pieces, fen
    assert encode_fen(fen)[:12].sum(axis=0).max() <= 1                     # one piece per square
for bad in ("8/8/8 w - -", "rnbqkbnr/ppppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -", "x7/8/8/8/8/8/8/8 w - -"):
    try:
        encode_fen(bad)
        raise AssertionError(f"encode_fen accepted {bad!r}")
    except ValueError:
        pass
print("Test 3 passed: no castling rights gives empty planes; set squares equal the pieces in the FEN")

# Test 4: shapes and dtypes of encode_many, scalars and labels.
fens = pd.Series([START, AFTER_E4, NO_CASTLING, START])
many = encode_many(fens)
assert many.shape == (4, 17, 8, 8) and many.dtype == np.uint8
assert np.array_equal(many[0], start) and np.array_equal(many[3], start)
names = hand_features()
assert len(names) == 47
rng = np.random.default_rng(0)
df = pd.DataFrame(rng.integers(0, 10, size=(6, len(names))), columns=names)
df["ply"] = [5, 10, 60, 120, 30, 45]
df["rating_diff"] = [0, 400, -200, 100, 0, 50]
df["white_rating"] = [1500, 1900, 1300, 2000, 1500, 1550]
df["black_rating"] = [1500, 1500, 1500, 1900, 1500, 1500]
df["winner"] = ["white", "draw", "black", "white", "black", "draw"]
stats = fit_standardiser(df, path=None)
board, rated, hybrid = (scalars(df, v, stats) for v in ("board", "ratings", "hybrid"))
assert board.shape == (6, 1) and rated.shape == (6, 4) and hybrid.shape == (6, 51)
assert board.dtype == rated.dtype == hybrid.dtype == np.float32
assert np.allclose(board[:, 0], df["ply"] / 120) and np.allclose(rated[1], [10 / 120, 1.0, 0.95, 0.75])
assert np.allclose(hybrid[:, :4], rated)
assert np.allclose(hybrid[:, 4:].mean(axis=0), 0, atol=1e-5)               # standardised on these rows
assert list(labels(df)) == [2, 1, 0, 2, 0, 1] and labels(df).dtype == np.int64
print("Test 4 passed: encode_many, the three scalar blocks and the labels have the right shapes and types")
