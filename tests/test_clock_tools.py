"""
Checks for clock_tools, on made-up move text only (no real games or names).

Run it with:  python -m tests.test_clock_tools
"""

import math

import numpy as np

from experiments.big_data_tools import count_plies
from chess_app.clock_tools import CLOCK_FEATURES, clock_features, clock_rows, has_clocks, parse_clocks

# A made-up 3+2 game: 180 seconds base, 2 seconds increment. Clocks after
# each half-move (White on odd plies, Black on even plies):
#   ply:    1    2    3    4    5    6      7
#   clock: 180  180  175  170  160  165.5  150
GAME = ("1. e4 { [%clk 0:03:00] } 1... e5 { [%eval 0.2] [%clk 0:03:00] } "
        "2. Nf3?! { [%clk 0:02:55] } 2... Nc6 { [%clk 0:02:50] } "
        "3. Bb5 $1 { [%eval 0.3] [%clk 0:02:40] } 3... a6 { [%clk 0:02:45.5] } "
        "4. Ba4 { [%clk 0:02:30] } 1-0")
CLOCKS = [180, 180, 175, 170, 160, 165.5, 150]


def same(a, b):
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) < 1e-9


# Test 1: the clocks are read in seconds, one per ply, as count_plies counts them.
clocks = parse_clocks(GAME)
assert len(clocks) == count_plies(GAME) == 7
assert np.allclose(clocks, CLOCKS)
assert has_clocks(GAME)
print("Test 1 passed: clock comments become seconds, one per half-move")

# Test 2: known clocks give the exact expected features.
got = clock_features(clocks, 6, 180, 2)
expected = {
    "white_clock": 160, "black_clock": 165.5,
    "clock_log_ratio": math.log(161 / 166.5), "clock_sum": 325.5,
    "white_clock_frac": 160 / 180, "black_clock_frac": 165.5 / 180,
    # White's clocks 180, 175, 160: spent 175 -> 160 is 15 + 2 = 17, 180 -> 175 is 5 + 2 = 7.
    "white_spent_last": 17, "white_spent_before_last": 7,
    # Black's clocks 180, 170, 165.5: spent 170 -> 165.5 is 4.5 + 2 = 6.5, 180 -> 170 is 12.
    "black_spent_last": 6.5, "black_spent_before_last": 12,
}
assert list(got) == CLOCK_FEATURES
for name, value in expected.items():
    assert same(got[name], value), (name, got[name], value)
# The first move of each side is measured against the base time.
first = clock_features(clocks, 2, 180, 2)
assert first["white_spent_last"] == 2 and first["black_spent_last"] == 2
assert math.isnan(first["white_spent_before_last"])
print("Test 2 passed: clocks, ratio, sum, fractions and time spent match a hand calculation")

# Test 3: a game without clocks gives NaN for every feature; so does an unknown base time.
plain = "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 *"
assert not has_clocks(plain) and np.isnan(parse_clocks(plain)).all()
for name, value in clock_features(parse_clocks(plain), 6, 180, 2).items():
    assert math.isnan(value), name
no_base = clock_features(clocks, 6, float("nan"), float("nan"))
assert math.isnan(no_base["white_clock_frac"]) and math.isnan(no_base["black_spent_last"])
assert no_base["white_clock"] == 160 and no_base["black_clock"] == 165.5
# A single missing clock only affects the features that use it.
gap = GAME.replace("{ [%clk 0:02:45.5] }", "{ [%eval 0.1] }")
gap_features = clock_features(parse_clocks(gap), 6, 180, 2)
assert gap_features["black_clock"] != gap_features["black_clock"]          # NaN
assert gap_features["white_clock"] == 160
print("Test 3 passed: a game without clocks gives NaN, and missing values stay NaN")

# Test 4: no feature at ply p uses anything after ply p.
for p in range(1, 8):
    cut = clocks.copy()
    cut[p:] = [1.0, 7.0, 3.0][: len(cut) - p] + [9.0] * max(0, len(cut) - p - 3)
    a, b = clock_features(clocks, p, 180, 2), clock_features(cut, p, 180, 2)
    assert all(same(a[k], b[k]) for k in CLOCK_FEATURES), p
# The same holds through the move text: changing the later moves' clocks or
# cutting the game after ply p gives the same rows.
later = GAME.replace("[%clk 0:02:30]", "[%clk 0:00:01]").replace("[%clk 0:02:45.5]", "[%clk 0:00:02]")
truncated = "1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 { [%clk 0:02:55] } 2... Nc6 { [%clk 0:02:50] } 3. Bb5 { [%clk 0:02:40] }"
for text in (later, truncated):
    for row_a, row_b in zip(clock_rows(GAME, [5], 180, 2), clock_rows(text, [5], 180, 2)):
        assert all(same(row_a[k], row_b[k]) for k in CLOCK_FEATURES)
print("Test 4 passed: features at ply p never use clocks after ply p")
