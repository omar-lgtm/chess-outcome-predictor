"""
Checks for the clock models in the "Move by move" tab, on made-up games and
made-up clock times only (no real games, no real names).

Run it with:  python -m tests.test_live_clock
"""

import os

# The engine evaluation is tested in test_live_engine.py; here it is off,
# whatever is installed.
os.environ["STOCKFISH_PATH"] = "none"

from streamlit.testing.v1 import AppTest

from chess_app.clock_tools import parse_clocks
from chess_app.live_game_page import (
    CLOCK_EXAMPLE, CLOCK_EXAMPLE_MOVES, OPERA_GAME, TEXT_KEY, clock_text,
)
from chess_app.live_model_tools import load_bundle, predict_curve

CLOCK_SENTENCE = "Using the clock model: the position, the two ratings"
NO_CLOCKS = "No clock times in this game, so the clock-free model is used."
PART_CLOCKS = "Some half-moves have no clock time, so the clock-free model is used."
NO_TIME_CONTROL = "no readable TimeControl header, so the clock-free model is used."


def made_up_game(white_left, black_left, time_control='180', ratings=("1500", "1500"),
                 skip_clock_at=None):
    """
    The example moves with made-up headers and clocks. white_left and
    black_left give the seconds left after each side's k-th move.
    """
    parts = []
    for ply, san in enumerate(CLOCK_EXAMPLE_MOVES, start=1):
        k = (ply + 1) // 2
        left = white_left(k) if ply % 2 == 1 else black_left(k)
        number = f"{k}. " if ply % 2 == 1 else f"{k}... "
        clock = "" if ply == skip_clock_at else f" {{ [%clk {clock_text(left)}] }}"
        parts.append(f"{number}{san}{clock}")
    headers = f'[Event "Made-up game"]\n[White "Zebedee Testplayer"]\n[Black "Quentin Madeupname"]\n'
    headers += f'[WhiteElo "{ratings[0]}"]\n[BlackElo "{ratings[1]}"]\n'
    if time_control is not None:
        headers += f'[TimeControl "{time_control}"]\n'
    return headers + "\n" + " ".join(parts) + " *"


def steady(k):
    return 180 - 2 * (k - 1)


def short(k):
    """Black spends about 9 seconds a move and is down to 3 seconds by move 20."""
    return max(3, 180 - 9 * k)


def paste(text):
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    at.text_area(key=TEXT_KEY).input(text).run()
    assert not at.exception and not at.error
    return at


def shown_text(at):
    kinds = ("info", "warning", "error", "caption", "subheader", "header", "markdown")
    return " ".join(str(el.value) for kind in kinds for el in getattr(at, kind))


def explanation(at):
    """The "What the model is leaning on" lines of the Move by move tab."""
    blocks = [str(m.value) for m in at.tabs[2].markdown]
    return "\n".join(b for b in blocks if " point for " in b or " points for " in b)


# Test 1: clocks on every move and TimeControl 180 use the clock model.
at = paste(made_up_game(steady, short))
text = shown_text(at)
assert CLOCK_SENTENCE in text and "and the time left on each clock" in text, text
assert "Zebedee" not in text and "Quentin" not in text and '[TimeControl "180"]' not in text
assert "Clock (time left)" in explanation(at)
print("Test 1 passed: clocks and TimeControl 180 show the clock-model sentence and a clock line")

# Test 2: no clocks falls back, with the reason; no clock line in the explanation.
plain = made_up_game(steady, steady).split("\n\n")[0] + "\n\n" + " ".join(
    f"{(i + 2) // 2}. {m}" if i % 2 == 0 else m for i, m in enumerate(CLOCK_EXAMPLE_MOVES)) + " *"
at = paste(plain)
assert NO_CLOCKS in shown_text(at) and "Using the ratings model" in shown_text(at)
assert "Clock (time left)" not in explanation(at) and explanation(at)
print("Test 2 passed: no clocks fall back to the clock-free model and say why")

# Test 3: clocks without a TimeControl header fall back.
at = paste(made_up_game(steady, steady, time_control=None))
assert NO_TIME_CONTROL in shown_text(at) and "Using the ratings model" in shown_text(at)
at = paste(made_up_game(steady, steady, time_control="-"))
assert NO_TIME_CONTROL in shown_text(at)
print("Test 3 passed: clocks without a readable TimeControl fall back")

# Test 4: clocks on only part of the game fall back.
at = paste(made_up_game(steady, steady, skip_clock_at=23))
assert PART_CLOCKS in shown_text(at) and "Using the ratings model" in shown_text(at)
print("Test 4 passed: clocks on only part of the game fall back")

# Test 5: ratings off uses the position-only clock model.
at = paste(made_up_game(steady, short))
[c for c in at.checkbox if c.label == "Use ratings"][0].uncheck().run()
text = shown_text(at)
assert "Using the position-only clock model, because ratings are switched off" in text
assert "Clock (time left)" in explanation(at) and "Ratings" not in explanation(at)
print("Test 5 passed: ratings off uses the position-only clock model")

# Test 6: the Opera Game (no clocks) is unchanged: clock-free model, same numbers.
at = AppTest.from_file("../app.py", default_timeout=120).run()
at.button(key="live_load_example").click().run()
assert not at.exception and NO_CLOCKS in shown_text(at)
slider = [s for s in at.slider if s.label.startswith("Ply")][0]
slider.set_value(20).run()
large = load_bundle(models="large")
expected = predict_curve(OPERA_GAME, bundle=large).iloc[20]
shown = [m.value for m in at.tabs[2].metric]
assert shown == [f"{expected['p_white']:.0%}", f"{expected['p_draw']:.0%}", f"{expected['p_black']:.0%}"]
assert "Clock (time left)" not in explanation(at)
print("Test 6 passed: the Opera Game uses the clock-free model with unchanged numbers")

# Test 7: sanity. White at 3 seconds and Black at 90 near ply 40 gives White a
# lower chance than the same position with the clocks swapped.
clock_bundle = load_bundle(models="clock")
moves = " ".join(CLOCK_EXAMPLE_MOVES)


def low(k):
    return 3 if k >= 18 else 180 - 9 * k


def high(k):
    return 90 if k >= 18 else 180 - 4 * k


p_white = {}
for label, white_left, black_left in (("White 3 s, Black 90 s", low, high),
                                      ("White 90 s, Black 3 s", high, low)):
    clocks = parse_clocks(made_up_game(white_left, black_left).split("\n\n", 1)[1])
    curve = predict_curve(moves, 1500, 1500, bundle=clock_bundle,
                          clock_info={"clocks": list(clocks), "base_seconds": 180,
                                      "increment_seconds": 0})
    p_white[label] = float(curve.loc[40, "p_white"])
    print(f"  ply 40, {label}: P(White wins) {p_white[label]:.1%}")
assert p_white["White 3 s, Black 90 s"] < p_white["White 90 s, Black 3 s"]
print("Test 7 passed: the side short of time gets the lower chance")

# Test 8: the made-up clock example button uses the clock model.
at = AppTest.from_file("../app.py", default_timeout=120).run()
at.button(key="live_load_clock_example").click().run()
assert not at.exception and at.text_area(key=TEXT_KEY).value == CLOCK_EXAMPLE
assert "Using the position-only clock model" in shown_text(at)
print("Test 8 passed: the made-up clock example uses the clock model")
