"""
Checks for live_explain, on the public-domain Opera Game and made-up input.

Run it with:  python -m tests.test_live_explain
"""

import os

# The engine evaluation is tested in test_live_engine.py; here it is off,
# whatever is installed.
os.environ["STOCKFISH_PATH"] = "none"

import json

import chess
from streamlit.testing.v1 import AppTest

from chess_app.inplay_tools import position_features
from chess_app.live_explain import GROUPS, HIDDEN_GROUPS, explain_ply, feature_groups, load_baselines
from chess_app.live_game_page import OPERA_GAME, TEXT_KEY, parse_game_text
from chess_app.live_model_tools import APP_MODELS, load_bundle
from chess_app.paths import MODELS_DIR

bundle = load_bundle(models=APP_MODELS)      # the models the app uses
meta = bundle["meta"]
moves = parse_game_text(OPERA_GAME)["moves"]


def features_at(ply, white_rating=None, black_rating=None):
    """The feature row after `ply` half-moves of the Opera Game."""
    board = chess.Board()
    for move in moves[:ply]:
        board.push(move)
    return {"ply": ply, **position_features(board, white_rating=white_rating,
                                            black_rating=black_rating)}


# Test 1: every model feature is in exactly one group, and the baselines
# file holds a median for every feature and nothing else.
names = meta["features_with_ratings"]
groups = feature_groups(names)
assert sorted(n for members in groups.values() for n in members) == sorted(names)
assert list(groups) == [label for label, _ in GROUPS]
assert "Ratings" not in feature_groups(meta["features_position_only"])
stored = json.loads((MODELS_DIR / "live_model_baselines.json").read_text(encoding="utf-8"))
assert stored["feature_order"] == names and set(load_baselines()) == set(names)
assert not any(word in key for key in stored for word in ("id", "name", "player"))
print("Test 1 passed: every feature belongs to one group; the baselines cover every feature")

# Test 2: the Opera Game, no ratings: three items at ply 24. At ply 30,
# Material is one of the two largest. (It is second: Mobility is slightly
# larger there, because White's active pieces offset Black's extra material.)
at_24 = explain_ply(bundle, features_at(24), use_ratings=False)
assert len(at_24) == 3
assert all(abs(a[1]) >= abs(b[1]) for a, b in zip(at_24, at_24[1:]))
at_30 = explain_ply(bundle, features_at(30), use_ratings=False, top=None)
assert "Material" in [label for label, _ in at_30[:2]], at_30
print("Test 2 passed: three items at ply 24; Material is in the top two at ply 30")

# Test 3: no explanation before the model's range, after it, or at checkmate.
assert explain_ply(bundle, features_at(3), use_ratings=False) == []
assert explain_ply(bundle, features_at(33), use_ratings=False, terminal=True) == []
assert explain_ply(bundle, {**features_at(30), "ply": 121}, use_ratings=False) == []
print("Test 3 passed: no explanation at ply 3, after ply 120 or for the checkmate")

# Test 4: the Ratings group appears only with the ratings model.
with_ratings = explain_ply(bundle, features_at(10, 1200, 1800), use_ratings=True, top=None)
without = explain_ply(bundle, features_at(10), use_ratings=False, top=None)
assert "Ratings" in [label for label, _ in with_ratings]
assert "Ratings" not in [label for label, _ in without]
print("Test 4 passed: the Ratings group appears only with the ratings model")

# Test 5: the page shows the lines without an exception.
at = AppTest.from_file("../app.py", default_timeout=120).run()
at.text_area(key=TEXT_KEY).input(OPERA_GAME).run()
[s for s in at.tabs[2].slider if s.label.startswith("Ply")][0].set_value(24).run()
assert not at.exception
texts = [m.value for m in at.tabs[2].markdown]
assert "**What the model is leaning on**" in texts
lines = [t for t in texts if " points for " in t][0].split("\n")
assert len(lines) == 3 and all(line.startswith("- ") for line in lines)
assert any("It is not an engine evaluation" in c.value for c in at.tabs[2].caption)
[s for s in at.tabs[2].slider if s.label.startswith("Ply")][0].set_value(33).run()   # checkmate
assert not at.exception and "**What the model is leaning on**" not in [m.value for m in at.tabs[2].markdown]
print("Test 5 passed: the page shows three lines and the note, and none at the checkmate")

# Test 6: the "Move number and side to move" group is never reported, at any
# ply of the Opera Game, with or without ratings, nor on the page.
hidden = HIDDEN_GROUPS[0]
assert hidden == "Move number and side to move"
for ply in range(5, 33):
    for ratings in ((None, None), (1500, 1700)):
        labels = [label for label, _ in explain_ply(bundle, features_at(ply, *ratings),
                                                    use_ratings=ratings[0] is not None, top=None)]
        assert hidden not in labels and len(labels) == (8 if ratings[0] else 7), (ply, labels)
for ply in (10, 20, 30):
    [s for s in at.tabs[2].slider if s.label.startswith("Ply")][0].set_value(ply).run()
    assert not at.exception
    page_lines = " ".join(m.value for m in at.tabs[2].markdown if " points for " in m.value
                          or " point for " in m.value)
    assert page_lines and hidden not in page_lines
print("Test 6 passed: the move-number group never appears, in any explanation or on the page")
