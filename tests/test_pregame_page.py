"""
Checks for the "Before the game" tab and the retrained pre-game model.

Run it with:  python -m tests.test_pregame_page
"""

import pandas as pd
from streamlit.testing.v1 import AppTest

from chess_app import pregame_page
from chess_app.paths import RESULTS_DIR
from chess_app.pregame_page import ALWAYS_WHITE_ACCURACY, TEST_ACCURACY, load_model, probabilities

model = load_model()

# Test 1: the saved model has the interface the app relies on.
assert list(model.classes_) == ["black", "draw", "white"]
assert list(model.feature_names_in_) == ["rating_diff"]
print("Test 1 passed: the model takes rating_diff and gives black, draw, white")

# Test 2: sensible probabilities. They add up to 1, a higher White rating
# helps White, and equal ratings give White a small edge (the first move).
p_even = probabilities(model, 1500, 1500)
p_white_up = probabilities(model, 1800, 1500)
p_black_up = probabilities(model, 1500, 1800)
for p in (p_even, p_white_up, p_black_up):
    assert abs(sum(p.values()) - 1) < 1e-9
assert p_white_up["white"] > p_even["white"] > p_black_up["white"]
assert p_even["white"] > p_even["black"]
assert p_black_up["black"] > 0.6
print("Test 2 passed: probabilities add up to 1 and move the right way with the rating gap")

# Test 3: the numbers written on the page match the results file.
results = pd.read_csv(RESULTS_DIR / "pregame_results.csv")
october = results[results["dataset"] == "Lichess, October 2021"].set_index("model")["accuracy"]
assert october["2021 model (in the app)"] == TEST_ACCURACY
assert october["Class shares, no ratings"] == ALWAYS_WHITE_ACCURACY
assert pregame_page.CHART_PATH.is_file()
print("Test 3 passed: the accuracy shown in the tab matches docs/results/pregame_results.csv")

# Test 4: the tab in the app shows the three numbers, and they follow the inputs.
at = AppTest.from_file("../app.py", default_timeout=120).run()
assert not at.exception
tab = at.tabs[0]
assert tab.label == "Before the game"
shown = {m.label: m.value for m in tab.metric}
assert set(shown) == {"White wins", "Draw", "Black wins"}
assert shown["White wins"] == f"{p_even['white']:.1%}"
tab.number_input[0].set_value(1800).run()
shown = {m.label: m.value for m in at.tabs[0].metric}
assert shown["White wins"] == f"{p_white_up['white']:.1%}"
assert any("White is more likely to win" in s.value for s in at.tabs[0].success)
print("Test 4 passed: the tab shows the model's numbers and updates when a rating changes")
