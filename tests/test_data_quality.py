"""
Checks for data_quality.quality_checks, on made-up data only (no real
games, invented names).

Run it with:  python -m tests.test_data_quality
"""

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from chess_app.data_quality import quality_checks


def result_of(table, check):
    """(result, status) of one check, found by the start of its name."""
    row = table[table["check"].str.startswith(check)].iloc[0]
    return row["result"], row["status"]


# A small hand-made table with one of each problem: a missing rating, a
# future date, a duplicate row, an impossible rating and a 120-day gap.
games = pd.DataFrame({
    # 2 January to 1 May 2024 is the 120-day gap; 15 June is after "today".
    "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-05-01",
                            "2024-05-02", "2024-06-15"]),
    "colour": ["white", "white", "black", "white", "white", "black"],
    "my_rating": [1500, 1500, 1510, np.nan, 5000, 1520],
    "opp_rating": [1480, 1480, 1500, 1490, 1500, 1510],
    "result": ["win", "win", "loss", "draw", "win", "loss"],
    "time_control": ["180+2"] * 6,
    "base_seconds": [180, 180, 180, 180, 180, np.nan],
})
parse_info = {"games_in_file": 10, "games_used": 6,
              "skipped": {"player_not_in_game": 2, "missing_rating": 1, "bad_time_control": 1},
              "stale_rating_games": 0, "repeat_opponent_games": 3}
clean_info = {"total": 6, "kept": 6, "set_aside": 0}
table = quality_checks(games, parse_info, clean_info, today="2024-06-01")

# Test 1: every check gives the right result on the hand-made table.
assert len(table) == 12 and list(table.columns) == ["check", "result", "status", "explanation"]
assert set(table["status"]) <= {"ok", "note", "warning"}
assert result_of(table, "Games in the file") == ("10 in the file, 6 used", "ok")
assert result_of(table, "Games skipped") == (
    "4 (2 other players' games, 1 missing rating, 1 unreadable time control)", "note")
assert result_of(table, "Games missing a rating") == ("2 (20.0%)", "warning")   # 1 skipped + 1 empty
assert result_of(table, "Ratings outside") == ("1 games", "warning")             # the 5000
assert result_of(table, "Dates in the future") == ("1 in the future, 0 before 2005", "warning")
assert result_of(table, "Possible duplicate games") == ("1", "note")
assert result_of(table, "Games set aside for stale") == ("0", "ok")
assert result_of(table, "Games set aside as repeated") == ("3", "note")
assert result_of(table, "Time controls that could not") == ("2", "note")       # 1 skipped + 1 empty
assert result_of(table, "White and Black games") == ("4 White (67%), 2 Black (33%)", "ok")
assert result_of(table, "Longest gap") == ("120 days", "note")
assert result_of(table, "Enough clean games") == ("6 (at least 200 needed)", "warning")
assert table["explanation"].str.len().min() > 20
print("Test 1 passed: each check gives the right result and status on a hand-made table")

# Test 2: a 120-day gap is noted, and a clean table of 250 games is all ok.
dates = pd.date_range("2024-01-01", periods=250, freq="D")
dates = dates.where(dates < "2024-03-01", dates + pd.Timedelta(days=119))     # one 120-day gap
clean = pd.DataFrame({
    "date": dates,
    "colour": ["white", "black"] * 125,
    "my_rating": 1500 + np.arange(250), "opp_rating": 1490 + np.arange(250),
    "result": ["win", "loss"] * 125, "time_control": "180+2", "base_seconds": 180,
})
clean_table = quality_checks(clean, {"games_in_file": 250, "games_used": 250, "skipped": {},
                                     "stale_rating_games": 0, "repeat_opponent_games": 0},
                             {"kept": 250}, today="2026-01-01")
assert result_of(clean_table, "Longest gap") == ("120 days", "note")
assert set(clean_table["status"]) == {"ok", "note"}
assert (clean_table["status"] == "note").sum() == 1
print("Test 2 passed: a 120-day gap is noted, and a clean table is otherwise all ok")

# Test 3: the table never contains a name column or a name.
for t in (table, clean_table):
    assert not any(word in c.lower() for c in t.columns for word in ("name", "player", "opponent"))
named = games.assign(white="Zebedee Testplayer", black="Quentin Madeupname")
text = quality_checks(named, parse_info | {"player": "Zebedee Testplayer"}, clean_info).to_string()
assert "Zebedee" not in text and "Quentin" not in text
print("Test 3 passed: no name column, and names in the input never reach the table")


# Test 4: uploading a made-up PGN shows the "Data quality" expander.
def made_up_pgn(n=150, seed=1):
    """n made-up games for the invented player Alice, with changing ratings."""
    rng = np.random.default_rng(seed)
    games = []
    for i in range(n):
        white_side = i % 2 == 0
        me, opp = 1400 + i, 1400 + i + int(rng.integers(-100, 101))
        white, black = ("Alice", f"Opp{i % 30}") if white_side else (f"Opp{i % 30}", "Alice")
        result = rng.choice(["1-0", "0-1", "1/2-1/2"], p=[0.48, 0.47, 0.05])
        day = pd.Timestamp("2024-01-01") + pd.Timedelta(days=i)
        games.append(
            f'[Event "Live Chess"]\n[White "{white}"]\n[Black "{black}"]\n[Result "{result}"]\n'
            f'[WhiteElo "{me if white_side else opp}"]\n[BlackElo "{opp if white_side else me}"]\n'
            f'[UTCDate "{day:%Y.%m.%d}"]\n[TimeControl "180+2"]\n[ECO "C00"]\n\n1. e4 e6 {result}\n\n')
    return "".join(games)


at = AppTest.from_file("../app.py", default_timeout=120).run()
at.file_uploader[0].upload("games.pgn", made_up_pgn().encode("utf-8"), "application/x-chess-pgn").run()
assert not at.exception
expanders = [e for e in at.tabs[1].expander if e.label == "Data quality"]
assert len(expanders) == 1
shown = expanders[0].dataframe[0].value
assert list(shown.columns) == ["check", "result", "status", "explanation"]
assert result_of(shown, "Games in the file") == ("150 in the file, 150 used", "ok")
assert "Opp" not in shown.to_string()
print("Test 4 passed: uploading a made-up PGN shows the Data quality expander, no exception")
