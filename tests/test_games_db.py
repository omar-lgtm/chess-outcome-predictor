"""
Checks for games_db, on made-up games only (no real games, no names).

Run it with:  python -m tests.test_games_db
"""

import re
import sqlite3

import numpy as np
import pandas as pd

from experiments.games_db import ALLOWED_GROUP_COLUMNS, create_schema, group_query, load_games, rating_by_month
from chess_app.report_tools import add_expected, add_groupings, group_report
from chess_app.report_tools import rating_by_month as pandas_rating_by_month


def make_games(n=600, seed=3):
    """n made-up games in date order, shaped like clean_games output."""
    rng = np.random.default_rng(seed)
    gap = rng.integers(-250, 251, size=n)
    p = 1 / (1 + np.exp(-gap / 120))
    u = rng.random(n)
    score = np.where(u < p - 0.03, 1.0, np.where(u < p + 0.03, 0.5, 0.0))
    my_rating = 1300 + np.arange(n) // 3 + rng.integers(-15, 16, size=n)
    openings = rng.choice(["Sicilian Defense: Najdorf", "French Defense: Winawer",
                           "Italian-Game-Two-Knights", "Caro-Kann-Defense-Main", "Rare Opening"],
                          p=[0.35, 0.25, 0.2, 0.15, 0.05], size=n).astype(object)
    openings[::97] = None                       # some games with no opening name
    base = rng.choice([60, 120, 180, 300, 600], size=n)
    return pd.DataFrame({
        "date": pd.date_range("2021-11-20", periods=n, freq="1D") + pd.to_timedelta(
            rng.integers(0, 3, size=n), unit="h"),
        "colour": rng.choice(["white", "black"], size=n),
        "my_rating": my_rating,
        "opp_rating": my_rating - gap,
        "rating_diff": gap,
        "result": np.select([score == 1, score == 0.5], ["win", "draw"], "loss"),
        "score": score,
        "time_control": [f"{b}+0" for b in base],
        "base_seconds": base,
        "increment_seconds": 0,
        "eco": "B90",
        "opening": openings,
    })


df, _ = add_expected(make_games())
df = add_groupings(df)
conn = sqlite3.connect(":memory:")
create_schema(conn)
load_games(conn, df)

# Test 1: the SQL tables equal report_tools.group_report for the same data.
for column in ALLOWED_GROUP_COLUMNS:
    for min_games in (40, 100):
        sql = group_query(conn, column, min_games)
        pandas = group_report(df, column, min_games)
        assert list(sql["group"]) == list(pandas["group"]), column
        assert list(sql["games"]) == list(pandas["games"])
        assert list(sql["verdict"]) == list(pandas["verdict"])
        for col in ("score", "expected", "difference", "ci_low", "ci_high"):
            assert np.allclose(sql[col], pandas[col], rtol=0, atol=1e-9), (column, col)
verdicts = set(group_query(conn, "opening_family", 100)["verdict"])
assert "too few games" in verdicts and len(verdicts) >= 2
print("Test 1 passed: SQL group tables equal group_report (games, score, expected, "
      "difference, interval, verdict)")

# Test 2: the whitelist rejects anything that is not an allowed column.
for bad in ("opening_family; DROP TABLE games", "colour", "1=1", ""):
    try:
        group_query(conn, bad)
        raise AssertionError(f"group_query accepted {bad!r}")
    except ValueError:
        pass
assert conn.execute("SELECT COUNT(*) FROM games").fetchone()[0] == len(df)   # table still there
print("Test 2 passed: the whitelist rejects an injection attempt and other columns")

# Test 3: the schema has no column with a name-like title, and no PGN ids.
columns = [row[1] for row in conn.execute("PRAGMA table_info(games)")]
assert columns == ["game_no", "played_on", "colour", "my_rating", "opp_rating", "rating_diff",
                   "result", "score", "expected", "time_control", "time_group",
                   "opening_family", "year"]
for column in columns:
    assert not re.search(r"name|player|white$|black$|opponent$|user|site|link|url|id$", column)
indexes = {row[1] for row in conn.execute("PRAGMA index_list(games)")}
assert {"idx_games_opening_family", "idx_games_time_group", "idx_games_year"} <= indexes
print("Test 3 passed: no name-like columns, and the three indexes exist")

# Test 4: rating_by_month matches pandas.
sql_months = rating_by_month(conn)
pandas_months = pandas_rating_by_month(df)
assert list(sql_months["month"]) == list(pandas_months["month"])
assert list(sql_months["games"]) == list(pandas_months["games"])
assert np.allclose(sql_months["my_rating"], pandas_months["my_rating"], rtol=0, atol=1e-9)
print(f"Test 4 passed: rating_by_month matches pandas over {len(sql_months)} months")

# Test 5: every example query in docs/sql_examples.md runs; the window query
# gives the average score of the last 20 games.
with open("docs/sql_examples.md", encoding="utf-8") as f:
    queries = re.findall(r"```sql\n(.*?)```", f.read(), flags=re.S)
assert len(queries) == 5
results = [conn.execute(q).fetchall() for q in queries]
assert all(results)
window = results[4]
scores = df["score"].to_numpy()
for i in (0, 5, 19, 20, 300, len(df) - 1):
    assert abs(window[i][3] - round(scores[max(0, i - 19):i + 1].mean(), 3)) < 1e-9
print("Test 5 passed: all five example queries run; the last-20-games window is correct")
