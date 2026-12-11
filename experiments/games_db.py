"""
A SQLite version of the game report in report_tools.py.

The cleaned games (after clean_games, add_expected and add_groupings) go
into one table, games, and the report tables are made with SQL GROUP BY
queries. Only sqlite3 from the standard library is used.

The table holds no names and no ids from the PGN: game_no is just the
row number in date order.

A typical run:

    conn = sqlite3.connect(":memory:")
    create_schema(conn)
    load_games(conn, df)
    openings = group_query(conn, "opening_family")
"""

import pandas as pd

from chess_app.report_tools import wilson_interval

SCHEMA = """
CREATE TABLE games (
    game_no        INTEGER PRIMARY KEY,
    played_on      TEXT,     -- date as YYYY-MM-DD
    colour         TEXT,     -- "white" or "black"
    my_rating      INTEGER,
    opp_rating     INTEGER,
    rating_diff    INTEGER,  -- my rating minus the opponent's
    result         TEXT,     -- "win", "draw" or "loss"
    score          REAL,     -- 1, 0.5 or 0
    expected       REAL,     -- expected score from the rating-gap curve
    time_control   TEXT,
    time_group     TEXT,
    opening_family TEXT,
    year           INTEGER
);
CREATE INDEX idx_games_opening_family ON games (opening_family);
CREATE INDEX idx_games_time_group ON games (time_group);
CREATE INDEX idx_games_year ON games (year);
"""

# The only columns group_query may group by. A column name cannot be passed
# as a SQL parameter, so it is checked against this list instead.
ALLOWED_GROUP_COLUMNS = ("opening_family", "time_group", "year")

INSERT = """
INSERT INTO games (game_no, played_on, colour, my_rating, opp_rating, rating_diff,
                   result, score, expected, time_control, time_group, opening_family, year)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def create_schema(conn):
    """Create the games table and its three indexes."""
    conn.executescript(SCHEMA)


def _plain(value):
    """A pandas or numpy value as a plain Python value (NaN becomes None)."""
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    return value.item() if hasattr(value, "item") else value


def load_games(conn, df):
    """
    Insert the cleaned, grouped games table into games, in one transaction.
    df needs the columns made by clean_games, add_expected and add_groupings.
    """
    rows = [
        (
            number,
            row.date.strftime("%Y-%m-%d"),
            row.colour,
            _plain(row.my_rating),
            _plain(row.opp_rating),
            _plain(row.rating_diff),
            row.result,
            _plain(row.score),
            _plain(row.expected),
            _plain(row.time_control),
            _plain(row.time_group),
            _plain(row.opening_family),
            _plain(row.year),
        )
        for number, row in enumerate(df.itertuples(index=False), start=1)
    ]
    with conn:   # one transaction: all rows are added, or none
        conn.executemany(INSERT, rows)


def group_query(conn, column, min_games=40):
    """
    The same table as report_tools.group_report, made with SQL.

    Returns a DataFrame with group, games, score, expected, difference,
    ci_low, ci_high and verdict, sorted by games (most first). Rows where
    the column is empty are left out, as pandas groupby does.
    """
    if column not in ALLOWED_GROUP_COLUMNS:
        raise ValueError(f"Not an allowed column for grouping: {column!r}")
    # The column name has been checked against the fixed list above, so it
    # is safe to place in the query. No user text goes into the SQL: the
    # query has no values at all (min_games is applied in Python below,
    # because groups under it are still listed, as "too few games").
    query = f"""
        SELECT {column} AS grp,
               COUNT(*)      AS games,
               SUM(score)    AS points,
               AVG(expected) AS expected
        FROM games
        WHERE {column} IS NOT NULL
        GROUP BY {column}
        ORDER BY games DESC, grp ASC
    """
    rows = []
    for group, n, points, expected in conn.execute(query):
        score = points / n
        ci_low, ci_high = wilson_interval(points, n)
        if n < min_games:
            verdict = "too few games"
        elif expected < ci_low:
            verdict = "above expectation"
        elif expected > ci_high:
            verdict = "below expectation"
        else:
            verdict = "in line"
        rows.append({"group": group, "games": n, "score": score, "expected": expected,
                     "difference": score - expected, "ci_low": ci_low, "ci_high": ci_high,
                     "verdict": verdict})
    return pd.DataFrame(rows, columns=["group", "games", "score", "expected", "difference",
                                       "ci_low", "ci_high", "verdict"])


def rating_by_month(conn):
    """Number of games and average rating for each calendar month."""
    query = """
        SELECT strftime('%Y-%m-01', played_on) AS month,
               COUNT(*)                        AS games,
               AVG(my_rating)                  AS my_rating
        FROM games
        GROUP BY month
        ORDER BY month
    """
    result = pd.DataFrame(conn.execute(query).fetchall(), columns=["month", "games", "my_rating"])
    result["month"] = pd.to_datetime(result["month"])
    return result
