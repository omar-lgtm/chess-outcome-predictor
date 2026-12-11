"""
Print the game report (by opening family, time group and year) from SQL.

Usage:  python -m experiments.sql_report path/to/games.pgn [username]

The games are read with pgn_tools, cleaned and grouped with report_tools,
loaded into an in-memory SQLite database with games_db, and every table is
made with SQL. No names are printed.
"""

import sqlite3
import sys

import pandas as pd

from experiments.games_db import create_schema, group_query, load_games, rating_by_month
from chess_app.pgn_tools import parse_pgn
from chess_app.report_tools import add_expected, add_groupings, clean_games


def build_database(text, player=None):
    """An in-memory database holding the cleaned games from PGN text."""
    df, _ = parse_pgn(text, player)   # the info dict holds the username, so it is not used
    df, _ = clean_games(df)
    df, _ = add_expected(df)
    df = add_groupings(df)
    conn = sqlite3.connect(":memory:")
    create_schema(conn)
    load_games(conn, df)
    return conn


def main():
    if len(sys.argv) not in (2, 3):
        print("Usage: python -m experiments.sql_report path/to/games.pgn [username]")
        sys.exit(1)
    with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
        conn = build_database(f.read(), sys.argv[2] if len(sys.argv) == 3 else None)

    pd.set_option("display.width", 200)
    pd.set_option("display.precision", 3)
    games = conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
    print(f"Clean games in the database: {games}\n")
    print("By opening family (top 12 by games):")
    print(group_query(conn, "opening_family").head(12).to_string(index=False))
    print("\nBy time group:")
    print(group_query(conn, "time_group").to_string(index=False))
    print("\nBy year:")
    print(group_query(conn, "year").sort_values("group").to_string(index=False))
    monthly = rating_by_month(conn)
    print("\nRating by month (first 3 and last 3):")
    print(pd.concat([monthly.head(3), monthly.tail(3)]).to_string(index=False))


if __name__ == "__main__":
    main()
