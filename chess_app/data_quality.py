"""
Data-quality checks for an uploaded file of games.

quality_checks() takes the games table and the info dicts that
pgn_tools.parse_pgn and report_tools.clean_games already return, and gives
one row per check with a plain explanation. It only counts things: it never
looks at or returns player names.
"""

import pandas as pd

from chess_app.calculator_tools import MIN_GAMES

MIN_RATING, MAX_RATING = 100, 3500
EARLIEST_YEAR = 2005
LONG_GAP_DAYS = 90
# Two games count as possible duplicates when all of these are the same.
DUPLICATE_COLUMNS = ["date", "colour", "my_rating", "opp_rating", "result", "time_control"]

# Plain words for the skip reasons counted by parse_pgn.
SKIP_REASONS = {
    "player_not_in_game": "other players' games",
    "bad_result": "unfinished or unusual result",
    "missing_rating": "missing rating",
    "bad_time_control": "unreadable time control",
    "bad_date": "unreadable date",
}


def _row(check, result, status, explanation):
    return {"check": check, "result": result, "status": status, "explanation": explanation}


def _share(part, whole):
    return part / whole if whole else 0.0


def quality_checks(games_df, parse_info, clean_info, today=None):
    """
    One row per check, with columns check, result, status ("ok", "note" or
    "warning") and explanation. games_df is the games table (cleaned or
    not); parse_info and clean_info are the dicts from parse_pgn and
    clean_games. today is only for tests; it defaults to the current date.
    """
    today = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today)
    games = games_df
    in_file = parse_info.get("games_in_file", len(games))
    used = parse_info.get("games_used", len(games))
    skipped = parse_info.get("skipped", {})
    rows = []

    # 1. Games in the file and games used.
    rows.append(_row(
        "Games in the file and games used", f"{in_file} in the file, {used} used",
        "ok" if used > 0 else "warning",
        "Games are used when they include you, have a normal result, both ratings, "
        "a readable time control and a date."))

    # 2. Games skipped, with reasons.
    n_skipped = sum(skipped.values())
    reasons = ", ".join(f"{count} {SKIP_REASONS.get(reason, reason)}"
                        for reason, count in sorted(skipped.items(), key=lambda kv: -kv[1]))
    rows.append(_row(
        "Games skipped", f"{n_skipped}" + (f" ({reasons})" if reasons else ""),
        "ok" if n_skipped == 0 else "note",
        "Skipped games are left out of every table and number in the report."))

    # 3. Missing ratings: skipped for that reason, plus any empty ones in the table.
    missing = skipped.get("missing_rating", 0) + int(
        (games["my_rating"].isna() | games["opp_rating"].isna()).sum())
    share = _share(missing, max(in_file, len(games)))
    rows.append(_row(
        "Games missing a rating", f"{missing} ({share:.1%})",
        "ok" if missing == 0 else ("note" if share < 0.05 else "warning"),
        "A game needs both ratings to predict its expected score."))

    # 4. Ratings outside 100 to 3500.
    ratings = games[["my_rating", "opp_rating"]]
    odd = int(((ratings < MIN_RATING) | (ratings > MAX_RATING)).any(axis=1).sum())
    rows.append(_row(
        f"Ratings outside {MIN_RATING} to {MAX_RATING}", f"{odd} games",
        "ok" if odd == 0 else "warning",
        "Ratings outside this range are almost certainly errors in the file."))

    # 5. Dates in the future or before 2005.
    dates = pd.to_datetime(games["date"])
    future = int((dates > today).sum())
    early = int((dates.dt.year < EARLIEST_YEAR).sum())
    rows.append(_row(
        f"Dates in the future or before {EARLIEST_YEAR}",
        f"{future} in the future, {early} before {EARLIEST_YEAR}",
        "ok" if future + early == 0 else "warning",
        "Such dates usually mean the date header is wrong, which affects the by-year table."))

    # 6. Possible duplicate games (counts only).
    columns = [c for c in DUPLICATE_COLUMNS if c in games.columns]
    duplicates = int(games.duplicated(subset=columns, keep="first").sum())
    rows.append(_row(
        "Possible duplicate games", f"{duplicates}",
        "ok" if duplicates == 0 else "note",
        "Games with the same date, colour, both ratings, result and time control may "
        "have been exported twice."))

    # 7 and 8. Games set aside by clean_games (counts only, never names).
    stale = parse_info.get("stale_rating_games", 0)
    rows.append(_row(
        "Games set aside for stale ratings", f"{stale}", "ok" if stale == 0 else "note",
        "Runs of 10 or more games with exactly the same two ratings look like placeholder "
        "ratings, so they are left out."))
    repeat = parse_info.get("repeat_opponent_games", 0)
    rows.append(_row(
        "Games set aside as repeated opponents", f"{repeat}", "ok" if repeat == 0 else "note",
        "Games against an opponent met 20 or more times are left out, because they are "
        "often casual or practice games."))

    # 9. Time controls that could not be read.
    unreadable = skipped.get("bad_time_control", 0)
    if "base_seconds" in games.columns:
        unreadable += int(games["base_seconds"].isna().sum())
    rows.append(_row(
        "Time controls that could not be read", f"{unreadable}",
        "ok" if unreadable == 0 else "note",
        "Games without a readable time control cannot be put into a time group."))

    # 10. White and Black games.
    n = len(games)
    white = int((games["colour"] == "white").sum())
    black = int((games["colour"] == "black").sum())
    balanced = n > 0 and min(white, black) >= 0.1 * n
    rows.append(_row(
        "White and Black games", f"{white} White ({_share(white, n):.0%}), "
                                 f"{black} Black ({_share(black, n):.0%})",
        "ok" if balanced else "note",
        "With few games of one colour, the personal curve cannot tell how much the "
        "colour matters."))

    # 11. The longest gap with no games.
    days = dates.dropna().dt.normalize().drop_duplicates().sort_values()
    gap = int(days.diff().dt.days.max()) if len(days) > 1 else 0
    rows.append(_row(
        "Longest gap with no games", f"{gap} days",
        "ok" if gap < LONG_GAP_DAYS else "note",
        "After a long break, your rating and your form may have changed."))

    # 12. Enough clean games for personal odds.
    clean = clean_info.get("kept", n)
    rows.append(_row(
        "Enough clean games for personal odds", f"{clean} (at least {MIN_GAMES} needed)",
        "ok" if clean >= MIN_GAMES else "warning",
        f"The personal curve is only shown with at least {MIN_GAMES} clean games."))

    return pd.DataFrame(rows, columns=["check", "result", "status", "explanation"])
