"""
Checks for big_data_tools, with no network: made-up games and a tiny
parquet file written to a temporary folder. Invented names only.

Run it with:  python -m tests.test_big_data_tools
"""

import re
import sys
import tempfile
from pathlib import Path

try:
    import fsspec  # noqa: F401  (not in requirements.txt; CI installs it for this test)
except ImportError:
    print("Skipped: fsspec is not installed (pip install fsspec to run test_big_data_tools.py)")
    sys.exit(0)

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from fsspec.implementations.local import LocalFileSystem

from experiments.big_data_tools import (
    COLUMNS, EXTRA_COLUMNS, LIVE_COLUMNS, build_rows, count_plies, sample_games,
    strip_comments, time_group,
)
from chess_app.live_model_tools import rows_at_plies

OPERA = ("1. e4 e5 2. Nf3 d6 3. d4 Bg4 4. dxe5 Bxf3 5. Qxf3 dxe5 6. Bc4 Nf6 7. Qb3 Qe7 "
         "8. Nc3 c6 9. Bg5 b5 10. Nxb5 cxb5 11. Bxb5+ Nbd7 12. O-O-O Rd8 13. Rxd7 Rxd7 "
         "14. Rd1 Qe6 15. Bxd7+ Nxd7 16. Qb8+ Nxb8 17. Rd8# 1-0")


def with_comments(moves):
    """The same moves with Lichess-style clock, eval comments and annotations."""
    out = []
    for i, token in enumerate(moves.split()):
        if re.fullmatch(r"\d+\.", token) or token in ("1-0", "0-1", "1/2-1/2"):
            out.append(token)
            continue
        annotation = "?!" if i % 7 == 1 else ""
        out.append(f"{token}{annotation} {{ [%eval 0.{i % 9}] [%clk 0:02:{i % 60:02d}] }}")
    return " ".join(out)


# Test 1: comments, clocks and annotations do not change the features.
commented = with_comments(OPERA)
assert "%clk" in commented and "?!" in commented
assert count_plies(commented) == count_plies(OPERA) == 33
game = pd.DataFrame([{"game_idx": 7, "month": "2021-05", "white_rating": 1600, "black_rating": 1550,
                      "result": "1-0", "time_group": "blitz", "ends_on_time": False,
                      "base_minutes": 3.0, "increment_seconds": 2, "movetext": commented}])
rows = build_rows(game)
assert list(rows["ply"]) == [5, 10, 15, 20, 25, 30]           # 33 plies: no row at the final position
plain = pd.DataFrame(rows_at_plies(7, " ".join(strip_comments(OPERA).split()[:-1]),
                                   {"white_rating": 1600, "black_rating": 1550, "base_minutes": 3.0,
                                    "increment_seconds": 2, "rated": 1}, [5, 10, 15, 20, 25, 30]))
features = [c for c in LIVE_COLUMNS if c not in ("winner",)]
assert rows[features].reset_index(drop=True).equals(plain[features].reset_index(drop=True))
assert (rows["winner"] == "white").all()
assert rows["board_fen"].iloc[0] == "rnbqkbnr/ppp2ppp/3p4/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq"
print("Test 1 passed: clock, eval comments and annotations give exactly the same features")

# Test 2: time groups from base minutes plus 40 x increment.
assert time_group(1, 0) == "bullet" and time_group(2, 1) == "bullet"   # 2 + 40/60 < 3
assert time_group(2, 2) == "blitz"                                        # 2 + 80/60 >= 3
assert time_group(3, 0) == "blitz" and time_group(5, 3) == "blitz"
assert time_group(10, 0) == "rapid" and time_group(15, 10) == "rapid"
assert time_group(30, 0) == "classical" and time_group(float("nan"), 0) == "unknown"
print("Test 2 passed: bullet, blitz, rapid and classical boundaries")


# Test 3: row-group sampling, filters and duplicate removal on a fake parquet file.
def fake_rows():
    """60 made-up games in 6 row groups of 10, with bad rows mixed in."""
    rows = []
    for group in range(6):
        for i in range(10):
            rating = 1000 + group * 100 + i        # the row group can be read back from the rating
            moves = OPERA if i % 2 else "1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Bg5 Be7 1/2-1/2"
            rows.append({"movetext": with_comments(moves), "WhiteElo": rating, "BlackElo": 1500,
                         "Result": "1-0" if i % 2 else "1/2-1/2", "TimeControl": "180+2",
                         "Termination": "Time forfeit" if i == 3 else "Normal",
                         "White": "Zebedee Testplayer", "Black": "Quentin Madeupname",
                         "Site": "https://example.org/abc123"})
        rows[-10]["WhiteElo"] = None                      # missing rating
        rows[-9]["Result"] = "*"                          # unfinished
        rows[-8]["movetext"] = "1. e4 e5 2. Nf3 *"        # 3 plies: too short
        rows[-7] = dict(rows[-5])                         # exact duplicate of row 5
    return rows


with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "fake.parquet"
    table = pa.Table.from_pylist(fake_rows())
    pq.write_table(table, path, row_group_size=10)
    assert pq.ParquetFile(path).num_row_groups == 6
    sample = sample_games("2021-05", 12, seed=3, per_group=4, shards=[str(path)], fs=LocalFileSystem())

    assert len(sample) == 12 and list(sample["game_idx"]) == list(range(12))
    assert (sample["result"].isin(["1-0", "0-1", "1/2-1/2"])).all()
    assert sample["movetext"].map(count_plies).between(5, 300).all()
    assert sample[["movetext", "white_rating", "black_rating"]].duplicated().sum() == 0
    groups = (sample["white_rating"] - 1000) // 100
    assert groups.value_counts().max() <= 4                # at most per_group games per row group
    assert groups.nunique() >= 3                            # so at least 3 row groups were read
    assert set(sample["time_group"]) == {"blitz"} and sample["month"].eq("2021-05").all()
    assert sample["ends_on_time"].sum() == ((sample["white_rating"] - 1000) % 100 == 3).sum()
    again = sample_games("2021-05", 12, seed=3, per_group=4, shards=[str(path)], fs=LocalFileSystem())
    assert again.equals(sample)                             # same seed, same sample
    try:
        sample_games("2021-05", 60, seed=3, per_group=10, shards=[str(path)], fs=LocalFileSystem())
        raise AssertionError("sample_games returned more good games than exist")
    except ValueError:
        pass
print("Test 3 passed: row-group sampling, filters and duplicate removal work on a fake file")

# Test 4: no output column looks like a name, id or URL (game_idx and game_index
# are row numbers), and the names in the fake file never reach the output.
out_columns = list(sample.columns) + list(build_rows(sample.head(3)).columns)
for column in out_columns:
    if column in ("game_idx", "game_index"):
        continue
    assert not re.search(r"name|player|site|url|title|event|^white$|^black$|id$", column.lower()), column
assert set(COLUMNS).isdisjoint({"White", "Black", "Site", "Event"})
text = sample.to_string() + build_rows(sample.head(3)).to_string()
assert "Zebedee" not in text and "Quentin" not in text and "example.org" not in text
assert EXTRA_COLUMNS == ["game_idx", "month", "time_group", "ends_on_time", "board_fen"]
print("Test 4 passed: no name, id or URL columns, and no names in the output")

# Test 5: keep= filters on the move text before sampling (engine_eval_experiments
# keeps games with [%eval] comments). In the fake file only the Opera Game rows
# carry them once the drawn game's comments are removed.
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "fake.parquet"
    rows = fake_rows()
    for row in rows:
        if row["movetext"] and row["movetext"].endswith("1/2-1/2"):
            row["movetext"] = strip_comments(row["movetext"])     # no [%eval] left
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=10)
    kept = sample_games("2021-05", 10, seed=3, per_group=10, shards=[str(path)], fs=LocalFileSystem(),
                        keep=lambda text: "[%eval" in text)
    assert len(kept) == 10 and kept["movetext"].str.contains("[%eval", regex=False).all()
    assert (kept["result"] == "1-0").all()
print("Test 5 passed: keep= keeps only the games whose move text passes the test")
