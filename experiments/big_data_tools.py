"""
Sampling and feature building for a larger Lichess experiment.

Games come from the Hugging Face dataset Lichess/standard-chess-games
(one folder per month, split into parquet shards). Only a few columns are
read, through the Hugging Face file system, so only those byte ranges of
the chosen row groups are downloaded.

No player names, ids or site URLs are read or stored. The features are
made with the existing live_model_tools functions, so they are exactly the
features the live models use.
"""

import hashlib
import re
import time
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from chess_app.inplay_tools import feature_groups, parse_moves
from chess_app.clock_tools import ANNOTATION_RE, NAG_RE   # shared with the app
from chess_app.live_model_tools import clean_move_tokens, rows_at_plies

REPO = "datasets/Lichess/standard-chess-games"
# The only columns read from the dataset (no names, ids or URLs).
COLUMNS = ["movetext", "WhiteElo", "BlackElo", "Result", "TimeControl", "Termination"]
RESULTS = {"1-0": "white", "0-1": "black", "1/2-1/2": "draw"}
MIN_PLIES, MAX_PLIES = 5, 300
STEP, MAX_PLY = 5, 120
# Columns of data/live_features.csv, in the same order.
LIVE_COLUMNS = ["game_index", "ply", "winner"] + feature_groups()["P3"]
EXTRA_COLUMNS = ["game_idx", "month", "time_group", "ends_on_time", "board_fen"]

# Bytes read from remote files, counted so a run can stop before a limit.
DOWNLOAD = {"bytes": 0}


class CountingFile:
    """A file wrapper that adds every byte read to DOWNLOAD["bytes"]."""

    def __init__(self, handle):
        self.handle = handle

    def read(self, *args):
        data = self.handle.read(*args)
        DOWNLOAD["bytes"] += len(data)
        return data

    def __getattr__(self, name):
        return getattr(self.handle, name)


def hf_filesystem():
    from huggingface_hub import HfFileSystem   # imported here so tests need no network
    return HfFileSystem()


def month_shards(month, fs=None):
    """The parquet shard paths of one month, for example month="2021-05"."""
    fs = fs or hf_filesystem()
    year, mm = month.split("-")
    return sorted(fs.glob(f"{REPO}/data/year={year}/month={mm}/*.parquet"))


# --- Cleaning the move text -----------------------------------------------------

COMMENT_RE = re.compile(r"\{[^}]*\}")       # { [%clk 0:03:00] } and { [%eval 0.3] }


def strip_comments(movetext):
    """Move text without clock and evaluation comments or annotations."""
    text = COMMENT_RE.sub(" ", movetext)
    text = NAG_RE.sub(" ", text)
    return ANNOTATION_RE.sub("", text)


def count_plies(movetext):
    """Number of half-moves in the move text (comments and numbers removed)."""
    return len(clean_move_tokens(strip_comments(movetext)))


# --- Time control ----------------------------------------------------------------

def parse_time_control(value):
    """PGN TimeControl in seconds ("180+2") to (base_minutes, increment_seconds)."""
    match = re.fullmatch(r"(\d+)\+(\d+)", str(value))
    if not match:
        return np.nan, np.nan
    return int(match.group(1)) / 60, int(match.group(2))


def time_group(base_minutes, increment_seconds):
    """bullet, blitz, rapid or classical, from base minutes + 40 x increment."""
    if pd.isna(base_minutes):
        return "unknown"
    estimate = base_minutes + 40 * increment_seconds / 60
    if estimate < 3:
        return "bullet"
    if estimate <= 8:
        return "blitz"
    if estimate <= 25:
        return "rapid"
    return "classical"


# --- Sampling ----------------------------------------------------------------------

def _filter(rows):
    """Keep games with both ratings, a decisive or drawn result, 5 to 300 plies."""
    keep = rows["WhiteElo"].notna() & rows["BlackElo"].notna() & rows["Result"].isin(RESULTS)
    rows = rows[keep].copy()
    rows["n_plies"] = rows["movetext"].map(count_plies)
    return rows[rows["n_plies"].between(MIN_PLIES, MAX_PLIES)]


def _game_hash(row):
    """A hash of the moves and both ratings, used only to drop duplicates."""
    key = f"{row.movetext}|{int(row.WhiteElo)}|{int(row.BlackElo)}"
    return hashlib.sha1(key.encode("utf-8")).digest()


def sample_games(month, n_games, seed, per_group=250, shards=None, fs=None, max_bytes=None, keep=None):
    """
    A random sample of n_games games from one month.

    Random shards of the month are opened, then random row groups inside
    them; from each row group a random subset of per_group games is taken,
    filtered and de-duplicated, until n_games are kept. Only COLUMNS are
    read. shards and fs can be given (tests use local files); max_bytes
    stops the run with an error if the download counter passes it. keep,
    if given, is a test on the move text: only games it accepts are kept
    (engine_eval_experiments.py keeps games with [%eval] comments).

    Returns one row per game: game_idx (0..n-1), month, white_rating,
    black_rating, result, time_group, ends_on_time, base_minutes,
    increment_seconds, movetext and base_seconds (the base time in seconds).
    """
    fs = fs or hf_filesystem()
    shards = list(shards) if shards is not None else month_shards(month, fs)
    if not shards:
        raise ValueError(f"No shards found for {month}.")
    rng = np.random.default_rng(seed)
    opened, handles, used, seen, kept = {}, [], set(), set(), []
    order = list(rng.permutation(len(shards)))
    try:
        _sample_loop(fs, shards, rng, n_games, per_group, max_bytes,
                     opened, handles, used, seen, kept, order, keep)
    finally:
        for handle in handles:
            handle.close()
    games = pd.DataFrame(kept)
    return _game_table(games, month)


def _sample_loop(fs, shards, rng, n_games, per_group, max_bytes,
                 opened, handles, used, seen, kept, order, keep=None):
    """The sampling loop of sample_games (kept is filled in place)."""
    total = 0
    while total < n_games:
        if not order:
            order = list(rng.permutation(len(shards)))     # every shard visited: go round again
        shard = shards[order.pop()]
        if shard not in opened:
            handles.append(fs.open(shard, "rb", cache_type="none"))
            opened[shard] = pq.ParquetFile(CountingFile(handles[-1]))
        reader = opened[shard]
        free = [g for g in range(reader.num_row_groups) if (shard, g) not in used]
        if not free:
            if len(used) >= sum(f.num_row_groups for f in opened.values()) and len(opened) == len(shards):
                raise ValueError("Not enough games in these shards.")
            continue
        group = int(rng.choice(free))
        used.add((shard, group))
        rows = reader.read_row_group(group, columns=COLUMNS).to_pandas()
        rows = rows.iloc[rng.permutation(len(rows))[:per_group]]
        if keep is not None:
            rows = rows[rows["movetext"].map(keep).astype(bool)]
        rows = _filter(rows)
        for row in rows.itertuples(index=False):
            key = _game_hash(row)
            if key in seen:
                continue
            seen.add(key)
            kept.append(row)
            total += 1
            if total >= n_games:
                break
        if max_bytes is not None and DOWNLOAD["bytes"] > max_bytes:
            raise RuntimeError(f"Download limit passed ({DOWNLOAD['bytes'] / 1e6:.0f} MB).")


def _game_table(games, month):
    """The sampled games as the output table of sample_games."""
    clocks = games["TimeControl"].map(parse_time_control)
    out = pd.DataFrame({
        "game_idx": np.arange(len(games)),
        "month": month,
        "white_rating": games["WhiteElo"].astype(int).to_numpy(),
        "black_rating": games["BlackElo"].astype(int).to_numpy(),
        "result": games["Result"].to_numpy(),
        "base_minutes": [b for b, _ in clocks],
        "increment_seconds": [i for _, i in clocks],
        "ends_on_time": (games["Termination"] == "Time forfeit").to_numpy(),
        "movetext": games["movetext"].to_numpy(),
    })
    out["time_group"] = [time_group(b, i) for b, i in zip(out["base_minutes"], out["increment_seconds"])]
    out["base_seconds"] = out["base_minutes"] * 60
    return out[["game_idx", "month", "white_rating", "black_rating", "result", "time_group",
                "ends_on_time", "base_minutes", "increment_seconds", "movetext", "base_seconds"]]


# --- Features ---------------------------------------------------------------------------

def build_rows(games):
    """
    Feature rows at plies 5, 10, ..., 120 for each game, never at the final
    position (only plies before the last move). Uses live_model_tools, so
    the features match the live models exactly. Columns: every column of
    data/live_features.csv, then game_idx, month, time_group, ends_on_time
    and board_fen (piece placement, side to move and castling rights).
    rated is 1 for every game: the dataset holds rated games only.
    """
    out = []
    for game in games.itertuples(index=False):
        text = " ".join(clean_move_tokens(strip_comments(game.movetext)))
        n_plies = len(text.split())
        plies = [p for p in range(STEP, MAX_PLY + 1, STEP) if p < n_plies]
        if not plies:
            continue
        pre_game = {"white_rating": game.white_rating, "black_rating": game.black_rating,
                    "base_minutes": game.base_minutes, "increment_seconds": game.increment_seconds,
                    "rated": 1}
        rows = rows_at_plies(game.game_idx, text, pre_game, plies)
        if not rows:
            continue
        # The board at the same plies, for the FEN column.
        moves = parse_moves(" ".join(text.split()[:plies[-1]]))
        board, fens, wanted = chess.Board(), {}, set(plies)
        for ply, move in enumerate(moves, start=1):
            board.push(move)
            if ply in wanted:
                fens[ply] = " ".join(board.fen().split()[:3])
        for row in rows:
            row["winner"] = RESULTS[game.result]
            row["game_idx"] = game.game_idx
            row["month"] = game.month
            row["time_group"] = game.time_group
            row["ends_on_time"] = bool(game.ends_on_time)
            row["board_fen"] = fens[row["ply"]]
        out.extend(rows)
    return pd.DataFrame(out, columns=LIVE_COLUMNS + EXTRA_COLUMNS)


# --- Resumable parts ----------------------------------------------------------------------

def month_offset(month):
    """game_idx offset for a month, so ids never repeat across months (2021-05 -> 202105000000)."""
    return int(month.replace("-", "")) * 1_000_000


def build_parts(split_name, month, n_games, seed, out_dir, chunk=5000, fs=None, max_bytes=None):
    """
    Sample n_games from month and write parquet parts of chunk games each to
    out_dir (part files {split_name}_{month}_part{i:02d}.parquet). Parts
    that already exist are skipped, so a stopped run can be restarted.

    The month's shards are shuffled once with seed and split between the
    parts, so no two parts read the same row group. game_idx is unique
    across months and parts: month_offset(month) + part * chunk + i.
    """
    fs = fs or hf_filesystem()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = month_shards(month, fs)
    n_parts = -(-n_games // chunk)
    shuffled = [shards[i] for i in np.random.default_rng(seed).permutation(len(shards))]
    start_all = time.perf_counter()
    for part in range(n_parts):
        path = out_dir / f"{split_name}_{month}_part{part:02d}.parquet"
        if path.exists():
            print(f"  {path.name} exists, skipped", flush=True)
            continue
        start = time.perf_counter()
        before = DOWNLOAD["bytes"]
        size = min(chunk, n_games - part * chunk)
        games = sample_games(month, size, seed * 1000 + part, shards=shuffled[part::n_parts],
                             fs=fs, max_bytes=max_bytes)
        games["game_idx"] = month_offset(month) + part * chunk + games["game_idx"]
        rows = build_rows(games)
        tmp = path.with_suffix(".tmp")
        rows.to_parquet(tmp, index=False)
        tmp.replace(path)      # only complete parts get the final name
        print(f"  {path.name}: {size} games, {len(rows)} positions, "
              f"{(DOWNLOAD['bytes'] - before) / 1e6:.0f} MB read, "
              f"{time.perf_counter() - start:.0f} s (total {time.perf_counter() - start_all:.0f} s)",
              flush=True)
