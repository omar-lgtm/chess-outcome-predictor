"""
Board encoding and cached arrays for the neural network experiment.

encode_fen turns a position into 17 planes of 8 x 8 (uint8), always from
White's point of view (the board is never flipped):

    planes 0 to 5    white pawn, knight, bishop, rook, queen, king
    planes 6 to 11   black pawn, knight, bishop, rook, queen, king
    planes 12 to 15  castling rights K, Q, k, q (whole plane 1 if available)
    plane 16         side to move (whole plane 1 if White is to move)

Square (rank r, file f) is stored at [r - 1, f], so a1 is [0, 0], e4 is
[3, 4] and h8 is [7, 7].

The scalar block (float32) depends on the variant:

    board     ply / 120
    ratings   ply / 120, rating_diff / 400, white_rating / 2000, black_rating / 2000
    hybrid    the ratings scalars plus the 47 position-only features of the
              live models, standardised with the TRAINING mean and standard
              deviation (saved to a json file)

Labels are numbers: 0 black, 1 draw, 2 white.

Run  python -m experiments.nn_tools  to build the cached arrays in data/biglichess/nn_cache/
(train, val and test). No names or site ids are read or stored; game_idx is
the row number made by big_data_tools.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from chess_app.paths import MODELS_DIR

PIECES = "PNBRQKpnbrqk"
PLANE = {piece: i for i, piece in enumerate(PIECES)}
CASTLING = "KQkq"
N_PLANES = 17
LABELS = {"black": 0, "draw": 1, "white": 2}
RATING_SCALARS = ["ply", "rating_diff", "white_rating", "black_rating"]
SCALE = {"ply": 120.0, "rating_diff": 400.0, "white_rating": 2000.0, "black_rating": 2000.0}
VARIANTS = ("board", "ratings", "hybrid")

DATA = Path("data/biglichess")
CACHE = DATA / "nn_cache"
STANDARDISER_FILE = CACHE / "hybrid_standardiser.json"
META_FILE = MODELS_DIR / "live_model_meta.json"


def hand_features():
    """The 47 position-only features of the live models, in their stored order."""
    return list(json.loads(META_FILE.read_text(encoding="utf-8"))["features_position_only"])


# --- Board planes -------------------------------------------------------------------

def encode_fen(board_fen):
    """
    17 x 8 x 8 uint8 planes for one position. board_fen is a FEN, or its first
    fields: piece placement, side to move and castling rights (as stored in
    the big Lichess parts). Missing side or castling fields count as White
    to move and no castling rights.
    """
    fields = str(board_fen).split()
    placement = fields[0]
    side = fields[1] if len(fields) > 1 else "w"
    castling = fields[2] if len(fields) > 2 else "-"
    planes = np.zeros((N_PLANES, 8, 8), dtype=np.uint8)
    ranks = placement.split("/")
    if len(ranks) != 8:
        raise ValueError("A FEN placement needs 8 ranks.")
    for row, text in enumerate(ranks):          # the first rank in a FEN is rank 8
        rank_index, file = 7 - row, 0
        for char in text:
            if char.isdigit():
                file += int(char)
            else:
                if char not in PLANE or file > 7:
                    raise ValueError(f"Bad FEN placement: {placement}")
                planes[PLANE[char], rank_index, file] = 1
                file += 1
        if file != 8:
            raise ValueError(f"Bad FEN rank: {text}")
    for i, right in enumerate(CASTLING):
        if right in castling:
            planes[12 + i] = 1
    if side == "w":
        planes[16] = 1
    return planes


def encode_many(fens):
    """N x 17 x 8 x 8 uint8 array for a sequence of FENs (repeated FENs are encoded once)."""
    fens = pd.Series(fens).astype(str).to_numpy()
    out = np.empty((len(fens), N_PLANES, 8, 8), dtype=np.uint8)
    seen = {}
    for i, fen in enumerate(fens):
        planes = seen.get(fen)
        if planes is None:
            planes = encode_fen(fen)
            if len(seen) < 200_000:
                seen[fen] = planes
        out[i] = planes
    return out


# --- Scalars ----------------------------------------------------------------------------

def fit_standardiser(train_df, path=STANDARDISER_FILE):
    """Mean and standard deviation of the hand-made features on TRAINING rows, saved to json."""
    names = hand_features()
    mean = train_df[names].astype(float).mean()
    std = train_df[names].astype(float).std(ddof=0).replace(0, 1.0)
    stats = {"note": "Mean and standard deviation of the hand-made features over the TRAIN "
                     "positions only, for the hybrid scalar block.",
             "features": names, "mean": mean.round(8).to_dict(), "std": std.round(8).to_dict()}
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return stats


def scalars(df, variant, stats=None):
    """The float32 scalar block for one variant ("board", "ratings" or "hybrid")."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    columns = RATING_SCALARS[:1] if variant == "board" else RATING_SCALARS
    block = np.column_stack([df[c].astype(float).to_numpy() / SCALE[c] for c in columns])
    if variant == "hybrid":
        if stats is None:
            stats = json.loads(STANDARDISER_FILE.read_text(encoding="utf-8"))
        names = stats["features"]
        mean = np.array([stats["mean"][n] for n in names])
        std = np.array([stats["std"][n] for n in names])
        block = np.column_stack([block, (df[names].astype(float).to_numpy() - mean) / std])
    return block.astype(np.float32)


def labels(df):
    return df["winner"].map(LABELS).to_numpy().astype(np.int64)


# --- Splits and the cache ---------------------------------------------------------------------

def load_parts(folder, columns):
    paths = sorted(Path(folder).glob("*.parquet"))
    if not paths:
        raise SystemExit(f"STOP: no parquet parts in {folder}.")
    rows = pd.concat((pd.read_parquet(p, columns=columns) for p in paths), ignore_index=True)
    return rows[rows["ply"].between(5, 120)].reset_index(drop=True)


def split_train_val(rows, seed=0, val_share=0.2):
    """TRAIN: every May game plus 80% of June games; VAL: the other June games. By game, never by position."""
    june_games = np.sort(rows.loc[rows["month"] == "2021-06", "game_idx"].unique())
    rng = np.random.default_rng(seed)
    val_games = set(rng.choice(june_games, size=int(round(len(june_games) * val_share)), replace=False))
    is_val = rows["game_idx"].isin(val_games).to_numpy()
    return rows[~is_val].reset_index(drop=True), rows[is_val].reset_index(drop=True)


def save_split(name, rows, stats):
    """Write one split's arrays as .npy files and return a summary."""
    folder = CACHE / name
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {
        "boards": encode_many(rows["board_fen"]),
        "scalars": scalars(rows, "hybrid", stats),     # columns 0 (board), 0 to 3 (ratings), all (hybrid)
        "labels": labels(rows),
        "game_idx": rows["game_idx"].to_numpy().astype(np.int64),
        "ply": rows["ply"].to_numpy().astype(np.int16),
        "time_group": rows["time_group"].to_numpy().astype("<U9"),
        "ends_on_time": rows["ends_on_time"].to_numpy().astype(bool),
    }
    for key, value in arrays.items():
        np.save(folder / f"{key}.npy", value)
    shares = pd.Series(arrays["labels"]).map({v: k for k, v in LABELS.items()}).value_counts(normalize=True)
    print(f"{name}: {rows['game_idx'].nunique()} games, {len(rows)} positions; labels "
          + ", ".join(f"{k} {shares.get(k, 0):.1%}" for k in ("white", "draw", "black")))
    for key, value in arrays.items():
        print(f"   {key:12s} {str(value.shape):22s} {str(value.dtype):8s} {value.nbytes / 1e6:8.1f} MB")


def load_split(name, variant, mmap=True):
    """(boards, scalar block for the variant, labels, extra dict) from the cache."""
    folder = CACHE / name
    mode = "r" if mmap else None
    boards = np.load(folder / "boards.npy", mmap_mode=mode)
    block = np.load(folder / "scalars.npy")
    width = {"board": 1, "ratings": 4, "hybrid": block.shape[1]}[variant]
    extra = {key: np.load(folder / f"{key}.npy") for key in ("game_idx", "ply", "time_group", "ends_on_time")}
    return boards, block[:, :width], np.load(folder / "labels.npy"), extra


def build_cache():
    columns = hand_features() + ["rating_diff", "white_rating", "black_rating", "winner",
                                 "game_idx", "month", "time_group", "ends_on_time", "board_fen"]
    columns = list(dict.fromkeys(columns))
    rows = load_parts(DATA / "train_parts", columns)
    train, val = split_train_val(rows)
    test = load_parts(DATA / "test_oct_parts", columns)
    if set(train["game_idx"]) & set(val["game_idx"]) or set(test["month"]) != {"2021-10"}:
        raise SystemExit("STOP: the splits overlap or the test set is not October 2021.")
    print(f"TRAIN: May 2021 plus 80% of June 2021 games; VAL: the other 20% of June games; "
          f"TEST: October 2021.")
    print("Note: the large gradient boosting models were trained on all of May and June; the "
          "network sees May and 80% of June, so the comparison slightly favours the boosting models.")
    stats = fit_standardiser(train)
    for name, part in (("train", train), ("val", val), ("test", test)):
        save_split(name, part, stats)
    print(f"Saved the standardiser to {STANDARDISER_FILE}")


if __name__ == "__main__":
    build_cache()
