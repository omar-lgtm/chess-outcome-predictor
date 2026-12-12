"""
Engine evaluation features: Stockfish's opinion of a position as a model input.

The simple position features (material, mobility, hanging pieces...) cannot
see tactics, so the live model is too materialistic: it trusts material even
when one side is about to be mated or win it back. An engine evaluation fixes
much of that.

Two sources of evaluations, both from White's point of view:

* Lichess move text that was analysed on Lichess carries the evaluation after
  each move in a comment, for example "1. e4 { [%eval 0.2] [%clk 0:03:00] }"
  or "{ [%eval #-3] }" (Black mates in 3). parse_evals reads them. The
  training data comes from these comments.
* A local Stockfish binary, run for a short time on each position
  (stockfish_evals). The app uses this when a pasted game has no evaluations.

eval_features(pawns, mate) turns one evaluation into the model's inputs. A
missing evaluation gives NaN, which HistGradientBoostingClassifier handles.

No Streamlit code here.
"""

import os
import re
import shutil
from pathlib import Path

import chess
import numpy as np

from chess_app.clock_tools import ANNOTATION_RE, NAG_RE, SPLIT_RE
from chess_app.live_model_tools import clean_move_tokens

EVAL_RE = re.compile(r"\[%eval\s+(#)?([+-]?\d+(?:\.\d+)?)\]")
EVAL_CAP = 10.0          # evaluations are clipped to +-10 pawns; a forced mate counts as the cap
EVAL_FEATURES = [
    "engine_eval",       # pawns, White's point of view, clipped to +-EVAL_CAP (mate = +-EVAL_CAP)
    "engine_mate",       # +1 if White has a forced mate, -1 if Black has, 0 otherwise
]
THINK_TIME = 0.05        # seconds of Stockfish per position in the app (see the engine check)
STOCKFISH_PLACES = ("/usr/games/stockfish", "/usr/bin/stockfish", "/usr/local/bin/stockfish")


# --- Evaluations in Lichess move text -------------------------------------------------

def eval_value(comment):
    """
    (pawns, mate) from the first [%eval ...] of a comment, or None.
    pawns is a float for a normal evaluation and None for a mate score;
    mate is the signed number of moves to mate (positive: White mates) or None.
    """
    match = EVAL_RE.search(comment)
    if not match:
        return None
    is_mate, number = match.groups()
    if is_mate:
        return None, int(float(number))
    return float(number), None


def parse_evals(movetext):
    """
    The evaluation after each half-move, as two arrays with one value per ply
    (index 0 is ply 1): pawns (NaN for a mate score or no evaluation) and
    mate (signed moves to mate, NaN if none). Plies are counted the same way
    as clock_tools.parse_clocks and big_data_tools.count_plies.
    """
    pawns, mates, ply = [], [], 0
    for i, segment in enumerate(SPLIT_RE.split(str(movetext))):
        if i % 2 == 1:                       # a { comment }
            value = eval_value(segment)
            if value is not None and ply >= 1 and np.isnan(pawns[ply - 1]) and np.isnan(mates[ply - 1]):
                pawn_value, mate_value = value
                if pawn_value is not None:
                    pawns[ply - 1] = pawn_value
                else:
                    mates[ply - 1] = mate_value
            continue
        text = ANNOTATION_RE.sub("", NAG_RE.sub(" ", segment))
        new = len(clean_move_tokens(text))
        pawns.extend([np.nan] * new)
        mates.extend([np.nan] * new)
        ply += new
    return np.array(pawns, dtype=float), np.array(mates, dtype=float)


def has_evals(movetext):
    """True if the move text has at least one [%eval ...] comment."""
    return EVAL_RE.search(str(movetext)) is not None


def eval_coverage(movetext):
    """Share of half-moves that carry an evaluation (0 for a game without moves)."""
    pawns, mates = parse_evals(movetext)
    if len(pawns) == 0:
        return 0.0
    return float((~np.isnan(pawns) | ~np.isnan(mates)).mean())


# --- Features ----------------------------------------------------------------------------

def eval_features(pawns, mate=None):
    """
    The model inputs for one evaluation from White's point of view: pawns
    (None or NaN if unknown or a mate score) and mate (signed moves to mate,
    None or NaN if none). A mate in 0 (the side to move is mated) keeps the
    sign Lichess and python-chess give it.
    """
    mate = None if mate is None or (isinstance(mate, float) and np.isnan(mate)) else mate
    if mate is not None:
        sign = 1.0 if mate > 0 else -1.0
        return {"engine_eval": sign * EVAL_CAP, "engine_mate": sign}
    if pawns is None or np.isnan(pawns):
        return {"engine_eval": np.nan, "engine_mate": np.nan}
    return {"engine_eval": float(np.clip(pawns, -EVAL_CAP, EVAL_CAP)), "engine_mate": 0.0}


def eval_rows(movetext, plies):
    """eval_features at each ply in plies (the evaluation after that move), with a ply key."""
    pawns, mates = parse_evals(movetext)
    out = []
    for p in plies:
        if 1 <= p <= len(pawns):
            out.append({"ply": p, **eval_features(pawns[p - 1], mates[p - 1])})
        else:
            out.append({"ply": p, **eval_features(None)})
    return out


# --- A local Stockfish ------------------------------------------------------------------

def find_stockfish():
    """
    Path of a Stockfish binary, or None. Looks at the STOCKFISH_PATH
    environment variable, then "stockfish" on the PATH, then the places the
    Debian package uses (Streamlit Community Cloud installs it from
    packages.txt into /usr/games). STOCKFISH_PATH=none switches the engine
    off (the page tests use it, so they do not depend on what is installed).
    """
    setting = os.environ.get("STOCKFISH_PATH")
    if setting and setting.strip().lower() == "none":
        return None
    candidates = [setting, shutil.which("stockfish"), *STOCKFISH_PLACES]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    return None


def score_to_eval(score):
    """
    (pawns, mate) from a python-chess PovScore, White's point of view. Only
    for positions that are not over (stockfish_evals skips those), so mate
    is never 0.
    """
    white = score.white()
    mate = white.mate()
    if mate is not None:
        return None, mate
    return white.score() / 100.0, None


def stockfish_evals(moves, think_time=THINK_TIME, path=None, progress=None):
    """
    Stockfish's evaluation of the position after each move (ply 1 to the
    last), as two arrays like parse_evals: pawns and mate. Runs think_time
    seconds per position on one thread. moves are python-chess Move objects
    from the start position. progress(done, total) is called after each
    position if given. Finished positions (checkmate, stalemate) are not
    analysed; the app shows the real result there.

    Raises FileNotFoundError if no binary is found.
    """
    import chess.engine     # imported here: only the app's engine path needs it
    path = path or find_stockfish()
    if path is None:
        raise FileNotFoundError("Stockfish was not found.")
    pawns = np.full(len(moves), np.nan)
    mates = np.full(len(moves), np.nan)
    board = chess.Board()
    with chess.engine.SimpleEngine.popen_uci(path) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        for index, move in enumerate(moves):
            board.push(move)
            if not board.is_game_over():
                info = engine.analyse(board, chess.engine.Limit(time=think_time))
                pawn_value, mate_value = score_to_eval(info["score"])
                if pawn_value is not None:
                    pawns[index] = pawn_value
                else:
                    mates[index] = mate_value
            if progress is not None:
                progress(index + 1, len(moves))
    return pawns, mates


def stockfish_version(path=None):
    """The engine's name as it reports it (for example "Stockfish 17"), or None."""
    import chess.engine
    path = path or find_stockfish()
    if path is None:
        return None
    try:
        with chess.engine.SimpleEngine.popen_uci(path) as engine:
            return engine.id.get("name")
    except (OSError, chess.engine.EngineError):
        return None
