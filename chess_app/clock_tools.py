"""
Clock features from Lichess-style move text.

Lichess (and Chess.com) PGNs put the clock after each move in a comment,
for example "1. e4 { [%clk 0:03:00] } 1... e5 { [%eval 0.2] [%clk 0:02:58] }".
The value is the time the player who just moved has left, in h:mm:ss
(sometimes with tenths of a second).

clock_features(clocks, ply, ...) uses only the clocks of the first `ply`
half-moves, so every feature is known at that point of the game. A clock
that is missing gives NaN, which HistGradientBoostingClassifier handles.
"""

import re

import numpy as np

from chess_app.live_model_tools import clean_move_tokens

NAG_RE = re.compile(r"\$\d+")                # numeric annotation glyphs
ANNOTATION_RE = re.compile(r"[?!]+(?=\s|$)") # e4?! or Nf3?? (python-chess rejects these)

CLK_RE = re.compile(r"\[%clk\s+(\d+):(\d{1,2}):(\d{1,2}(?:\.\d+)?)\]")
SPLIT_RE = re.compile(r"(\{[^}]*\})")

CLOCK_FEATURES = [
    "white_clock", "black_clock",            # seconds left after each side's last move
    "clock_log_ratio",                       # log((white_clock + 1) / (black_clock + 1))
    "clock_sum",                             # white_clock + black_clock
    "white_clock_frac", "black_clock_frac",  # each clock as a fraction of the base time
    "white_spent_last", "white_spent_before_last",   # seconds White spent on its last two moves
    "black_spent_last", "black_spent_before_last",   # the same for Black
]


def clock_seconds(comment):
    """Seconds in the first [%clk h:mm:ss] of a comment, or None."""
    match = CLK_RE.search(comment)
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def parse_clocks(movetext):
    """
    Seconds left after each half-move, as an array with one value per ply
    (index 0 is ply 1). NaN where a move has no clock comment. Plies are
    counted the same way as big_data_tools.count_plies.
    """
    clocks, ply = [], 0
    for i, segment in enumerate(SPLIT_RE.split(str(movetext))):
        if i % 2 == 1:                       # a { comment }
            seconds = clock_seconds(segment)
            if seconds is not None and ply >= 1 and np.isnan(clocks[ply - 1]):
                clocks[ply - 1] = seconds
            continue
        text = ANNOTATION_RE.sub("", NAG_RE.sub(" ", segment))
        new = len(clean_move_tokens(text))
        clocks.extend([np.nan] * new)
        ply += new
    return np.array(clocks, dtype=float)


def has_clocks(movetext):
    """True if the move text has at least one clock comment."""
    return CLK_RE.search(str(movetext)) is not None


def _spent(side_clocks, base_seconds, increment_seconds):
    """Seconds spent on each move of one side: previous clock - clock + increment."""
    previous = np.concatenate([[base_seconds], side_clocks[:-1]])
    return previous - side_clocks + increment_seconds


def clock_features(clocks, ply, base_seconds, increment_seconds):
    """
    The clock features after `ply` half-moves, from clocks[:ply] only.
    base_seconds and increment_seconds come from the time control (NaN if
    unknown). White moves on odd plies (index 0, 2, ...), Black on even.
    """
    known = np.asarray(clocks, dtype=float)[:ply]
    base = float(base_seconds) if base_seconds is not None else np.nan
    inc = float(increment_seconds) if increment_seconds is not None else np.nan
    white, black = known[0::2], known[1::2]
    w = white[-1] if len(white) else np.nan
    b = black[-1] if len(black) else np.nan
    out = {"white_clock": w, "black_clock": b,
           "clock_log_ratio": np.log((w + 1) / (b + 1)), "clock_sum": w + b}
    ok_base = np.isfinite(base) and base > 0
    out["white_clock_frac"] = w / base if ok_base else np.nan
    out["black_clock_frac"] = b / base if ok_base else np.nan
    for side, side_clocks in (("white", white), ("black", black)):
        spent = _spent(side_clocks, base, inc) if len(side_clocks) else np.array([])
        out[f"{side}_spent_last"] = spent[-1] if len(spent) >= 1 else np.nan
        out[f"{side}_spent_before_last"] = spent[-2] if len(spent) >= 2 else np.nan
    return {name: float(out[name]) for name in CLOCK_FEATURES}


def clock_rows(movetext, plies, base_seconds, increment_seconds):
    """clock_features at each ply in plies, as a list of dicts with a ply key."""
    clocks = parse_clocks(movetext)
    return [{"ply": p, **clock_features(clocks, p, base_seconds, increment_seconds)} for p in plies]
