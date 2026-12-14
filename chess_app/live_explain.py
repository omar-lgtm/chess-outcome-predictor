"""
A rough explanation of one live-game estimate: which groups of features
the model leaned on at a given ply.

For each group (material, mobility, and so on), the group's features are
replaced by typical values (the medians over the training games, stored in
live_model_baselines.json) and the change in White's expected score is
measured. A big change means the model leaned on that group. It is an
approximation, not an exact breakdown: the parts do not add up to the total.

No Streamlit code here.
"""

import json
import re
from pathlib import Path

import pandas as pd

from chess_app.live_model_tools import ordered_features
from chess_app.paths import MODELS_DIR

BASELINES_FILE = MODELS_DIR / "live_model_baselines.json"
# Medians of the clock features (May and June 2021 training positions), for
# the clock models only.
CLOCK_BASELINES_FILE = MODELS_DIR / "live_model_baselines_clock.json"
# Medians of the engine features (analysed May and June 2021 training
# positions), for the engine models only.
ENGINE_BASELINES_FILE = MODELS_DIR / "live_model_baselines_engine.json"

# Each group: a plain label and a pattern for the feature names it holds.
GROUPS = [
    ("Material", r"^(pawns|knights|bishops|rooks|queens)_|^material_(balance|total)$"),
    ("King safety and castling",
     r"^(can_castle_kingside|can_castle_queenside|king_file|king_rank|king_on_start|castled_approx)_"),
    ("Piece development", r"^(minors_off_start|queen_off_start)_"),
    ("Centre control", r"^centre_(pawns|attacks)_"),
    ("Mobility", r"^mobility_"),
    ("Pawn structure", r"^(doubled|isolated|passed)_pawns_"),
    ("Pieces under attack", r"^hanging_(count|value)_|^is_check$"),
    ("Ratings", r"^(rating_diff|white_rating|black_rating)$"),
    ("Move number and side to move", r"^(ply|white_to_move)$"),
]

# The clock features (all together). Only the clock models have them, so the
# clock-free models' explanations never include this group.
CLOCK_GROUPS = [
    ("Clock (time left)", r"^(white_clock|black_clock|clock_log_ratio|clock_sum|white_clock_frac|"
                          r"black_clock_frac|white_spent_last|white_spent_before_last|"
                          r"black_spent_last|black_spent_before_last)$"),
]

# The engine evaluation (both features together). Only the engine models have it.
ENGINE_GROUPS = [
    ("Engine evaluation", r"^engine_(eval|mate)$"),
]


# Groups that are computed but never reported. Setting the move number and
# side to move to "typical" values is a crude comparison (side to move is
# just 0 or 1), so this group is left out of every explanation.
HIDDEN_GROUPS = ("Move number and side to move",)


def load_baselines(path=BASELINES_FILE):
    """The stored median of every feature, as a dict."""
    return json.loads(Path(path).read_text(encoding="utf-8"))["medians"]


def load_clock_baselines():
    """The medians for the clock models: every live feature plus the clock features."""
    return {**load_baselines(), **load_baselines(CLOCK_BASELINES_FILE)}


def load_engine_baselines():
    """The medians for the engine models: every live feature plus the engine features."""
    return {**load_baselines(), **load_baselines(ENGINE_BASELINES_FILE)}


def load_engine_clock_baselines():
    """The medians for the engine-and-clock model: every live, clock and engine feature."""
    return {**load_clock_baselines(), **load_baselines(ENGINE_BASELINES_FILE)}


def feature_groups(feature_names):
    """{label: [feature names]} for the groups present in feature_names."""
    groups = {}
    for label, pattern in GROUPS + CLOCK_GROUPS + ENGINE_GROUPS:
        members = [name for name in feature_names if re.search(pattern, name)]
        if members:
            groups[label] = members
    return groups


def _expected_white(model, meta, X):
    """White's expected score (P(white) + half P(draw)) for each row of X."""
    proba = model.predict_proba(X)
    names = [meta["classes"][str(int(c))] for c in model.classes_]
    return proba[:, names.index("white")] + 0.5 * proba[:, names.index("draw")]


def explain_ply(bundle, features_row, use_ratings, top=3, terminal=False, baselines=None):
    """
    Which feature groups the model leaned on for one position.

    features_row: the features after that ply (a dict or Series, including
    "ply"). Returns a list of (label, change), largest absolute change first,
    where change is White's expected score with the real features minus
    with that group set to the training medians, in percentage points.
    Returns [] for plies outside the model's range or finished positions.
    top limits the list (None for every group). The groups in HIDDEN_GROUPS
    are never returned.
    """
    meta = bundle["meta"]
    ply = int(features_row["ply"])
    if terminal or ply < meta.get("min_ply", 5) or ply > meta["max_ply"]:
        return []
    baselines = load_baselines() if baselines is None else baselines
    model = bundle["with_ratings" if use_ratings else "position_only"]
    names = meta["features_with_ratings" if use_ratings else "features_position_only"]
    groups = feature_groups(names)

    # Row 0 is the real position; each later row has one group replaced.
    real = {name: float(features_row[name]) if features_row[name] is not None else float("nan")
            for name in names}
    rows = [real]
    for members in groups.values():
        rows.append({**real, **{name: baselines[name] for name in members}})
    X = ordered_features(pd.DataFrame(rows).astype(float), names, model)
    scores = _expected_white(model, meta, X)

    changes = [(label, float(100 * (scores[0] - scores[i + 1])))
               for i, label in enumerate(groups) if label not in HIDDEN_GROUPS]
    changes.sort(key=lambda pair: abs(pair[1]), reverse=True)
    return changes if top is None else changes[:top]
