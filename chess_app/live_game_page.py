"""
The "Move by move" tab of the Streamlit app.

The user pastes one game (a bare move list or a full PGN). The app shows
the estimated chance of a white win, a draw and a black win after every
ply, from live_model_tools.predict_curve, with the board at any chosen ply.

Privacy: only the moves, the clock comments and three headers (WhiteElo,
BlackElo and TimeControl) are read. The time control is used only to decide
whether the clock model can be used and to work out its clock features; it
is never shown. Player names, sites, dates and every other header are
ignored and never shown or cached.

Clock times: if every half-move has a [%clk] comment and the TimeControl
header gives a readable base time, the clock models are used (decided once
per game). Otherwise the clock-free models are used, with a one-line reason.

Engine evaluation: if the game carries Lichess [%eval] comments on (almost)
every move, those are used; otherwise, if a Stockfish binary is installed
(packages.txt installs one on Streamlit Community Cloud), Stockfish looks at
each position for engine_tools.THINK_TIME seconds. With an evaluation, the
engine models are used; without one, the page works as before.

Engine and clock together: with an evaluation, clock times the clock model
can use and both ratings, the engine-and-clock model is used. It has no
position-only version, so without ratings the position-only engine model is
used and the clock times are left out.
"""

import hashlib
import io
import os
import re

import altair as alt
import chess
import chess.pgn
import chess.svg
import numpy as np
import pandas as pd
import streamlit as st

from chess_app.clock_tools import clock_features, has_clocks, parse_clocks
from chess_app.engine_tools import (
    THINK_TIME, eval_features, find_stockfish, has_evals, parse_evals, stockfish_evals, stockfish_version,
)
from chess_app.inplay_tools import position_features
from chess_app.live_explain import (
    explain_ply, load_clock_baselines, load_engine_baselines, load_engine_clock_baselines,
)
from chess_app.live_model_tools import APP_MODELS, MODEL_FILES, load_bundle, predict_curve
from chess_app.paths import MODELS_DIR
from chess_app.style import RESULT_COLOURS

MAX_BYTES = 100 * 1024   # 100 KB of pasted text
MAX_PLIES = 300
# A game's own [%eval] comments are used when at least this share of its
# half-moves has one (the last move of a mate often has none).
MIN_EVAL_COVERAGE = 0.9
MIN_RATING, MAX_RATING = 100, 3500

TEXT_KEY = "live_game_text"

# A famous public-domain game (Morphy, Paris 1858), used as the example.
OPERA_GAME = (
    "1.e4 e5 2.Nf3 d6 3.d4 Bg4 4.dxe5 Bxf3 5.Qxf3 dxe5 6.Bc4 Nf6 7.Qb3 Qe7 "
    "8.Nc3 c6 9.Bg5 b5 10.Nxb5 cxb5 11.Bxb5+ Nbd7 12.O-O-O Rd8 13.Rxd7 Rxd7 "
    "14.Rd1 Qe6 15.Bxd7+ Nxd7 16.Qb8+ Nxb8 17.Rd8#"
)

# A made-up game with made-up clock times (3 minutes, no increment): the
# moves are a common Ruy Lopez line; White moves quickly while Black spends
# about 9 seconds a move and is down to 3 seconds by move 20.
CLOCK_EXAMPLE_MOVES = (
    "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O h3 Nb8 d4 Nbd7 Nbd2 Bb7 "
    "Bc2 Re8 Nf1 Bf8 Ng3 g6 a4 c5 d5 c4 Bg5 h6 Be3 Nc5 Qd2 h5 Bg5 Be7 Ra3 Nfd7"
).split()


def clock_text(seconds):
    """Seconds as the PGN clock format h:mm:ss."""
    seconds = int(round(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def made_up_clock_game():
    """The clock example as PGN text: a TimeControl header and a clock after every move."""
    parts = []
    for ply, san in enumerate(CLOCK_EXAMPLE_MOVES, start=1):
        k = (ply + 1) // 2                       # the side's move number
        left = 180 - 3 * (k - 1) if ply % 2 == 1 else max(3, 180 - 9 * k)
        number = f"{k}. " if ply % 2 == 1 else f"{k}... "
        parts.append(f"{number}{san} {{ [%clk {clock_text(left)}] }}")
    return '[TimeControl "180+0"]\n\n' + " ".join(parts) + " *"


CLOCK_EXAMPLE = made_up_clock_game()
HEADER_LINE_RE = re.compile(r"^\s*\[[^\]\n]*\]\s*$", re.MULTILINE)
TIME_CONTROL_RE = re.compile(r"(\d+)(?:\+(\d+))?")

# Chart labels, in stacking order from the bottom, with the app's colours.
OUTCOMES = [
    ("p_white", "White wins", RESULT_COLOURS["win"]),
    ("p_draw", "Draw", RESULT_COLOURS["draw"]),
    ("p_black", "Black wins", RESULT_COLOURS["loss"]),
]


class QuietGameBuilder(chess.pgn.GameBuilder):
    """
    The normal PGN reader, except that it does not write errors to the log.
    python-chess's own message includes the game's headers (player names),
    so errors are only recorded on the game, where this page checks them.
    """

    def handle_error(self, error):
        self.game.errors.append(error)


def header_rating(value):
    """A header rating as an int, or None if missing, "?" or out of range."""
    value = (value or "").strip()
    if not value.isdigit():
        return None
    rating = int(value)
    return rating if MIN_RATING <= rating <= MAX_RATING else None


def parse_game_text(text):
    """
    Read the first game in pasted text. Returns a dict with the main-line
    moves (chess.Move and SAN), the wanted header values and whether more
    games followed. Raises ValueError with a friendly message otherwise.
    """
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise ValueError("This text is larger than 100 KB. Please paste a single game.")
    stream = io.StringIO(text)
    game = chess.pgn.read_game(stream, Visitor=QuietGameBuilder)
    if game is None:
        raise ValueError("No game was found in the text. Paste a move list or a PGN.")
    if game.board() != chess.Board():
        raise ValueError("Only games from the normal starting position are supported.")

    moves = list(game.mainline_moves())
    if game.errors:
        raise ValueError(
            f"Move {len(moves) + 1} (half-move number) is illegal or could not be "
            "read, so the game cannot be analysed. Please check the moves."
        )
    if not moves:
        raise ValueError("No moves were found in the text. Paste a move list or a PGN.")
    if len(moves) > MAX_PLIES:
        raise ValueError(
            f"This game has {len(moves)} half-moves; the limit is {MAX_PLIES}. "
            "Please paste a shorter game."
        )

    board = chess.Board()
    san_moves = []
    for move in moves:
        san_moves.append(board.san(move))
        board.push(move)

    # Only the two rating headers are read; every other header is ignored.
    headers = game.headers
    return {
        "moves": moves,
        "san": san_moves,
        "white_rating": header_rating(headers.get("WhiteElo")),
        "black_rating": header_rating(headers.get("BlackElo")),
        "more_games": chess.pgn.read_game(stream, Visitor=QuietGameBuilder) is not None,
    }


def game_clocks(text, n_plies):
    """
    Decide once per game whether the clock models can be used. Returns a
    dict: use (True or False), clocks (seconds left after each half-move,
    read with clock_tools.parse_clocks exactly as in training),
    base_seconds, increment_seconds and reason (the sentence shown when the
    clock-free models are used). The clock models need a clock comment on
    every half-move and a TimeControl header like "180" or "180+2".
    """
    out = {"use": False, "clocks": None, "base_seconds": None, "increment_seconds": None}
    movetext = HEADER_LINE_RE.sub(" ", text)
    if not has_clocks(movetext):
        out["reason"] = "No clock times in this game, so the clock-free model is used."
        return out
    clocks = parse_clocks(movetext)
    # Every half-move needs a clock. A different count (more than one game,
    # or side lines in the PGN) also falls back.
    if len(clocks) != n_plies or np.isnan(clocks).any():
        out["reason"] = "Some half-moves have no clock time, so the clock-free model is used."
        return out
    headers = chess.pgn.read_headers(io.StringIO(text))
    match = TIME_CONTROL_RE.fullmatch((headers.get("TimeControl", "") if headers else "").strip())
    if not match:
        out["reason"] = ("The game has clock times but no readable TimeControl header, "
                         "so the clock-free model is used.")
        return out
    out.update(use=True, clocks=clocks, base_seconds=float(match.group(1)),
               increment_seconds=float(match.group(2) or 0), reason="")
    return out


def game_evals(text, n_plies):
    """
    The game's own engine evaluations, if it has them. Returns a dict: use
    (True or False), pawns and mates (one value per half-move, from
    engine_tools.parse_evals exactly as in training). They are used when the
    count matches the moves and at least MIN_EVAL_COVERAGE of the half-moves
    carry an evaluation.
    """
    out = {"use": False, "pawns": None, "mates": None}
    movetext = HEADER_LINE_RE.sub(" ", text)
    if not has_evals(movetext):
        return out
    pawns, mates = parse_evals(movetext)
    if len(pawns) != n_plies:
        return out
    if (~np.isnan(pawns) | ~np.isnan(mates)).mean() < MIN_EVAL_COVERAGE:
        return out
    out.update(use=True, pawns=pawns, mates=mates)
    return out


def engine_models_saved():
    """True if both engine model files are in models/."""
    return all((MODELS_DIR / name).is_file() for name in MODEL_FILES["engine"])


def engine_clock_model_saved():
    """True if the engine-and-clock model file is in models/."""
    return all((MODELS_DIR / name).is_file() for name in MODEL_FILES["engine_clock"] if name)


def move_label(ply, san):
    """'14. Qb3' for a white move, '14... Qe7' for a black move."""
    number = (ply + 1) // 2
    return f"{number}. {san}" if ply % 2 == 1 else f"{number}... {san}"


def finished_game_line(board):
    """The line shown for a finished position, for example "Checkmate: White wins"."""
    if board.is_checkmate():
        winner = "Black" if board.turn == chess.WHITE else "White"
        return f"Checkmate: {winner} wins"
    if board.is_stalemate():
        return "Draw: stalemate"
    return "Draw: insufficient material"


def biggest_swings(curve, san_moves, count=3):
    """
    The plies with the largest change in White's expected score from the
    previous ply, largest first, as (ply, label, side, before, after).
    Plies before the model's range are skipped, and so is the first ply in
    the range, because its "before" value would be outside the range.
    """
    change = curve["expected_score_white"].diff().abs()
    before = curve["before_training"]
    usable = ~before & ~before.shift(1, fill_value=True)
    swings = []
    for ply in change[usable].nlargest(count).index:
        side = "White" if ply % 2 == 1 else "Black"
        swings.append((int(ply), move_label(ply, san_moves[ply - 1]), side,
                       curve["expected_score_white"].iloc[ply - 1],
                       curve["expected_score_white"].iloc[ply]))
    return swings


# The models are loaded the first time a game is analysed, then kept.
@st.cache_resource(show_spinner="Loading the live-game models...")
def get_bundle():
    return load_bundle(models=APP_MODELS)


@st.cache_resource(show_spinner="Loading the clock models...")
def get_clock_bundle():
    return load_bundle(models="clock")


@st.cache_resource(show_spinner="Loading the engine models...")
def get_engine_bundle():
    return load_bundle(models="engine")


@st.cache_resource(show_spinner="Loading the engine-and-clock model...")
def get_engine_clock_bundle():
    return load_bundle(models="engine_clock")


def get_stockfish():
    """(path, name) of the local Stockfish, or (None, None). Looked up once per STOCKFISH_PATH setting."""
    return lookup_stockfish(os.environ.get("STOCKFISH_PATH"))


# Keyed on the STOCKFISH_PATH setting, so changing it (as the tests do) is not
# hidden by an earlier lookup.
@st.cache_resource(show_spinner=False)
def lookup_stockfish(setting):
    path = find_stockfish()
    return path, (stockfish_version(path) if path else None)


# Keyed only on the moves (as UCI text) and the think time.
@st.cache_data(show_spinner=False)
def cached_stockfish_evals(uci_moves, think_time):
    moves = [chess.Move.from_uci(m) for m in uci_moves.split()]
    pawns, mates = stockfish_evals(moves, think_time=think_time, path=get_stockfish()[0])
    return tuple(pawns), tuple(mates)


# Keyed only on the SAN moves and the numbers, never on the pasted text.
@st.cache_data(show_spinner="Working out the win probabilities...")
def cached_curve(moves_text, white_rating, black_rating, clocks=None, base_seconds=None,
                 increment_seconds=None, pawns=None, mates=None):
    clock_info = None if clocks is None else {
        "clocks": list(clocks), "base_seconds": base_seconds, "increment_seconds": increment_seconds}
    if pawns is not None and clocks is not None:
        return predict_curve(moves_text, white_rating, black_rating, bundle=get_engine_clock_bundle(),
                             clock_info=clock_info, eval_info={"pawns": list(pawns), "mates": list(mates)})
    if pawns is not None:
        return predict_curve(moves_text, white_rating, black_rating, bundle=get_engine_bundle(),
                             eval_info={"pawns": list(pawns), "mates": list(mates)})
    if clocks is None:
        return predict_curve(moves_text, white_rating, black_rating, bundle=get_bundle())
    return predict_curve(moves_text, white_rating, black_rating, bundle=get_clock_bundle(),
                         clock_info=clock_info)


def load_example():
    """Button callback: put the example game in the text area."""
    st.session_state[TEXT_KEY] = OPERA_GAME


def load_clock_example():
    """Button callback: put the made-up clock example in the text area."""
    st.session_state[TEXT_KEY] = CLOCK_EXAMPLE


def curve_chart(curve, selected_ply):
    """Stacked area chart of the three outcomes by ply, with a ply marker."""
    long = curve.melt(id_vars="ply", value_vars=[c for c, _, _ in OUTCOMES],
                      var_name="column", value_name="probability")
    names = {column: label for column, label, _ in OUTCOMES}
    long["outcome"] = long["column"].map(names)
    long["order"] = long["column"].map({c: i for i, (c, _, _) in enumerate(OUTCOMES)})
    last_ply = int(curve["ply"].max())
    x_scale = alt.Scale(domain=[0, max(last_ply, 1)], nice=False)

    area = alt.Chart(long).mark_area().encode(
        x=alt.X("ply:Q", title="Ply (half-moves played)", scale=x_scale),
        y=alt.Y("probability:Q", stack="zero", title="Probability",
                scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color(
            "outcome:N", title="Result",
            scale=alt.Scale(domain=[label for _, label, _ in OUTCOMES],
                            range=[colour for _, _, colour in OUTCOMES]),
        ),
        order=alt.Order("order:Q"),
        tooltip=[alt.Tooltip("ply:Q", title="Ply"), alt.Tooltip("outcome:N", title="Result"),
                 alt.Tooltip("probability:Q", title="Probability", format=".0%")],
    )
    layers = [area]

    # Light shading over the plies outside the model's training range: the
    # first few plies (label at the bottom) and plies after 120 (label at
    # the top), so the two labels never sit on top of each other.
    regions = []
    before = curve.loc[curve["before_training"], "ply"]
    if len(before):
        in_range = curve.loc[~curve["before_training"], "ply"]
        end = int(in_range.min()) if len(in_range) else last_ply
        regions.append((0, end, "bottom", 280))
    beyond = curve.loc[curve["beyond_training"], "ply"]
    if len(beyond):
        regions.append((int(beyond.min()) - 1, last_ply, "top", 0))
    for start, end, baseline, y in regions:
        shade = pd.DataFrame({"start": [start], "end": [end]})
        layers.append(alt.Chart(shade).mark_rect(color="#FFFFFF", opacity=0.45).encode(
            x="start:Q", x2="end:Q"))
        layers.append(alt.Chart(shade).mark_text(
            align="left", baseline=baseline, dx=4, dy=4 if y == 0 else -4,
            fontSize=11, color="#1F2933",
        ).encode(x="start:Q", y=alt.value(y),
                 text=alt.value("outside the data the model learned from")))

    layers.append(alt.Chart(pd.DataFrame({"ply": [selected_ply]})).mark_rule(
        color="#1F2933", strokeWidth=2).encode(x="ply:Q"))

    in_range = curve[~curve["before_training"]]
    last = curve.iloc[-1]
    description = (
        "Stacked area chart of the estimated chances of a white win, a draw and "
        f"a black win after each of the {last_ply} half-moves. "
    )
    if len(in_range):
        first = in_range.iloc[0]
        description += (
            f"At ply {int(first['ply'])}, where the model starts: White "
            f"{first['p_white']:.0%}, draw {first['p_draw']:.0%}, Black {first['p_black']:.0%}. "
        )
    description += (
        f"At the end: White {last['p_white']:.0%}, draw {last['p_draw']:.0%}, "
        f"Black {last['p_black']:.0%}. A vertical line marks ply {selected_ply}."
    )
    return alt.layer(*layers).properties(height=280), description


def choose_engine(text, game, tag):
    """
    Decide whether this game gets an engine evaluation, show the checkbox,
    and run Stockfish if needed. Returns a dict: use, pawns, mates, source
    (words for the info line) and note (a caption, or "").
    """
    out = {"use": False, "pawns": None, "mates": None, "source": "", "note": ""}
    if not engine_models_saved():
        return out
    own = game_evals(text, len(game["san"]))
    path, name = get_stockfish()
    if not own["use"] and path is None:
        out["note"] = ("No engine evaluation: the game has no Lichess analysis comments and "
                       "Stockfish is not installed here, so the model without an engine is used.")
        return out
    if not st.checkbox("Use the engine evaluation", value=True, key=f"live_use_engine_{tag}"):
        out["note"] = "The engine evaluation is switched off."
        return out
    if own["use"]:
        out.update(use=True, pawns=own["pawns"], mates=own["mates"],
                   source="the Lichess engine evaluation in the game's comments")
        return out
    n = len(game["moves"])
    with st.spinner(f"Stockfish is looking at each position (about {max(1, round(n * THINK_TIME * 1.3))} s)..."):
        try:
            pawns, mates = cached_stockfish_evals(" ".join(m.uci() for m in game["moves"]), THINK_TIME)
        except Exception as problem:      # the engine is a separate program: never break the page
            out["note"] = f"Stockfish could not be run ({type(problem).__name__}), so the model without an engine is used."
            return out
    out.update(use=True, pawns=np.array(pawns, dtype=float), mates=np.array(mates, dtype=float),
               source=f"a quick {name or 'Stockfish'} evaluation of each position ({THINK_TIME:g} s each)")
    return out


def render():
    """Draw the whole "Move by move" tab."""
    st.header("Move by move")
    st.write(
        "Paste a game to see how the estimated chances of a white win, a draw "
        "and a black win change move by move."
    )

    st.button("Load example game (the Opera Game, 1858)", on_click=load_example,
              key="live_load_example")
    st.caption(
        "This game ends with a famous queen sacrifice and a mating attack. The "
        "model only sees material and simple position features, so it can "
        "underrate White in the middle of the attack, because it does not search "
        "for tactics. With the engine evaluation on (when Stockfish is available), "
        "the engine model sees the attack coming."
    )
    st.button("Example with clock times (made-up clock times)", on_click=load_clock_example,
              key="live_load_clock_example")
    text = st.text_area(
        "Game (a move list or a full PGN)", key=TEXT_KEY, height=150,
        placeholder="1.e4 e5 2.Nf3 Nc6 3.Bb5 a6 ...",
    )
    if not text.strip():
        st.caption("Paste a game above, or load the example game, to begin.")
        return

    try:
        game = parse_game_text(text)
    except ValueError as problem:
        st.error(str(problem))
        return
    if game["more_games"]:
        st.info("The text holds more than one game. Only the first game is used.")

    # --- Ratings ---------------------------------------------------------------
    # The widget keys include a short fingerprint of the text, so the boxes
    # are pre-filled again when a different game is pasted. The fingerprint
    # is a hash, not the text itself.
    tag = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    have_both = game["white_rating"] is not None and game["black_rating"] is not None
    use_ratings = st.checkbox("Use ratings", value=have_both, key=f"live_use_ratings_{tag}")
    left, right = st.columns(2)
    white_rating = left.number_input(
        "White rating", min_value=MIN_RATING, max_value=MAX_RATING, step=10,
        value=game["white_rating"], key=f"live_white_{tag}", disabled=not use_ratings,
    )
    black_rating = right.number_input(
        "Black rating", min_value=MIN_RATING, max_value=MAX_RATING, step=10,
        value=game["black_rating"], key=f"live_black_{tag}", disabled=not use_ratings,
    )
    clock = game_clocks(text, len(game["san"]))
    engine = choose_engine(text, game, tag)
    have_ratings = use_ratings and white_rating is not None and black_rating is not None
    # With an engine evaluation, the clock times are used only by the
    # engine-and-clock model, which needs both ratings.
    both = engine["use"] and clock["use"] and have_ratings and engine_clock_model_saved()
    clock_left_out = engine["use"] and clock["use"] and not both
    if engine["use"] and not both:
        clock["use"] = False
    if have_ratings:
        ratings = (int(white_rating), int(black_rating))
        if both:
            st.info("Using the engine-and-clock model: the position, the two ratings "
                    f"(White {ratings[0]}, Black {ratings[1]}), {engine['source']} "
                    "and the time left on each clock.")
        elif engine["use"]:
            st.info("Using the engine model: the position, the two ratings "
                    f"(White {ratings[0]}, Black {ratings[1]}) and {engine['source']}.")
        elif clock["use"]:
            st.info("Using the clock model: the position, the two ratings "
                    f"(White {ratings[0]}, Black {ratings[1]}) and the time left on each clock.")
        else:
            st.info("Using the ratings model: the position plus the two ratings "
                    f"(White {ratings[0]}, Black {ratings[1]}).")
    else:
        ratings = (None, None)
        reason = "a rating is missing" if use_ratings else "ratings are switched off"
        if engine["use"]:
            st.info(f"Using the position-only engine model, because {reason}. It looks at the "
                    f"board and {engine['source']}.")
        elif clock["use"]:
            st.info(f"Using the position-only clock model, because {reason}. It looks at the "
                    "board and the time left on each clock.")
        else:
            st.info(f"Using the position-only model, because {reason}. It looks at the board only.")
    if engine["note"]:
        st.caption(engine["note"])
    if clock_left_out:
        st.caption("The clock times are not used: the model with both the engine and the clock "
                   "needs both ratings.")
    if not clock["use"] and not engine["use"]:
        st.caption(clock["reason"])

    # --- The curve ------------------------------------------------------------
    try:
        if both:
            curve = cached_curve(" ".join(game["san"]), *ratings, tuple(clock["clocks"]),
                                 clock["base_seconds"], clock["increment_seconds"],
                                 pawns=tuple(engine["pawns"]), mates=tuple(engine["mates"]))
        elif engine["use"]:
            curve = cached_curve(" ".join(game["san"]), *ratings,
                                 pawns=tuple(engine["pawns"]), mates=tuple(engine["mates"]))
        elif clock["use"]:
            curve = cached_curve(" ".join(game["san"]), *ratings, tuple(clock["clocks"]),
                                 clock["base_seconds"], clock["increment_seconds"])
        else:
            curve = cached_curve(" ".join(game["san"]), *ratings)
    except (RuntimeError, OSError, EOFError) as problem:
        st.error(f"The live-game models could not be loaded. {problem}")
        return
    except ValueError as problem:
        st.error(str(problem))
        return

    last_ply = len(game["san"])
    selected = st.slider("Ply (half-moves played)", 0, last_ply, value=last_ply,
                         key=f"live_ply_{tag}")

    chart, description = curve_chart(curve, selected)
    # alt gives screen readers the same summary as the caption.
    st.altair_chart(chart, width="stretch", alt=description)
    st.caption(description)
    if curve["beyond_training"].any():
        first_beyond = int(curve.loc[curve["beyond_training"], "ply"].min())
        st.warning(
            f"From ply {first_beyond} on, the game is longer than any position the "
            "model learned from (shaded in the chart), so treat those estimates "
            "with extra caution."
        )

    # --- The chosen ply ------------------------------------------------------
    row = curve.iloc[selected]
    if selected == 0:
        st.subheader("Starting position")
    else:
        st.subheader(f"After {move_label(selected, game['san'][selected - 1])}")
    board = chess.Board()
    for move in game["moves"][:selected]:
        board.push(move)
    last_move = game["moves"][selected - 1] if selected else None

    # A finished game shows its real result; the first few plies show no
    # estimate; every other ply shows the model's three numbers.
    if pd.notna(row["terminal_result"]):
        st.success(finished_game_line(board))
    elif row["before_training"]:
        start = int(curve.loc[~curve["before_training"], "ply"].min()
                    if (~curve["before_training"]).any() else len(curve))
        st.info(f"No estimate yet: the model starts at move {(start + 1) // 2} (ply {start})")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("White wins", f"{row['p_white']:.0%}")
        col2.metric("Draw", f"{row['p_draw']:.0%}")
        col3.metric("Black wins", f"{row['p_black']:.0%}")

        # What the model leaned on: each feature group set to typical values
        # in turn (see live_explain.py). Not shown after ply 120.
        features = {"ply": selected, **position_features(
            board, white_rating=ratings[0], black_rating=ratings[1])}
        if both:
            features.update(clock_features(clock["clocks"], selected, clock["base_seconds"],
                                           clock["increment_seconds"]))
            features.update(eval_features(engine["pawns"][selected - 1], engine["mates"][selected - 1]))
            leaning = explain_ply(get_engine_clock_bundle(), features, use_ratings=True,
                                  baselines=load_engine_clock_baselines())
        elif engine["use"]:
            features.update(eval_features(engine["pawns"][selected - 1], engine["mates"][selected - 1]))
            leaning = explain_ply(get_engine_bundle(), features, use_ratings=ratings[0] is not None,
                                  baselines=load_engine_baselines())
        elif clock["use"]:
            features.update(clock_features(clock["clocks"], selected, clock["base_seconds"],
                                           clock["increment_seconds"]))
            leaning = explain_ply(get_clock_bundle(), features, use_ratings=ratings[0] is not None,
                                  baselines=load_clock_baselines())
        else:
            leaning = explain_ply(get_bundle(), features, use_ratings=ratings[0] is not None)
        if leaning:
            st.markdown("**What the model is leaning on**")
            st.markdown("\n".join(
                f"- {label}: +{round(abs(change))} point{'' if round(abs(change)) == 1 else 's'} "
                f"for {'White' if change >= 0 else 'Black'}"
                for label, change in leaning))
            if engine["use"]:
                st.caption("This shows what the model leaned on in this position, including "
                           "the engine evaluation. The parts do not add up exactly.")
            else:
                st.caption("This shows what the model leaned on in this position. It is not an "
                           "engine evaluation and the parts do not add up exactly.")
        if engine["use"] and not np.isnan(engine["mates"][selected - 1]):
            mate = int(engine["mates"][selected - 1])
            st.caption(f"Engine: {'White' if mate > 0 else 'Black'} mates in {abs(mate)}.")
        elif engine["use"] and not np.isnan(engine["pawns"][selected - 1]):
            st.caption(f"Engine evaluation: {engine['pawns'][selected - 1]:+.2f} "
                       "(pawns, from White's point of view).")

    # st.image accepts an SVG string in this Streamlit version.
    st.image(chess.svg.board(board, lastmove=last_move, size=380), width=380,
             caption=f"Board after ply {selected}",
             alt=f"Chess board after ply {selected}")

    # --- Biggest swings ------------------------------------------------------
    st.subheader("Biggest swings in the estimate")
    lines = [
        f"- {label} ({side}): White's expected score moved from {before:.0%} to {after:.0%}"
        for _, label, side, before, after in biggest_swings(curve, game["san"])
    ]
    if lines:
        st.markdown("\n".join(lines))
    else:
        st.write("The game is too short to show any swings.")
    st.caption("A swing is not necessarily a mistake: an exchange in progress can "
               "look lopsided until it finishes.")

    with st.expander("How to read this"):
        st.markdown(
            "- These are estimates from simple position features (material, "
            "pieces under attack, mobility, pawn structure and king safety). "
            "On their own these features miss tactics, so when an engine evaluation "
            "is available the page adds it (see below).\n"
            "- The model learned from about 100,000 rated Lichess games from 2021, "
            "mostly bullet and blitz.\n"
            "- When it says 70%, about 70% of similar positions in held-out test "
            "games were won by White (this was checked with a calibration test).\n"
            "- The estimate is less reliable after move 60 (ply 120), because "
            "there is much less data there.\n"
            "- With ratings, the model also uses the rating gap between the players. "
            "It learned Lichess ratings; ratings on other sites, such as Chess.com, "
            "are on a different scale, so treat ratings-model estimates for those "
            "games as rougher.\n"
            "- The model does not use the time control or the clock. Many bullet and "
            "blitz games are decided on the clock rather than on the board, so "
            "estimates for bullet and blitz games are less reliable.\n"
            "- The exception is a game with clock times. If every move has a clock "
            "time and the TimeControl header is readable, the page uses a clock model "
            "trained on the same Lichess games with their clocks. Clock times help "
            "mostly in games decided on time. Without clock times, the page uses the "
            "model without them.\n"
            "- Engine evaluation: if the game has Lichess analysis comments "
            "([%eval]) on its moves, the page uses them; otherwise, if Stockfish is "
            "installed where the app runs, Stockfish looks at each position for a "
            f"moment ({THINK_TIME:g} s). The engine model learned from about 40,000 "
            "analysed Lichess games from 2021 and uses the evaluation alongside the "
            "other features, so it is far less fooled by sacrifices and threats. A "
            "quick Stockfish evaluation is shallower than Lichess's analysis, so "
            "estimates from it are a little rougher.\n"
            "- Engine and clock together: when the game also has clock times and both "
            "ratings are given, the page uses a model trained with the engine "
            "evaluation, the clock times and the ratings together, the most accurate "
            "of the live models. Without ratings, the clock times are left out.\n"
            "- Nothing you paste is stored or shown to anyone else, and player "
            "names in a pasted PGN are ignored."
        )
