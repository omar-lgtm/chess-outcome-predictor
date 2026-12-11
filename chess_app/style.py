"""
Colours shared by every tab, and the small win/draw/loss bar.

The words are always shown next to the colours, so nothing depends on
colour alone.
"""

import streamlit as st

PRIMARY_COLOUR = "#2F6F5E"
RESULT_COLOURS = {"win": "#2F6F5E", "draw": "#8A8F98", "loss": "#B5533C"}
# Light tints of the same colours, used behind dark text in the tables.
RESULT_TINTS = {"win": "#D5E2DF", "draw": "#E8E9EA", "loss": "#F0DDD8"}


def outcome_bar(parts):
    """
    Draw one horizontal bar split into coloured parts, with the percentages
    written underneath.

    parts is a list of (label, probability, colour key) from the app's own
    code, for example [("Win", 0.55, "win"), ...]. The HTML is built only
    from these fixed labels and numbers formatted here, never from user text.
    """
    segments = "".join(
        f'<div style="width:{100 * p:.2f}%;background:{RESULT_COLOURS[key]};"></div>'
        for _, p, key in parts
    )
    legend = "&nbsp;&nbsp;&nbsp;".join(
        f'<span style="display:inline-block;width:0.7em;height:0.7em;'
        f'background:{RESULT_COLOURS[key]};border-radius:2px;margin-right:0.3em;"></span>'
        f"{label} {p:.1%}"
        for label, p, key in parts
    )
    summary = ", ".join(f"{label} {p:.1%}" for label, p, _ in parts)
    st.markdown(
        f'<div role="img" aria-label="{summary}" style="display:flex;height:1.1rem;'
        f'border-radius:4px;overflow:hidden;margin:0.25rem 0 0.4rem 0;">{segments}</div>'
        f'<div style="font-size:0.9rem;">{legend}</div>',
        unsafe_allow_html=True,
    )
