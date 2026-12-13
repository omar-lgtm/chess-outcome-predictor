"""
Checks for the "How accurate is it?" tab with Streamlit's AppTest. A missing results
file is tested on a temporary copy of the docs folder.

Run it with:  python -m tests.test_results_page
"""

import shutil
import tempfile
from pathlib import Path

from streamlit.testing.v1 import AppTest

from chess_app import results_page
from chess_app.results_page import SECTIONS

ORIGINAL_DOCS = results_page.RESULTS_DIR


def results_tab(at):
    return [t for t in at.tabs if t.label == "How accurate is it?"][0]


def shown_text(tab):
    kinds = ("header", "subheader", "markdown", "caption", "text")
    return " ".join(str(el.value) for kind in kinds for el in getattr(tab, kind, []))


# Test 1: the tab renders with the real results files and shows all six sections.
at = AppTest.from_file("../app.py", default_timeout=180).run()
assert not at.exception
assert [t.label for t in at.tabs][-1] == "How accurate is it?"
tab = results_tab(at)
headings = [s.value for s in tab.subheader]
for title in SECTIONS.values():
    assert title in headings, title
assert "How well does it work?" in [h.value for h in tab.header]
assert len(tab.dataframe) == 6
assert "not available" not in shown_text(tab)
assert "What this does not show" in headings
# The short summary at the top, with its numbers read from the results files.
assert "**In short**" in shown_text(tab) and "54%" in shown_text(tab) and "64%" in shown_text(tab)
# The clock section: its table (five models, no clock against clock) and its chart.
clock_table = [d.value for d in tab.dataframe if d.value["Model"].str.contains("plus clock").any()]
assert len(clock_table) == 1 and len(clock_table[0]) == 5
assert "Large, with ratings (no clock)" in list(clock_table[0]["Model"])
assert "with and without clock features" in " ".join(str(i.proto) for i in tab.get("image"))
assert "seeing who is short of time" in shown_text(tab)
# The engine section: its table (seven models) and its chart.
engine_table = [d.value for d in tab.dataframe if d.value["Model"].str.contains("plus engine").any()]
assert len(engine_table) == 1 and len(engine_table[0]) == 7
assert "with and without the engine evaluation" in " ".join(str(i.proto) for i in tab.get("image"))
assert any("material and the engine point opposite ways" in m.value for m in tab.markdown)
print("Test 1 passed: the Results tab renders all sections, the clock and engine tables and charts")

# Test 2: a missing results file gives a note, not an error (temporary copy of docs/).
with tempfile.TemporaryDirectory() as folder:
    copy = Path(folder) / "docs"
    shutil.copytree(ORIGINAL_DOCS, copy)
    (copy / "nn_results.csv").unlink()
    results_page.RESULTS_DIR = copy
    try:
        at = AppTest.from_file("../app.py", default_timeout=180).run()
    finally:
        results_page.RESULTS_DIR = ORIGINAL_DOCS
    assert not at.exception and not at.error
    tab = results_tab(at)
    assert "The results file nn_results.csv is not available" in shown_text(tab)
    assert len(tab.dataframe) == 5
    assert all(title in [s.value for s in tab.subheader] for title in SECTIONS.values())
print("Test 2 passed: a missing results file gives a short note and the other tables still show")

# Test 3: the same for the clock results file.
with tempfile.TemporaryDirectory() as folder:
    copy = Path(folder) / "docs"
    shutil.copytree(ORIGINAL_DOCS, copy)
    (copy / "clock_results.csv").unlink()
    results_page.RESULTS_DIR = copy
    try:
        at = AppTest.from_file("../app.py", default_timeout=180).run()
    finally:
        results_page.RESULTS_DIR = ORIGINAL_DOCS
    assert not at.exception and not at.error
    tab = results_tab(at)
    assert "The results file clock_results.csv is not available" in shown_text(tab)
    assert len(tab.dataframe) == 5 and SECTIONS["clock"] in [s.value for s in tab.subheader]
print("Test 3 passed: a missing clock results file gives a short note, not an error")
