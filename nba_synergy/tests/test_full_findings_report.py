"""The one-page report must match the saved result files."""
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from output.full_findings_report import REPORTS, plus, with_margin


def test_numbers_are_written_with_a_sign_and_zero_without_one():
    assert [plus(1.26), plus(-1.26), plus(-.04)] == ["+1.3", "\u22121.3", "0.0"]
    assert with_margin(-4, 1) == "\u22124.0 \u00b1 2.0"


def test_page_matches_the_saved_results():
    page = (REPORTS / "full_findings_report.html").read_text()
    assert not re.search(r"\[\[\w+\]\]|__DATA__", page)
    data = json.JSONDecoder().raw_decode(page[page.index("const data=") + len("const data="):])[0]
    duos = pd.read_csv(REPORTS / "duo_ratings.csv").query("minutes_together >= 750")
    assert [d[5] for d in data["duos"]] == duos.combined_rating.round(3).tolist()
    tested = json.loads((REPORTS / "role_overlap_clean_test.json").read_text())["roles"]
    assert [(t[1], t[3]) for t in data["test"]] == [(r["predicted"], r["found"]) for r in tested]
