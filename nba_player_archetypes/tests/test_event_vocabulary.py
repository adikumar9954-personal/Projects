import pandas as pd
import pytest

from data.event_vocabulary import back_off_rare, context_label, location_cell, nested_labels


def test_rare_combinations_fall_back_to_parent():
    rows = pd.DataFrame({"a": ["x"] * 10, "b": ["common"] * 6 + ["rare1"] * 2 + ["rare2"] * 2})
    words = back_off_rare(nested_labels(rows, ["a", "b"], "does"), 4)
    assert (words[:6] == "does | x | common").all()
    assert (words[6:] == "does | x").all()


def test_hopelessly_rare_words_are_dropped():
    rows = pd.DataFrame({"a": ["x"] * 2})
    assert back_off_rare(nested_labels(rows, ["a"], "does"), 5).isna().all()


def test_result_tags_never_reach_context():
    tags = pd.Series(["fastbreak,defensivegoaltending", "1freethrow,inpenalty", None])
    assert context_label(tags, ("fastbreak", "inpenalty")).tolist() == ["fastbreak", "inpenalty", ""]
    with pytest.raises(ValueError):
        context_label(pd.Series(["brandnewtag"]), ("fastbreak",))


def test_location_mirrors_left_and_right():
    cells = location_cell(pd.Series([220.0, -220.0]), pd.Series([10.0, 10.0]), 8)
    assert cells[0] == cells[1]
