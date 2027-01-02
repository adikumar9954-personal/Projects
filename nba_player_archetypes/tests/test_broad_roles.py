import pandas as pd
import pytest

from export_broad_roles import number_of_broad_roles


def _curve(worst_stability):
    return pd.DataFrame({"worst_archetype_stability": worst_stability}, index=pd.Index([2, 3, 4, 5, 6], name="count"))


def test_takes_the_most_roles_that_are_all_stable():
    assert number_of_broad_roles(_curve([1.0, .996, .997, .75, .82]), .95) == 4


def test_a_later_dip_does_not_stop_a_larger_stable_number():
    assert number_of_broad_roles(_curve([1.0, .90, .97, .75, .96]), .95) == 6


def test_no_stable_number_is_an_error():
    with pytest.raises(ValueError):
        number_of_broad_roles(_curve([.5, .5, .5, .5, .5]), .95)
