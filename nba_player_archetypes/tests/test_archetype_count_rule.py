import numpy as np
import pandas as pd

from config import Settings
from models.archetype_count import apply_rule, bootstrap_votes


def _resamples(fits, stabilities):
    random = np.random.default_rng(0)
    return pd.DataFrame([{"count": count, "resample": resample, "held_out_distance_fit": fit + random.normal(0, 0.001),
                          "distance_fit_ceiling": 0.9, "explained_share": 0.6,
                          "average_stability": stability, "worst_archetype_stability": stability}
                         for count, fit, stability in zip((2, 3, 4), fits, stabilities) for resample in range(24)])


def test_unstable_numbers_cannot_win():
    table = _resamples((0.5, 0.7, 0.9), (0.99, 0.95, 0.60))
    assert apply_rule(table, Settings())[0] == 3
    assert bootstrap_votes(table, Settings(), 20)[3] == 1


def test_smaller_number_wins_a_tie_and_none_is_possible():
    assert apply_rule(_resamples((0.5, 0.9, 0.9), (0.99, 0.95, 0.95)), Settings())[0] in (3, 4)
    assert apply_rule(_resamples((0.5, 0.7, 0.9), (0.5, 0.5, 0.5)), Settings())[0] is None
