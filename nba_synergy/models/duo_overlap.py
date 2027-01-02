"""
models/duo_overlap.py
=====================
Predicted on-ball overlap for named duos, and a check of whether anything
beyond the skill pattern repeats for individual duos.

Only overlap is reported: it is the one pairing effect that is large and
well measured. Positive "fits" were all small and mostly low-minute duos.
"""

import numpy as np
import pandas as pd
import scipy.linalg

from models.pair_synergy_model import FIRST_OF_PAIR, SECOND_OF_PAIR
from models.player_skills import OFFENSIVE_SKILL_GROUPS

MINIMUM_DUO_POSSESSIONS = 500


def unexplained_points(player_model, terms, coefficients, lineup_mask):
    """Points per 100 left after player effects and the skill pattern."""
    factor, _ = player_model.factorise(lineup_mask)
    design, possessions, points = player_model.select(lineup_mask)
    points_after_skills = points - terms[lineup_mask] @ coefficients
    player_effects = scipy.linalg.cho_solve((factor, True), design.T @ (possessions * points_after_skills),
                                            check_finite=False)
    return points_after_skills - design @ player_effects


def average_by_duo(player_model, values, lineup_mask) -> pd.DataFrame:
    """Possession-weighted mean of `values` for each same-season offensive duo."""
    lineup, possessions = player_model.lineup_rows[0][lineup_mask], player_model.possessions[lineup_mask]
    first, second = lineup[:, FIRST_OF_PAIR], lineup[:, SECOND_OF_PAIR]
    duos = pd.DataFrame({"first_row": np.minimum(first, second).ravel(),
                         "second_row": np.maximum(first, second).ravel(),
                         "possessions": np.repeat(possessions, 10),
                         "average": np.repeat(possessions * values, 10)})
    duos = duos.groupby(["first_row", "second_row"]).sum()
    duos["average"] /= duos.possessions
    return duos


def agreement_between_halves(odd_games, even_games, minimum_possessions):
    """(correlation between halves, implied true SD of duo effects)."""
    both = odd_games.join(even_games, lsuffix="_odd", rsuffix="_even", how="inner")
    both = both[(both.possessions_odd >= minimum_possessions) & (both.possessions_even >= minimum_possessions)]
    covariance = np.cov(both.average_odd, both.average_even,
                        aweights=np.sqrt(both.possessions_odd * both.possessions_even))
    return (covariance[0, 1] / np.sqrt(covariance[0, 0] * covariance[1, 1]),
            np.sqrt(max(covariance[0, 1], 0)))


def on_ball_score(skill_scores: pd.DataFrame) -> pd.Series:
    """Average of a player's four on-ball skills, 0 to 1."""
    return skill_scores[OFFENSIVE_SKILL_GROUPS["On-ball creation"]].mean(axis=1)


def add_predicted_overlap(duos: pd.DataFrame, overlap_effect: float) -> pd.DataFrame:
    """overlap_effect: points per 100 when both players have an on-ball score of 1.

    predicted_overlap is 0 when either player has no on-ball skills.
    predicted_season_points scales it by how much the duo has played.
    """
    duos = duos[duos.shared_offensive_possessions >= MINIMUM_DUO_POSSESSIONS].copy()
    duos["predicted_overlap"] = overlap_effect * duos.on_ball_score_a * duos.on_ball_score_b
    duos["predicted_season_points"] = duos.predicted_overlap * duos.shared_offensive_possessions / 100
    return duos.sort_values("predicted_overlap")
