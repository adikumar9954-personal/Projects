"""
models/role_overlap.py
======================
Does an offense score less when two of its players fill the same role?

Every player is a mix of four broad roles that adds up to 100%. For two teammates,

    overlap in a role = share of it in one player x share of it in the other,

so two pure shot creators overlap by 1, and a 60% and a 50% shot creator by 0.30. Added up
over the ten pairs of teammates on the floor, this gives four amounts per lineup, one per
role. The model in models/pair_synergy_model.py then says how many points per 100
possessions each amount goes with, after counting what all ten players are worth.

The zero point is a pair from two different roles. Because shares add up to 100%, nothing
can be said about whether a role suits everybody; only about same against different.
Four roles make ten kinds of pair but only six measurable differences: the four overlaps
and two about WHICH different roles meet. Those two are tested once, as `beyond_overlap`.
"""

import numpy as np
import pandas as pd
import scipy.linalg
from scipy.stats import chi2, norm

from data.build_possessions import PARTS, points_in_parts
from models.archetype_blend_pairs import lineup_terms
from models.pair_synergy_model import (POSSESSION_VARIANCE, PairEquations, PlayerEffectsModel, group_possessions)
from models.player_archetypes import LOW_MINUTES, MINIMUM_POSSESSIONS, build_player_seasons

OFFENSE, DEFENSE = 0, 1
GAME_GROUPS = 20                          # for margins of error, and for splitting seasons in half


def list_player_seasons(possessions: pd.DataFrame, player_counts: pd.DataFrame) -> pd.DataFrame:
    """One row per player-season on the floor. Low-minute players share one season effect."""
    seasons = build_player_seasons(possessions, player_counts)[["season", "player_id", "name", "team", "possessions"]]
    return seasons.assign(archetype_id=np.where(seasons.possessions >= MINIMUM_POSSESSIONS, 0, LOW_MINUTES))


def build_player_model(possessions: pd.DataFrame, player_seasons: pd.DataFrame) -> PlayerEffectsModel:
    """Player model whose lineups also carry the average of each part of the points."""
    parts = points_in_parts(possessions)
    lineups = group_possessions(pd.concat([possessions, parts], axis=1).assign(game_group=possessions.gameId % GAME_GROUPS),
                                ("game_group", "offense_team"), tuple(PARTS))
    return PlayerEffectsModel(lineups, player_seasons)


def align_roles(player_seasons: pd.DataFrame, roles: pd.DataFrame):
    """(role shares in the row order of `player_seasons`, who has them). Others get zeros."""
    aligned = roles.reindex(pd.MultiIndex.from_frame(player_seasons[["season", "player_id"]]))
    known = aligned.notna().all(axis=1).values
    return aligned.fillna(0.0).values, known


def playing_time_scale(possessions) -> np.ndarray:
    """Log possessions against the average player on the floor. Under 20 possessions counts as 20."""
    possessions = np.asarray(possessions, dtype=float)
    scale = np.log(np.maximum(possessions, 20))
    return scale - np.average(scale, weights=possessions)


class RoleOverlap:
    """Amounts of overlap per lineup, and what the single players' own mixes must not be blamed for.

    `starting_point` (rows: player-seasons) holds what sets where each player starts before their results are seen,
    normally `playing_time_scale`. Without it everybody starts at the same average, although players with little
    playing time are clearly worse.
    """

    def __init__(self, player_model: PlayerEffectsModel, shares: np.ndarray, known: np.ndarray, starting_point=None):
        self.player_model, self.shares, self.known = player_model, shares, known
        attacking, amounts, pairs = lineup_terms(player_model.lineup_rows[OFFENSE], shares, known)
        defending, defensive_amounts, _ = lineup_terms(player_model.lineup_rows[DEFENSE], shares, known)
        self.pairs = pairs
        same = np.array([a == b for a, b in pairs])
        self.starting_point = np.zeros((len(shares), 0)) if starting_point is None else starting_point.reshape(len(shares), -1)
        on_floor = [self.starting_point[rows].sum(axis=1) for rows in player_model.lineup_rows]
        self.controls = np.column_stack([attacking, on_floor[OFFENSE], defending, on_floor[DEFENSE]])
        self.overlap = amounts[:, same]
        role_count = same.sum()
        # Contrasts among different-role pairs that favour no role over another.
        mixed = [pair for pair in pairs if pair[0] != pair[1]]
        membership = np.array([[role in pair for pair in mixed] for role in range(role_count)], dtype=float)
        self.mixed_pairs, self.mixed_directions = mixed, scipy.linalg.null_space(membership)
        self.beyond_overlap = amounts[:, ~same] @ self.mixed_directions
        self.defensive_overlap = defensive_amounts[:, same]

    def equations(self, factor, outcome=None, lineup_mask=None, terms=None, extra_controls=None) -> PairEquations:
        """Equations for `terms` (the four overlaps by default). `outcome` is a part of the points."""
        model = self.player_model
        if outcome is not None:
            model = model.with_outcome(model.lineups[outcome].values * 100)
        solved = factor, model.solved_target(factor, lineup_mask)
        controls = self.controls if extra_controls is None else np.column_stack([self.controls, extra_controls])
        return PairEquations(model, solved, controls, self.overlap if terms is None else terms, lineup_mask)


def estimates_with_covariance(equations: PairEquations, possession_variance=POSSESSION_VARIANCE):
    """Unshrunken effects of the pair terms and how their errors move together."""
    inverse = equations._inverse(1e-9)
    first = equations.control_count
    return (inverse @ equations.target)[first:], possession_variance * inverse[first:, first:]


def joint_test(effects, covariance) -> float:
    """p-value for 'all of these are zero'."""
    return float(chi2.sf(effects @ np.linalg.solve(covariance, effects), len(effects)))


def effect_table(roles, effects, covariance) -> pd.DataFrame:
    errors = np.sqrt(np.diag(covariance))
    return pd.DataFrame({"role": roles, "effect": effects, "standard_error": errors,
                         "p_value": 2 * norm.sf(np.abs(effects / errors))})


def survives_holm(p_values, level=.05) -> np.ndarray:
    """Holm's correction: which effects stand when all of them are tested together."""
    p_values = np.asarray(p_values)
    order = np.argsort(p_values)
    holds = np.cumprod(p_values[order] <= level / np.arange(len(p_values), 0, -1)).astype(bool)
    result = np.zeros(len(p_values), bool)
    result[order] = holds
    return result


def slope_on_prediction(overlap: RoleOverlap, factor, predicted_effects, lineup_mask=None, outcome=None):
    """Share of a prediction that shows up: 1 = in full, 0 = not at all. Returns (slope, standard error)."""
    prediction = (overlap.overlap @ np.asarray(predicted_effects))[:, None]
    slope, error = overlap.equations(factor, outcome, lineup_mask, prediction).plain_estimates()
    return float(slope[0]), float(error[0])
