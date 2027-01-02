"""
models/role_overlap_checks.py
=============================
Could something other than two players filling the same role explain the overlap?

  * margins_from_left_out_games   are the margins of error honest?
  * effects_by_season             is it there every season?
  * share_seen_in_unseen_seasons  does it predict a season it was not learned on?
  * with_roles_from_other_seasons might roles reflect this season's teammates?
  * next_to_talent                do good players simply not add up, whatever their role?
  * next_to_game_situation        do stars just share the floor late in close games?
"""

import numpy as np
import pandas as pd
import scipy.linalg

from data.build_possessions import PARTS
from models.archetype_blend_pairs import blends_from_other_seasons
from models.pair_synergy_model import CONTROL_PENALTY, PLAYER_EFFECT_SDS, POSSESSION_VARIANCE, PlayerEffectsModel, group_possessions
from models.role_overlap import (GAME_GROUPS, OFFENSE, RoleOverlap, estimates_with_covariance, playing_time_scale,
                                 slope_on_prediction)

OUTCOMES = ("points", *PARTS)


def _as_lists(effects, covariance):
    return {"effects": effects.tolist(), "standard_errors": np.sqrt(np.diag(covariance)).tolist()}


def effects_without_game_group(overlap: RoleOverlap, group: int) -> np.ndarray:
    """Outcomes x roles, estimated without one twentieth of the games."""
    kept = overlap.player_model.lineups.game_group.values != group
    factor, _ = overlap.player_model.factorise(kept)
    return np.array([estimates_with_covariance(overlap.equations(factor, None if name == "points" else name, kept))[0]
                     for name in OUTCOMES])


def margins_from_left_out_games(left_out: np.ndarray) -> np.ndarray:
    """Standard errors (outcomes x roles) from the runs that each left out some games."""
    groups = len(left_out)
    return np.sqrt((groups - 1) / groups * ((left_out - left_out.mean(axis=0)) ** 2).sum(axis=0))


def effects_by_season(overlap: RoleOverlap, seasons) -> dict:
    result = {}
    for season in seasons:
        chosen = overlap.player_model.lineups.season.values == season
        factor, _ = overlap.player_model.factorise(chosen)
        result[str(season)] = _as_lists(*estimates_with_covariance(overlap.equations(factor, lineup_mask=chosen)))
    return result


def share_seen_in_unseen_seasons(overlap: RoleOverlap, seasons) -> dict:
    """Learn on all seasons but one, then see how much of the prediction shows up in that one."""
    rows = []
    for season in seasons:
        unseen = overlap.player_model.lineups.season.values == season
        factor, _ = overlap.player_model.factorise(~unseen)
        learned, _ = estimates_with_covariance(overlap.equations(factor, lineup_mask=~unseen))
        factor, _ = overlap.player_model.factorise(unseen)
        rows.append(slope_on_prediction(overlap, factor, learned, unseen))
    slopes, errors = np.array(rows).T
    weights = errors ** -2.0
    return {"by_season": [{"season": int(s), "share": float(a), "standard_error": float(e)} for s, a, e in zip(seasons, slopes, errors)],
            "share": float((slopes * weights).sum() / weights.sum()), "standard_error": float(weights.sum() ** -.5)}


def with_roles_from_other_seasons(overlap: RoleOverlap, player_seasons, shares, known) -> dict:
    """Each player's roles come only from his other seasons, so this season's teammates cannot shape them."""
    model = overlap.player_model
    other, has_other = blends_from_other_seasons(player_seasons, pd.DataFrame(shares), known)
    chosen = has_other[model.lineup_rows].all(axis=(0, 2))
    factor, _ = model.factorise(chosen)
    result = _as_lists(*estimates_with_covariance(
        RoleOverlap(model, other.values, has_other).equations(factor, lineup_mask=chosen)))
    return {**result, "share_of_possessions": float(model.possessions[chosen].sum() / model.possessions.sum())}


def own_offensive_values(player_model: PlayerEffectsModel, lineup_mask) -> np.ndarray:
    """What each player-season adds on offense, from some of the games."""
    factor, target = player_model.factorise(lineup_mask)
    effects = scipy.linalg.solve_triangular(factor, target, lower=True, trans="T", check_finite=False)
    career, season = player_model.effect_groups[:2]
    career_ids, season_ids = player_model.effect_ids
    return effects[career][career_ids] + effects[season][season_ids]


def creator_overlap_alone(overlap: RoleOverlap, factor) -> list:
    """[points per 100, standard error] with only the shot-creator overlap in the model."""
    effect, covariance = estimates_with_covariance(overlap.equations(factor, terms=overlap.overlap[:, [0]]))
    return [float(effect[0]), float(covariance[0, 0] ** .5)]


def on_floor(player_model: PlayerEffectsModel, values) -> np.ndarray:
    """Sum of a value per player-season over the five on offense and the five on defense."""
    return np.column_stack([values[rows].sum(axis=1) for rows in player_model.lineup_rows])


def playing_time_in_other_seasons(player_seasons) -> np.ndarray:
    """Average possessions in a player's other seasons, which this season's results cannot shape, and who has none."""
    by_player = player_seasons.groupby("player_id").possessions
    seasons = by_player.transform("size").values
    average = (by_player.transform("sum") - player_seasons.possessions).values / np.maximum(seasons - 1, 1)
    scale = np.where(seasons > 1, playing_time_scale(average), 0.0)
    return np.column_stack([scale, seasons == 1])


def gain_on_unseen_games(overlap: RoleOverlap, original_sds, revised_sds) -> float:
    """Log-likelihood gained on the other half of the games when players start from their playing time in the half
    that was learned from, not from league average. Each half is predicted from the other."""
    model, league_average = overlap.player_model, RoleOverlap(overlap.player_model, overlap.shares, overlap.known)
    halves, gain = model.lineups.game_group.values % 2, 0.0
    for half in (0, 1):
        learned = halves == half
        design, possessions, points = model.select(learned)
        unseen_design, unseen_possessions, unseen_points = model.select(~learned)
        played = sum(np.bincount(rows[learned].ravel(), np.repeat(possessions, 5), len(model.player_seasons)) for rows in model.lineup_rows)
        terms = np.column_stack([league_average.controls, league_average.overlap])
        for sign, sds, columns in ((-1, original_sds, terms), (1, revised_sds, np.column_stack([terms, on_floor(model, playing_time_scale(played))]))):
            model.player_effect_sds = sds
            factor, target = model.factorise(learned)
            known, weighted = columns[learned], columns[learned] * possessions[:, None]
            shared = scipy.linalg.solve_triangular(factor, design.T @ weighted, lower=True, check_finite=False)
            matrix = known.T @ weighted - shared.T @ shared + CONTROL_PENALTY * np.eye(known.shape[1])
            effects = np.linalg.solve(matrix, weighted.T @ points - shared.T @ target)
            players = scipy.linalg.solve_triangular(factor, target - shared @ effects, lower=True, trans="T", check_finite=False)
            missed = unseen_points - unseen_design @ players - columns[~learned] @ effects
            gain -= sign * (unseen_possessions @ missed ** 2) / (2 * POSSESSION_VARIANCE)
    model.player_effect_sds = revised_sds
    return float(gain)


def next_to_talent(overlap: RoleOverlap, factor) -> dict:
    """Overlaps when the product of the two players' own values is in the model as well.
    Values come from the other half of the games, so a hot game cannot sit on both sides."""
    model = overlap.player_model
    half = model.lineups.game_group.values % 2
    rows = model.lineup_rows[OFFENSE]
    values = np.zeros(rows.shape)
    for which in (0, 1):
        values[half == which] = own_offensive_values(model, half != which)[rows[half == which]]
    total, squares = values.sum(axis=1), (values ** 2).sum(axis=1)
    products = (total ** 2 - squares) / 2
    effects, covariance = estimates_with_covariance(overlap.equations(
        factor, terms=np.column_stack([overlap.overlap, products]), extra_controls=np.column_stack([total, squares])))
    result = _as_lists(effects[:-1], covariance[:-1, :-1])
    return {**result, "value_times_value": float(effects[-1]), "value_times_value_error": float(covariance[-1, -1] ** .5)}


def next_to_game_situation(possessions, player_seasons, shares, known, starting_point=None, player_effect_sds=PLAYER_EFFECT_SDS) -> dict:
    """Overlaps comparing only possessions from the same part of the game at the same score."""
    played = possessions.groupby(["gameId", "period"]).cumcount()
    of_period = possessions.groupby(["gameId", "period"]).pts.transform("size")
    detailed = possessions.assign(quarter=possessions.period.clip(upper=5), part_of_quarter=(played / of_period * 4).astype(int))
    lineups = group_possessions(detailed, ("quarter", "part_of_quarter"))
    model = PlayerEffectsModel(lineups, player_seasons)
    model.player_effect_sds = player_effect_sds
    situation = lineups.quarter * 100 + lineups.part_of_quarter * 10 + lineups.margin_bin
    factor, _ = model.factorise()
    return _as_lists(*estimates_with_covariance(RoleOverlap(model, shares, known, starting_point).equations(
        factor, extra_controls=pd.get_dummies(situation, dtype=float).values[:, 1:])))
