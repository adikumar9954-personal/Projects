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
from models.pair_synergy_model import PlayerEffectsModel, group_possessions
from models.role_overlap import (GAME_GROUPS, OFFENSE, RoleOverlap, estimates_with_covariance, slope_on_prediction)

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


def next_to_game_situation(possessions, player_seasons, shares, known) -> dict:
    """Overlaps comparing only possessions from the same part of the game at the same score."""
    played = possessions.groupby(["gameId", "period"]).cumcount()
    of_period = possessions.groupby(["gameId", "period"]).pts.transform("size")
    detailed = possessions.assign(quarter=possessions.period.clip(upper=5), part_of_quarter=(played / of_period * 4).astype(int))
    lineups = group_possessions(detailed, ("quarter", "part_of_quarter"))
    model = PlayerEffectsModel(lineups, player_seasons)
    situation = lineups.quarter * 100 + lineups.part_of_quarter * 10 + lineups.margin_bin
    factor, _ = model.factorise()
    return _as_lists(*estimates_with_covariance(RoleOverlap(model, shares, known).equations(
        factor, extra_controls=pd.get_dummies(situation, dtype=float).values[:, 1:])))
