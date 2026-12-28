"""
models/archetype_blend_pairs.py
===============================
Pair terms built from the unsupervised archetypes, where every player is a
blend (say 60% one archetype and 40% another) instead of a single label.

For two teammates, the amount of the combination (a, b) is
    share of a in one player x share of b in the other, both ways round,
summed over the ten teammate pairs of a lineup.

Because every blend adds up to 100%, "archetype a pairs badly with everyone"
cannot be told apart from "archetype a is worth less". Only RELATIVE effects
can be measured: is this combination better or worse than these two
archetypes' usual combinations? Effects are therefore centred, so that each
archetype's effects average zero over the teammates it actually plays with.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg

from models.pair_synergy_model import (POSSESSION_VARIANCE, PairEquations, PlayerEffectsModel)
from models.player_skills import (_teammate_products, shuffle_skills_between_players,
                                  skills_from_other_seasons)

ARCHETYPE_REPORTS = Path(__file__).resolve().parents[2] / "nba_player_archetypes" / "reports"
SIDES = ("offense", "defense")
FIRST_NAME_COLUMN = 4                     # season, player_id, full_name, possessions, then the archetypes


def load_blends(player_seasons: pd.DataFrame, path=ARCHETYPE_REPORTS / "player_archetype_blends.csv"):
    """Blends in the row order of `player_seasons`, and whether each is well measured.

    Players with too few possessions for a dependable blend get zeros and are
    counted separately as "not measured".
    """
    table = pd.read_csv(path)
    names = [column for column in table.columns[FIRST_NAME_COLUMN:]
             if column not in ("blend_uncertainty", "used_to_find_archetypes")]
    table["season"] = table.season.str[:4].astype(int)
    table = table.set_index(["season", "player_id"])
    aligned = table.reindex(pd.MultiIndex.from_frame(player_seasons[["season", "player_id"]]))
    measured = aligned.used_to_find_archetypes.eq(True).values
    return pd.DataFrame(np.where(measured[:, None], aligned[names].values.astype(float), 0.0), columns=names), measured


def _eligible(player_seasons, measured):
    """The skill helpers judge eligibility by possessions; judge it by `measured` here."""
    return player_seasons[["season", "player_id"]].assign(possessions=np.where(measured, np.inf, 0.0))


def blends_from_other_seasons(player_seasons, blends, measured):
    """Each player's average blend over every season but this one, and who has one."""
    other = skills_from_other_seasons(_eligible(player_seasons, measured), blends)
    known = other.notna().all(axis=1).values
    return other.fillna(0.0), known


def shuffle_blends(player_seasons, blends, measured, rng):
    """Give every player another player's whole career of blends."""
    return shuffle_skills_between_players(_eligible(player_seasons, measured), blends, rng)


def lineup_terms(lineup_rows, blends: np.ndarray, measured: np.ndarray):
    """(controls, amounts of each combination, archetype index pairs) for one side."""
    controls, amounts, pairs = _teammate_products(blends[lineup_rows])
    not_measured = (~measured[lineup_rows]).sum(axis=1)[:, None]
    return np.column_stack([controls, not_measured]), amounts, pairs


def usual_amounts(amounts, possessions):
    """Average amount of each combination on the floor."""
    return possessions @ amounts / possessions.sum()


def centred_directions(average_amounts, pairs):
    """Orthonormal directions of pair effects in which every archetype's effects
    average zero over the teammates it plays with (45 combinations, 36 directions)."""
    count = max(b for _, b in pairs) + 1
    constraints = np.zeros((count, len(pairs)))
    for column, (a, b) in enumerate(pairs):
        constraints[a, column] += average_amounts[column]
        constraints[b, column] += average_amounts[column]      # twice for a == b: both players hold it
    return scipy.linalg.null_space(constraints)


def centre_effects(effects, average_amounts, pairs):
    """Re-express effects on all combinations as centred ones with the same meaning."""
    directions = centred_directions(average_amounts, pairs)
    count = max(b for _, b in pairs) + 1
    # Adding a constant per archetype to all its combinations changes nothing measurable.
    unmeasurable = np.zeros((len(pairs), count))
    for row, (a, b) in enumerate(pairs):
        unmeasurable[row, a] += 1
        unmeasurable[row, b] += 1
    solution = np.linalg.solve(np.column_stack([directions, unmeasurable]), effects)
    return directions @ solution[:directions.shape[1]]


class BlendSynergy:
    """Archetype pair effects for offense and defense, estimated together.

    Effects are points per 100 possessions between two pure examples; positive
    is always good for the duo's own team.
    """

    def __init__(self, player_model: PlayerEffectsModel, blends, measured, average_amounts=None, extra_controls=None):
        blends = np.asarray(blends)
        self.player_model = player_model
        sides = [lineup_terms(player_model.lineup_rows[side], blends, measured) for side in (0, 1)]
        self.pairs = sides[0][2]
        self.controls = np.column_stack([side[0] for side in sides] + ([] if extra_controls is None else [extra_controls]))
        self.average_amounts = average_amounts if average_amounts is not None else [
            usual_amounts(side[1], player_model.possessions) for side in sides]
        self.directions = [centred_directions(average, self.pairs) for average in self.average_amounts]
        self.terms = np.column_stack([sides[0][1] @ self.directions[0], -sides[1][1] @ self.directions[1]])
        split = self.directions[0].shape[1]
        self.columns = {"offense": np.arange(split), "defense": np.arange(split, self.terms.shape[1])}

    def equations(self, factorised_players, lineup_mask=None) -> PairEquations:
        return PairEquations(self.player_model, factorised_players, self.controls, self.terms, lineup_mask)

    def effects(self, equations: PairEquations, pair_effect_sd=None) -> pd.DataFrame:
        """One row per side and combination. Without `pair_effect_sd`, no shrinkage."""
        return pd.concat([rows for rows, _ in self._effects_with_covariance(equations, pair_effect_sd)], ignore_index=True)

    def offense_covariance(self, equations: PairEquations, pair_effect_sd) -> np.ndarray:
        """How the errors of the shrunken offensive effects move together; needed for duo uncertainty."""
        return self._effects_with_covariance(equations, pair_effect_sd)[0][1]

    def _effects_with_covariance(self, equations, pair_effect_sd):
        penalty = 1e-9 if pair_effect_sd is None else POSSESSION_VARIANCE / pair_effect_sd ** 2
        inverse = equations._inverse(penalty)
        first = equations.control_count
        solution = (inverse @ equations.target)[first:]
        covariance = POSSESSION_VARIANCE * inverse[first:, first:]
        results = []
        for side, directions in zip(SIDES, self.directions):
            columns = self.columns[side]
            spread = directions @ covariance[np.ix_(columns, columns)] @ directions.T
            results.append((pd.DataFrame({"side": side, "first": [a for a, _ in self.pairs], "second": [b for _, b in self.pairs],
                                      "effect": directions @ solution[columns], "standard_error": np.sqrt(np.diag(spread))}), spread))
        return results


def false_discovery_threshold(p_values, rate=.10):
    """Benjamini-Hochberg: which tests survive when the expected share of false ones is `rate`."""
    p_values = np.asarray(p_values)
    order = np.argsort(p_values)
    passing = np.nonzero(p_values[order] <= rate * np.arange(1, len(order) + 1) / len(order))[0]
    survives = np.zeros(len(order), bool)
    if len(passing):
        survives[order[:passing[-1] + 1]] = True
    return survives


def effect_matrix(effects: pd.DataFrame, side: str, archetype_count: int, column="effect") -> np.ndarray:
    """Symmetric archetype x archetype table of one side's effects."""
    rows = effects[effects.side == side]
    matrix = np.zeros((archetype_count, archetype_count))
    matrix[rows["first"], rows["second"]] = matrix[rows["second"], rows["first"]] = rows[column]
    return matrix


def duo_amounts(first_blends, second_blends, pairs):
    """How much of each combination every duo has: duos x combinations."""
    return np.column_stack([first_blends[:, a] * second_blends[:, b]
                            + (first_blends[:, b] * second_blends[:, a] if a != b else 0) for a, b in pairs])


def add_duo_uncertainty(duos, first_blends, second_blends, covariance):
    """Standard error of each prediction, and whether its 95% range excludes zero."""
    pairs = list(zip(*np.triu_indices(first_blends.shape[1])))
    amounts = duo_amounts(first_blends, second_blends, pairs)
    uncertainty = np.sqrt(np.einsum("nk,kl,nl->n", amounts, covariance, amounts))
    return duos.assign(uncertainty=uncertainty, clearly_not_zero=np.abs(duos.predicted_points_per_100) > 1.96 * uncertainty)


def predict_duos(first_blends, second_blends, matrix):
    """Points per 100 possessions predicted for each duo: every combination of the
    two blends, weighted by how much of it the duo has."""
    return np.einsum("na,ab,nb->n", first_blends, matrix, second_blends)
