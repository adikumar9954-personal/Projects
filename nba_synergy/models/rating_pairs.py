"""
models/rating_pairs.py
======================
Does an archetype gain more beside a teammate who shoots or defends better?

Adds the results ratings to the archetype pair model. Four patterns, each per
100 possessions and for a teammate one typical step better than average:
    archetype + teammate's rating   (offense: four shooting ratings; defense: one)
    rating + teammate's rating      (the same)

A rating is the player's three-year rating as of the season BEFORE. This year's
makes are part of this year's points, so using them would "find" synergy that is
only the result.

Archetype pairs, every player's own value, the amount of each rating on the
floor, and one player holding both sides himself are all controlled for.
Because blends add up to 100%, archetype + rating effects are relative: does
this archetype gain more than the others do? They average zero over archetypes.
"""
import json

import numpy as np
import pandas as pd
import scipy.linalg

from models.archetype_blend_pairs import ARCHETYPE_REPORTS, BlendSynergy
from models.pair_synergy_model import POSSESSION_VARIANCE, PairEquations
from models.player_skills import _teammate_products, shuffle_skills_between_players

RATINGS_BY_SIDE = {"offense": ["Free throws", "Finishing at the rim", "Other two-point shooting", "Three-point shooting"],
                   "defense": ["Defending two-point shots"]}
RATINGS = [name for names in RATINGS_BY_SIDE.values() for name in names]
WITH_ARCHETYPE, WITH_RATING = "archetype + teammate's rating", "rating + teammate's rating"
SEASONS_COVERED = 3                      # must match results_ratings.py in nba_player_archetypes
PATTERNS = [(side, kind) for side in RATINGS_BY_SIDE for kind in (WITH_ARCHETYPE, WITH_RATING)]


def load_results(reports=ARCHETYPE_REPORTS):
    """(makes above expected and attempts per player-season, attempts at which half is believed)."""
    checks = json.loads((reports / "results_ratings_checks.json").read_text())["checks"]
    return (pd.read_csv(reports / "player_results_by_season.csv"),
            {name: checks[name]["half_believed_at_attempts"] for name in RATINGS})


def ratings_before_season(player_seasons, results, half_believed_at, also_without=None):
    """(three-year rating as of the season before, whether the player had one).

    `also_without` removes one more season, so that a test on that season learns
    from ratings that know nothing about it. Unknown players count as average.
    """
    if also_without is not None:
        results = results[results.season != also_without]
    columns = list(results.columns[2:])
    totals = np.zeros((len(player_seasons), len(columns)))
    known = np.zeros(len(player_seasons), bool)
    by_key = results.set_index(["season", "player_id"])[columns]
    for years_ago in range(1, SEASONS_COVERED + 1):
        rows = by_key.index.get_indexer(pd.MultiIndex.from_arrays([player_seasons.season - years_ago, player_seasons.player_id]))
        found = rows >= 0
        totals[found] += by_key.values[rows[found]]
        known |= found
    before = pd.DataFrame(totals, columns=columns)
    ratings = np.column_stack([before[f"{name}: makes above expected"]
                               / (before[f"{name}: attempts"] + half_believed_at[name]) for name in RATINGS])
    return np.where(known[:, None], ratings, 0.0), known


def typical_step(ratings, known, possessions):
    """Typical distance from average of each rating, weighted by playing time."""
    return np.sqrt(np.average(ratings[known] ** 2, weights=possessions[known], axis=0))


def shuffle_ratings(player_seasons, ratings, known, rng):
    """Give every player another player's ratings; blends stay where they are."""
    eligible = player_seasons[["season", "player_id"]].assign(possessions=np.where(known, np.inf, 0.0))
    return shuffle_skills_between_players(eligible, ratings, rng)


def rating_terms(lineup_blends, lineup_ratings, lineup_known):
    """One side of the floor: (controls, archetype x rating amounts, rating x rating amounts, rating pairs).

    Amounts are lineups x archetypes x ratings: share of the archetype in one
    player times the rating of another, over all ordered pairs of teammates.
    """
    same_player = np.einsum("lpa,lpr->lar", lineup_blends, lineup_ratings)
    amounts = lineup_blends.sum(axis=1)[:, :, None] * lineup_ratings.sum(axis=1)[:, None, :] - same_player
    own, rating_amounts, pairs = _teammate_products(lineup_ratings)
    controls = np.column_stack([own, same_player.reshape(len(same_player), -1), (~lineup_known).sum(axis=1)])
    return controls, amounts, rating_amounts, pairs


class RatingSynergy:
    """Rating pair terms laid out for the model, and how to read them back as combinations."""

    def __init__(self, player_model, blends, ratings, known):
        blends = np.asarray(blends)
        self.archetype_count = blends.shape[1]
        controls, terms, self.columns, self.directions, self.combinations, start = [], [], {}, {}, {}, 0
        for side_index, (side, names) in enumerate(RATINGS_BY_SIDE.items()):
            rows, sign = player_model.lineup_rows[side_index], (1, -1)[side_index]
            positions = [RATINGS.index(name) for name in names]
            lineup_blends = blends[rows]
            side_controls, amounts, rating_amounts, pairs = rating_terms(lineup_blends, ratings[rows][:, :, positions], known[rows])
            controls.append(side_controls)
            on_floor = player_model.possessions @ lineup_blends.sum(axis=1)
            centred = scipy.linalg.null_space((on_floor / on_floor.sum())[None])
            blocks = {WITH_ARCHETYPE: (np.concatenate([amounts[:, :, r] @ centred for r in range(len(names))], axis=1),
                                       scipy.linalg.block_diag(*[centred] * len(names)),
                                       [(archetype, name) for name in names for archetype in range(self.archetype_count)]),
                      WITH_RATING: (rating_amounts, np.eye(len(pairs)), [(names[a], names[b]) for a, b in pairs])}
            for kind, (block, directions, combinations) in blocks.items():
                terms.append(sign * block)
                self.columns[side, kind] = np.arange(start, start + block.shape[1])
                self.directions[side, kind], self.combinations[side, kind] = directions, combinations
                start += block.shape[1]
        self.controls, self.terms = np.column_stack(controls), np.column_stack(terms)

    def predicted(self, pattern, learned):
        return self.terms[:, self.columns[pattern]] @ learned


class ArchetypePart:
    """The part of the equations without ratings, prepared once and reused by every shuffle."""

    def __init__(self, player_model, factorised_players, archetypes: BlendSynergy, lineup_mask=None):
        self.player_model, self.factor, self.mask = player_model, factorised_players, lineup_mask
        terms = np.column_stack([archetypes.controls, archetypes.terms])
        self.weighted, self.overlap = self._prepare(terms if lineup_mask is None else terms[lineup_mask])
        self.matrix = self.weighted.T @ (terms if lineup_mask is None else terms[lineup_mask]) - self.overlap.T @ self.overlap
        self.target = self._target(self.weighted, self.overlap)

    def _prepare(self, terms):
        design, possessions, _ = self.player_model.select(self.mask)
        weighted = terms * possessions[:, None]
        return weighted, scipy.linalg.solve_triangular(self.factor[0], design.T @ weighted, lower=True, check_finite=False)

    def _target(self, weighted, overlap):
        return weighted.T @ self.player_model.select(self.mask)[2] - overlap.T @ self.factor[1]

    def add(self, controls, terms) -> PairEquations:
        """Equations with everything already here, and `controls`, as controls."""
        new = np.column_stack([controls, terms])
        new = new if self.mask is None else new[self.mask]
        weighted, overlap = self._prepare(new)
        between = self.weighted.T @ new - self.overlap.T @ overlap
        equations = object.__new__(PairEquations)
        equations.matrix = np.block([[self.matrix, between], [between.T, weighted.T @ new - overlap.T @ overlap]])
        equations.target = np.r_[self.target, self._target(weighted, overlap)]
        equations.control_count = len(self.target) + controls.shape[1]
        return equations


def one_pattern(equations: PairEquations, columns) -> PairEquations:
    """The same equations with only `columns` as the pattern; the other patterns become controls."""
    n = equations.control_count
    others = np.setdiff1d(np.arange(len(equations.target) - n), columns)
    order = np.r_[np.arange(n), n + others, n + np.asarray(columns)]
    result = object.__new__(PairEquations)
    result.matrix, result.target = equations.matrix[np.ix_(order, order)], equations.target[order]
    result.control_count = n + len(others)
    return result


def combination_effects(synergy: RatingSynergy, equations: PairEquations, pair_effect_sds=None) -> pd.DataFrame:
    """Effect and standard error of every combination; shrunken when sizes are given."""
    tables = []
    for pattern in PATTERNS:
        alone = one_pattern(equations, synergy.columns[pattern])
        inverse = alone._inverse(1e-9 if pair_effect_sds is None else POSSESSION_VARIANCE / pair_effect_sds[pattern] ** 2)
        n, directions = alone.control_count, synergy.directions[pattern]
        spread = POSSESSION_VARIANCE * directions @ inverse[n:, n:] @ directions.T
        tables.append(pd.DataFrame({"side": pattern[0], "kind": pattern[1],
                                    "first": [a for a, _ in synergy.combinations[pattern]],
                                    "second": [b for _, b in synergy.combinations[pattern]],
                                    "effect": directions @ (inverse @ alone.target)[n:], "standard_error": np.sqrt(np.diag(spread))}))
    return pd.concat(tables, ignore_index=True)
