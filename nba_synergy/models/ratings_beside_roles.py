"""
models/ratings_beside_roles.py
==============================
Does it matter HOW WELL the two players shoot, beyond what each is worth alone?

Four questions, fixed before any answer was computed:
    1. creator + three-point shooter   does better three-point shooting in a teammate who is NOT a creator help
                                       a shot creator more than it helps other players?
    2. creator + finisher              does better finishing at the rim in a teammate help a creator more than others?
    3. two three-point shooters        do two good three-point shooters add up to more, or less, than the sum?
    4. two creators who can shoot      does better three-point shooting in one creator help another creator more
                                       than it helps other players? If so, it makes up for part of their overlap.

A rating is makes above expected per attempt over the THREE SEASONS BEFORE, pulled toward average.
This season's makes are part of this season's points, so using them would "find" synergy that is
only the result. One unit is one typical step between players.

Counted first, so they cannot be mistaken for an answer: what all ten players are worth, every
player's roles, all pairs of roles, how much of each rating is on the floor, a player's own rating
next to his own roles, and how many players have no rating.

Rules, committed with the 2020-26 predictions before any answer for 2014-20 was computed
  1. A question stands out if it differs from zero in 2020-26 (Holm's correction over the four, 5%).
  2. It is confirmed if it also has the same sign in 2014-20 at the one-sided 5% level.
  3. The four together pass if the share of the predicted effect seen in 2014-20 has a 95% range above zero.
  4. Whatever happens, both periods together give the range of sizes that is still possible.
Defending is not asked: who guarded whom is not recorded before 2020-21 in this project, so there
would be no clean test.
"""

import json

import numpy as np
import pandas as pd

from models.archetype_blend_pairs import ARCHETYPE_REPORTS
from models.pair_synergy_model import FIRST_OF_PAIR, SECOND_OF_PAIR

RATINGS = ["Three-point shooting", "Finishing at the rim"]
QUESTIONS = ["creator + three-point shooter", "creator + finisher", "two three-point shooters", "two creators who can shoot"]
SEASONS_COVERED = 3
CREATOR, THREES, RIM = 0, 0, 1


def makes_above_expected(shots: pd.DataFrame) -> pd.DataFrame:
    """Attempts and makes above expected per season, player and rating. Expected = the league on the same shots that season."""
    kinds = {"Three-point shooting": shots.worth == 3, "Finishing at the rim": (shots.worth == 2) & (shots.distance <= 4)}
    tables = []
    for name, chosen in kinds.items():
        part = shots[chosen]
        above = part.made.astype(float) - part.league_value / part.worth
        above -= above.groupby(part.season).transform("mean")
        groups = above.groupby([part.season, part.shooter_id])
        tables.append(pd.DataFrame({f"{name}: attempts": groups.size(), f"{name}: makes above expected": groups.sum()}))
    return pd.concat(tables, axis=1).fillna(0.0).rename_axis(["season", "player_id"])


def half_believed_at() -> list:
    """Attempts at which a player's own results and the average count equally, from the published ratings."""
    checks = json.loads((ARCHETYPE_REPORTS / "results_ratings_checks.json").read_text(encoding="utf-8"))["checks"]
    return [checks[name]["half_believed_at_attempts"] for name in RATINGS]


def ratings_before(player_seasons: pd.DataFrame, results: pd.DataFrame, half_at, first_year=1, last_year=SEASONS_COVERED):
    """(ratings from the seasons before, whether the player had any). Nobody's rating includes the season itself."""
    totals, known = np.zeros((len(player_seasons), results.shape[1])), np.zeros(len(player_seasons), bool)
    for years_ago in range(first_year, last_year + 1):
        rows = results.index.get_indexer(pd.MultiIndex.from_arrays([player_seasons.season - years_ago, player_seasons.player_id]))
        totals[rows >= 0] += results.values[rows[rows >= 0]]
        known |= rows >= 0
    attempts, above = totals[:, 0::2], totals[:, 1::2]
    return above / (attempts + np.asarray(half_at)), known


def typical_step(ratings, known, possessions):
    """Typical distance from average, weighted by playing time."""
    centre = np.average(ratings[known], weights=possessions[known], axis=0)
    return centre, np.sqrt(np.average((ratings[known] - centre) ** 2, weights=possessions[known], axis=0))


def in_steps(ratings, known, scale):
    """Ratings in typical steps from the average player; players without a rating count as average."""
    return np.where(known[:, None], (ratings - scale[0]) / scale[1], 0.0)


def question_terms(rows, shares, ratings, known):
    """(controls, the four amounts) per lineup. `rows` = the five attackers of each lineup."""
    creation, threes, rim = shares[rows][:, :, CREATOR], ratings[rows][:, :, THREES], ratings[rows][:, :, RIM]
    first, second = FIRST_OF_PAIR, SECOND_OF_PAIR

    def beside(a, b):
        """a of one player x b of another, both ways round, over the ten pairs."""
        return (a[:, first] * b[:, second] + a[:, second] * b[:, first]).sum(axis=1)

    both_create = creation[:, first] * creation[:, second]
    amounts = np.column_stack([beside(creation, (1 - creation) * threes), beside(creation, rim), (threes[:, first] * threes[:, second]).sum(axis=1),
                               (both_create * (threes[:, first] + threes[:, second])).sum(axis=1)])
    lineup_shares, lineup_ratings = shares[rows], ratings[rows]
    own = np.einsum("lpa,lpr->lar", lineup_shares, lineup_ratings).reshape(len(rows), -1)
    controls = np.column_stack([lineup_ratings.sum(axis=1), own[:, :-lineup_ratings.shape[2]], (threes ** 2).sum(axis=1),
                                (~known[rows]).sum(axis=1)])
    return controls, amounts
