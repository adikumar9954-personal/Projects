"""How well each player does things, beside the archetype blend that says what he does.

A rating covers a season and the two before it. It is the difference in make rate from an
average player on the same shots, every attempt counting equally, pulled toward average by how much of it is usually luck. The pull is learned from how well odd
games agree with even games. Archetypes never see any of this.
"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import scipy.sparse as sparse

from data.event_vocabulary import SHOT_ACTIONS
from data.results import shuffle_within, usual_results
from models.results_checks import _by_unit

# rating -> (kind of shot in shooting_table, sign that makes plus mean good)
RATINGS = {"Free throws": ("free throws", 1), "Finishing at the rim": ("shots at the rim", 1),
           "Other two-point shooting": ("other twos", 1), "Three-point shooting": ("threes", 1),
           "Defending two-point shots": ("opponents' twos when guarded", -1)}
LEFT_OUT = {"Defending three-point shots": ("opponents' threes when guarded", -1)}
LIKELY_RANGE = 1.96                      # standard deviations either side, about 95%
PLAYER_FOLDS = 5
SEASONS_COVERED = 3                      # this season and the two before it


@dataclass
class Pull:
    """`half_believed_at` attempts, a player's own results and the average count equally."""
    skill_variance: float
    luck_variance_per_attempt: float

    @property
    def half_believed_at(self):
        return self.luck_variance_per_attempt / self.skill_variance if self.skill_variance > 0 else np.inf

    def rate(self, difference, attempts):
        """Rating and its standard deviation. Nobody with zero attempts differs from average."""
        if self.skill_variance <= 0:
            return np.zeros(len(attempts)), np.zeros(len(attempts))
        belief = attempts / (attempts + self.half_believed_at)
        return belief * difference, np.sqrt(self.skill_variance * (1 - belief))


@dataclass
class Results:
    """Difference from expected make rate, and attempts, for one kind of shot."""
    odd: np.ndarray
    even: np.ndarray
    full: np.ndarray
    odd_attempts: np.ndarray
    even_attempts: np.ndarray
    attempts: np.ndarray


def read_results(shooting, kind, sign, size):
    def difference(half):
        table = _by_unit(shooting, kind, size, half)
        attempts = table.attempts.values.astype(float)
        return sign * (table.made - table.expected).values / np.maximum(attempts, 1), attempts

    (odd, odd_attempts), (even, even_attempts), (full, attempts) = map(difference, ("odd", "even", None))
    return Results(odd, even, full, odd_attempts, even_attempts, attempts)


def rolling_window(player_seasons, seasons_covered=SEASONS_COVERED):
    """Sparse player-season x player-season table: 1 where a rating includes that season of the same player."""
    seasons = player_seasons.reset_index(drop=True)[["season", "player_id"]].rename_axis("row").reset_index()
    pairs = seasons.merge(seasons, on="player_id", suffixes=("", "_included"))
    age = pairs.season - pairs.season_included
    pairs = pairs[(age >= 0) & (age < seasons_covered)]
    return sparse.csr_matrix((np.ones(len(pairs)), (pairs.row, pairs.row_included)), (len(seasons), len(seasons)))


def pool(results, window):
    """The same results summed over each rating's seasons, attempts counting equally."""
    pooled = []
    for difference, attempts in ((results.odd, results.odd_attempts), (results.even, results.even_attempts),
                                 (results.full, results.attempts)):
        total = window @ attempts
        pooled.append((window @ (difference * attempts) / np.maximum(total, 1), total))
    (odd, odd_attempts), (even, even_attempts), (full, attempts) = pooled
    return Results(odd, even, full, odd_attempts, even_attempts, attempts)


def learn_pull(results, chosen=None):
    """Skill is what the two halves share; luck is what they do not."""
    both = (results.odd_attempts > 0) & (results.even_attempts > 0)
    both = both if chosen is None else both & chosen
    odd, even, first, second = (values[both] for values in (results.odd, results.even, results.odd_attempts, results.even_attempts))
    harmonic = first * second / (first + second)
    skill = np.average(odd * even, weights=harmonic)
    return Pull(max(float(skill), 0.0), float(np.mean((odd - even) ** 2 * harmonic)))


def rate_players(shooting, player_seasons):
    """{rating: table with rating, low, high, attempts, clear}, and the pulls. In points per 100 attempts."""
    ratings, pulls, window = {}, {}, rolling_window(player_seasons)
    for name, (kind, sign) in RATINGS.items():
        results = pool(read_results(shooting, kind, sign, len(player_seasons)), window)
        pull = pulls[name] = learn_pull(results)
        rating, deviation = pull.rate(results.full, results.attempts)
        low, high = rating - LIKELY_RANGE * deviation, rating + LIKELY_RANGE * deviation
        ratings[name] = pd.DataFrame({"rating": 100 * rating, "low": 100 * low, "high": 100 * high,
                                      "attempts": np.rint(results.attempts).astype(int),
                                      "clearly_different": (low > 0) | (high < 0)})
    return ratings, pulls


def results_by_season(shooting, player_seasons):
    """Attempts and makes above expected (plus is good), for pooling seasons later."""
    table = player_seasons[["season", "player_id"]].copy()
    for name, (kind, sign) in RATINGS.items():
        results = read_results(shooting, kind, sign, len(player_seasons))
        table[f"{name}: attempts"] = results.attempts.astype(int)
        table[f"{name}: makes above expected"] = np.round(results.full * results.attempts, 6)
    return table


def _explained(actual, predicted, weights):
    """Share of squared differences from average that a prediction removes; below 0 is worse than average."""
    return float(1 - np.average((actual - predicted) ** 2, weights=weights) / np.average(actual ** 2, weights=weights))


def _pairs_of_seasons(player_seasons):
    seasons = player_seasons.reset_index()[["unit", "season", "player_id", "main_team_id"]]
    pairs = seasons.merge(seasons.assign(season=seasons.season - 1), on=["season", "player_id"], suffixes=("", "_next"))
    return pairs.unit.values, pairs.unit_next.values, (pairs.main_team_id != pairs.main_team_id_next).values


def _rate_by_other_players(results, folds, difference, attempts):
    """Each player's rating with the pull learned only from players in other folds."""
    rating, deviation, luck = (np.zeros(len(folds)) for _ in range(3))
    for fold in range(PLAYER_FOLDS):
        mine = folds == fold
        pull = learn_pull(results, ~mine)
        rating[mine], deviation[mine] = pull.rate(difference[mine], attempts[mine])
        luck[mine] = pull.luck_variance_per_attempt
    return rating, deviation, luck


def _blend_prediction(blends, folds, results):
    """What the archetype blend alone says about a rating, learned from other players."""
    predicted = np.zeros(len(blends))
    for fold in range(PLAYER_FOLDS):
        learn = (folds != fold) & (results.attempts > 0)
        weight = np.sqrt(results.attempts[learn])[:, None]
        slopes = np.linalg.lstsq(blends[learn] * weight, results.full[learn] * weight[:, 0], rcond=None)[0]
        predicted[folds == fold] = blends[folds == fold] @ slopes
    return predicted


def check_rating(one_season, player_seasons, blends, seed):
    """`one_season` holds each season's own results; what is predicted is always one season."""
    results = pool(one_season, rolling_window(player_seasons))
    ids = player_seasons.player_id.values
    unique, codes = np.unique(ids, return_inverse=True)
    folds = (np.random.default_rng(seed).permutation(len(unique)) % PLAYER_FOLDS)[codes]
    pull = learn_pull(results)
    rating, deviation, luck = _rate_by_other_players(results, folds, results.full, results.attempts)
    one_season_rating, _, _ = _rate_by_other_players(one_season, folds, one_season.full, one_season.attempts)
    now, later, moved = _pairs_of_seasons(player_seasons)
    seen = (one_season.attempts[now] > 0) & (one_season.attempts[later] > 0)
    now, later, moved = now[seen], later[seen], moved[seen]
    actual, weights = one_season.full[later], one_season.attempts[later]

    def next_season(chosen):
        x, y, w = rating[now][chosen], actual[chosen], weights[chosen]
        if not (x != 0).any():
            return {"player_seasons": int(chosen.sum()), "explained": None, "slope": None, "slope_error": None}
        slope = (w * x * y).sum() / (w * x * x).sum()
        # Seasons of one player are not independent, so errors are added up by player.
        by_player = np.bincount(codes[now][chosen], w * x * (y - slope * x))
        return {"player_seasons": int(chosen.sum()), "explained": _explained(y, x, w), "slope": float(slope),
                "slope_error": float(np.sqrt((by_player ** 2).sum()) / (w * x * x).sum())}

    def coverage(predicted, spread, outcome, attempts, chosen):
        total = np.sqrt(spread ** 2 + luck[chosen] / attempts)
        return float((np.abs(outcome - predicted) <= LIKELY_RANGE * total).mean())

    half_rating, half_deviation, _ = _rate_by_other_players(results, folds, results.odd, results.odd_attempts)
    halves = np.flatnonzero((results.odd_attempts >= 20) & (results.even_attempts >= 20))
    enough = weights >= 20
    # Players whose latest season differed most from the ones before it: improving, declining or lucky.
    earlier_attempts = results.attempts - one_season.attempts
    earlier = (results.full * results.attempts - one_season.full * one_season.attempts) / np.maximum(earlier_attempts, 1)
    comparable = enough & (one_season.attempts[now] >= 20) & (earlier_attempts[now] >= 20)
    shift = np.abs(one_season.full - earlier)[now] / np.sqrt(1 / np.maximum(one_season.attempts, 1) + 1 / np.maximum(earlier_attempts, 1))[now]
    shifted = comparable & (shift >= np.quantile(shift[comparable], .75)) if comparable.any() else comparable
    # How much of the lasting differences between players does the archetype blend already say?
    has = results.attempts > 0
    base = np.average(results.full[has] ** 2, weights=results.attempts[has])
    left = np.average((results.full[has] - _blend_prediction(blends, folds, results)[has]) ** 2, weights=results.attempts[has])
    noise = pull.luck_variance_per_attempt * has.sum() / results.attempts[has].sum()
    everyone = np.ones(len(now), bool)
    return {
        "half_believed_at_attempts": pull.half_believed_at,
        "typical_skill_difference_points": 100 * float(np.sqrt(pull.skill_variance)),
        "next_season": {"raw_percentage_explained": _explained(actual, results.full[now], weights),
                        "one_season_raw_percentage_explained": _explained(actual, one_season.full[now], weights),
                        "one_season_rating_explained": _explained(actual, one_season_rating[now], weights), "rating": next_season(everyone),
                        "rating_same_team": next_season(~moved), "rating_changed_team": next_season(moved)},
        "share_of_results_inside_95_percent_range": {
            "even_games_from_odd_games": coverage(half_rating[halves], half_deviation[halves], results.even[halves],
                                                  results.even_attempts[halves], halves),
            "next_season": coverage(rating[now][enough], deviation[now][enough], actual[enough], weights[enough], now[enough]),
            "next_season_after_the_biggest_changes": coverage(rating[now][shifted], deviation[now][shifted], actual[shifted],
                                                              weights[shifted], now[shifted]) if shifted.any() else None},
        "share_of_lasting_differences_the_blend_already_explains": float((base - left) / (base - noise)) if base > noise else None}


def shuffled_sources(sources, seed):
    """Every shot kept, makes dealt out at random among shots of the same type, distance and season."""
    random = np.random.default_rng(seed)
    events, matchups = sources.events.copy(), sources.matchups.copy()
    shot = (events.actionType.isin(SHOT_ACTIONS) & (events.personId > 0)).values
    free = ((events.actionType == "freethrow") & (events.personId > 0)).values
    band = (events.shotDistance.clip(0, 34) // 2).fillna(-1)
    group = events.groupby([events.season, events.actionType, events.subType.fillna(""), band], sort=False).ngroup().values
    results = events.shotResult.values.copy()
    results[shot] = shuffle_within(results[shot], group[shot], random)
    results[free] = shuffle_within(results[free], events.season.values[free], random)
    events["shotResult"] = results
    usual = usual_results(matchups).reindex(pd.MultiIndex.from_arrays([matchups.season, matchups.offensive_player_id])).fillna(0)
    threes = matchups.matchup_three_pointers_attempted.values.astype(int)
    twos = matchups.matchup_field_goals_attempted.values.astype(int) - threes
    made = [random.binomial(attempts, (usual[f"made {value}"] / (usual[f"made {value}"] + usual[f"missed {value}"])).fillna(0).values)
            for attempts, value in ((twos, "2pt"), (threes, "3pt"))]
    matchups["matchup_three_pointers_made"], matchups["matchup_field_goals_made"] = made[1], made[0] + made[1]
    return replace(sources, events=events, matchups=matchups)


def run_ratings_checks(shooting, shuffled_shooting, player_seasons, blends, seed):
    size, result, window = len(player_seasons), {}, rolling_window(player_seasons)
    for name, (kind, sign) in {**RATINGS, **LEFT_OUT}.items():
        one_season = read_results(shooting, kind, sign, size)
        results = pool(one_season, window)
        chance = pool(read_results(shuffled_shooting, kind, sign, size), window)
        rating = learn_pull(results).rate(results.full, results.attempts)[0]
        by_luck = learn_pull(chance).rate(chance.full, chance.attempts)[0]
        result[name] = {"used": name in RATINGS, **check_rating(one_season, player_seasons, blends, seed),
                        "spread_of_ratings_points": 100 * float(np.sqrt(np.average(rating ** 2, weights=results.attempts))),
                        "spread_with_shuffled_makes_points": 100 * float(np.sqrt(np.average(by_luck ** 2, weights=chance.attempts)))}
    return result
