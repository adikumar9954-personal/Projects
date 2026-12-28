"""
models/rating_synergy_checks.py
===============================
What has to be true before a rating is said to change how players fit together.
These rules were fixed before any effect was looked at.

A pattern is believed only if it
  * predicts seasons it was not trained on (slope more than 2 standard errors above 0), and
  * fits better than 95% of versions with ratings reshuffled between players.
One combination is a finding only if its pattern passes and it
  * survives a 10% false-discovery-rate correction over all combinations on its side, and
  * has the same sign in at least 4 of the 5 seasons.
2020-21 has no earlier data, so it only helps measure the players themselves.
Each pattern is judged with the archetype pairs and the other patterns in the model.
"""
import numpy as np
import pandas as pd
import scipy.linalg
from joblib import Parallel, delayed
from scipy.stats import norm

from models.archetype_blend_pairs import BlendSynergy, false_discovery_threshold
from models.archetype_synergy_checks import (FALSE_DISCOVERY_RATE, SHUFFLE_COUNT, SHUFFLE_PASS_SHARE,
                                             UNSEEN_SLOPE_STANDARD_ERRORS)
from models.pair_synergy_model import PLAYER_EFFECT_SDS, POSSESSION_VARIANCE
from models.rating_pairs import (PATTERNS, WITH_ARCHETYPE, WITH_RATING, ArchetypePart, RatingSynergy, combination_effects,
                                 one_pattern, ratings_before_season, shuffle_ratings)

EFFECT_SIZES = np.r_[1e-3, np.arange(.01, .2, .01), np.arange(.2, 3.01, .05)]
# Used when the data favour no effect at all, so the tests still run.
SMALLEST_TESTED_EFFECT_SIZE = {WITH_ARCHETYPE: .25, WITH_RATING: .05}
SEASONS_WITH_SAME_SIGN = 4            # of the five with ratings
NOT_RULED_OUT_DROP = 1.92             # fall in log-likelihood that marks a 95% range
WORKERS = 4


def evidence(synergy, equations):
    """{pattern: (typical effect size, evidence for it over no effect, largest size not ruled out at 95%)}."""
    result = {}
    for pattern in PATTERNS:
        table = one_pattern(equations, synergy.columns[pattern]).evidence_by_effect_size(EFFECT_SIZES)
        best = table.loc[table.log_likelihood.idxmax()]
        possible = table.effect_size[table.log_likelihood > best.log_likelihood - NOT_RULED_OUT_DROP]
        result[pattern] = float(best.effect_size), float(best.log_likelihood), float(possible.max())
    return result


def fit_improvements(synergy, equations, sizes):
    return {pattern: float(one_pattern(equations, synergy.columns[pattern]).fit_improvement(sizes[pattern])) for pattern in PATTERNS}


def _shuffled(archetype_part, player_seasons, blends, ratings, known, sizes, seed):
    shuffled = shuffle_ratings(player_seasons, ratings, known, np.random.default_rng(seed))
    synergy = RatingSynergy(archetype_part.player_model, blends, shuffled, known)
    return fit_improvements(synergy, archetype_part.add(synergy.controls, synergy.terms), sizes)


def shuffled_improvements(archetype_part, player_seasons, blends, ratings, known, sizes, count=SHUFFLE_COUNT):
    return pd.DataFrame(Parallel(WORKERS, max_nbytes="1M")(
        delayed(_shuffled)(archetype_part, player_seasons, blends, ratings, known, sizes, seed) for seed in range(count)))


def _unseen_season(archetypes, blends, results, half_believed_at, step, sizes, season):
    player_model = archetypes.player_model
    unseen = player_model.lineups.season.values == season
    ratings, known = ratings_before_season(player_model.player_seasons, results, half_believed_at, also_without=season)
    synergy = RatingSynergy(player_model, blends, ratings / step, known)
    learned = ArchetypePart(player_model, player_model.factorise(~unseen), archetypes, ~unseen).add(synergy.controls, synergy.terms)
    test_part = ArchetypePart(player_model, player_model.factorise(unseen), archetypes, unseen)
    rows = []
    for pattern in PATTERNS:
        alone = one_pattern(learned, synergy.columns[pattern])
        effects = alone.shrunken_estimates(sizes[pattern])[0][alone.control_count:]
        others = np.delete(synergy.terms, synergy.columns[pattern], axis=1)
        slope, error = test_part.add(np.column_stack([synergy.controls, others]),
                                     synergy.predicted(pattern, effects)[:, None]).plain_estimates()
        rows.append({"side": pattern[0], "kind": pattern[1], "season": season, "slope": slope[0], "standard_error": error[0]})
    return rows


def unseen_season_slopes(archetypes, blends, results, half_believed_at, step, sizes, seasons):
    """(by season, {pattern: (slope, standard error)}): learned on the other seasons, tested on the one left out."""
    rows = Parallel(2, max_nbytes="1M")(delayed(_unseen_season)(
        archetypes, blends, results, half_believed_at, step, sizes, season) for season in seasons)
    by_season = pd.DataFrame([row for season in rows for row in season])
    slopes = {}
    for pattern, rows in by_season.groupby(["side", "kind"]):
        weights = 1 / rows.standard_error ** 2
        slopes[pattern] = float((rows.slope * weights).sum() / weights.sum()), float(weights.sum() ** -.5)
    return by_season, slopes


def _one_season(archetypes, synergy, season):
    model = archetypes.player_model
    chosen = model.lineups.season.values == season
    part = ArchetypePart(model, model.factorise(chosen), archetypes, chosen)
    return combination_effects(synergy, part.add(synergy.controls, synergy.terms)).assign(season=season)


def effects_by_season(archetypes, synergy, seasons):
    return pd.concat(Parallel(WORKERS, max_nbytes="1M")(delayed(_one_season)(archetypes, synergy, season) for season in seasons))


def judge_patterns(improvements, shuffled, slopes):
    verdicts = {}
    for pattern in PATTERNS:
        slope, error = slopes[pattern]
        beaten = float((improvements[pattern] > shuffled[pattern]).mean())
        verdicts[pattern] = {
            "fit_improvement": improvements[pattern], "fit_improvement_shuffled_average": float(shuffled[pattern].mean()),
            "share_of_shuffles_beaten": beaten, "unseen_season_slope": slope, "unseen_season_slope_error": error,
            "passes": bool(slope > UNSEEN_SLOPE_STANDARD_ERRORS * error and beaten >= SHUFFLE_PASS_SHARE)}
    return verdicts


def judge_combinations(effects, by_season, verdicts):
    judged = effects.copy()
    judged["p_value"] = 2 * norm.sf(np.abs(judged.effect / judged.standard_error))
    judged["survives_correction"] = False
    for side in judged.side.unique():
        rows = judged.side == side
        judged.loc[rows, "survives_correction"] = false_discovery_threshold(judged.p_value[rows], FALSE_DISCOVERY_RATE)
    signs = np.sign(by_season.effect.values.reshape(-1, len(judged)))       # seasons x combinations, same order
    judged["seasons_with_same_sign"] = (signs == np.sign(judged.effect.values)).sum(axis=0)
    judged["is_finding"] = (judged.survives_correction & (judged.seasons_with_same_sign >= SEASONS_WITH_SAME_SIGN)
                            & np.array([verdicts[side, kind]["passes"] for side, kind in zip(judged.side, judged.kind)]))
    return judged


def simulated_checks(archetypes, synergy, factorised_players, equations, sizes, count=200, seed=0):
    """Seasons with known player effects, with and without a planted pattern: are estimates
    unbiased, margins honest, and how much does the fit improve by chance?"""
    model, rng = archetypes.player_model, np.random.default_rng(seed)
    terms = np.column_stack([archetypes.controls, archetypes.terms, synergy.controls, synergy.terms])
    weighted = terms * model.possessions[:, None]
    overlap = scipy.linalg.solve_triangular(factorised_players[0], model.design.T @ weighted, lower=True, check_finite=False)
    players = scipy.linalg.solve_triangular(factorised_players[0], overlap, lower=True, trans="T", check_finite=False)
    # Multiplying by this gives the equations' target for any set of results.
    to_target = (weighted - (model.design @ players) * model.possessions[:, None]).T
    planted = np.zeros(synergy.terms.shape[1])
    for pattern in PATTERNS:
        planted[synergy.columns[pattern]] = rng.normal(0, sizes[pattern], len(synergy.columns[pattern]))
    planted_target = to_target @ (synergy.terms @ planted)
    simulated = object.__new__(type(equations))
    simulated.matrix, simulated.control_count = equations.matrix, equations.control_count
    inverse = equations._inverse(1e-9)
    n = equations.control_count
    errors_expected = np.sqrt(POSSESSION_VARIANCE * np.diag(inverse)[n:])
    improvements, errors = [], []
    for _ in range(count):
        effects = np.concatenate([np.zeros(model.context_count)] + [
            rng.normal(0, effect_sd, columns.stop - columns.start) for columns, effect_sd in zip(model.effect_groups, PLAYER_EFFECT_SDS)])
        points = 115 + model.design @ effects + rng.normal(size=len(model.possessions)) * np.sqrt(POSSESSION_VARIANCE / model.possessions)
        simulated.target = to_target @ points
        improvements.append(fit_improvements(synergy, simulated, sizes))
        errors.append(((inverse @ (simulated.target + planted_target))[n:] - planted) / errors_expected)
    errors = np.array(errors)
    return pd.DataFrame(improvements), {
        "simulations": count,
        "planted_effect_average_error_in_standard_errors_worst": float(np.abs(errors.mean(axis=0)).max()),
        "planted_effect_average_error_expected_by_chance": float(norm.isf(.5 / errors.shape[1] / 2) / np.sqrt(count)),
        "spread_of_errors_in_standard_errors": float(errors.std())}


def archetype_effects_with_ratings(player_model, factorised_players, blends, measured, synergy):
    """The earlier archetype pair effects, once ratings are in the model."""
    archetypes = BlendSynergy(player_model, blends, measured, extra_controls=np.column_stack([synergy.controls, synergy.terms]))
    return archetypes.effects(archetypes.equations(factorised_players))
