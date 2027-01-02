"""
models/archetype_synergy_checks.py
==================================
What has to be true before an archetype combination is called a synergy.
These rules were fixed before any effect was looked at.

The whole pattern of one side (offense or defense) is believed only if it
  * predicts seasons it was not trained on (slope more than 2 standard errors above 0), and
  * fits better than 95% of versions with blends reshuffled between players.
One combination is a finding only if its side passes and it
  * survives a 10% false-discovery-rate correction over all 45 combinations,
  * has the same sign in at least 5 of the 6 seasons, and
  * keeps its sign when blends come only from each player's other seasons.
"""

import numpy as np
import pandas as pd
import scipy.linalg
from joblib import Parallel, delayed
from scipy.stats import norm

from models.archetype_blend_pairs import (SIDES, BlendSynergy, blends_from_other_seasons,
                                          false_discovery_threshold, shuffle_blends)
from models.pair_synergy_model import (PLAYER_EFFECT_SDS, POSSESSION_VARIANCE, test_on_unseen_seasons)

FALSE_DISCOVERY_RATE = .10
SEASONS_WITH_SAME_SIGN = 5
UNSEEN_SLOPE_STANDARD_ERRORS = 2
SHUFFLE_PASS_SHARE = .95
SHUFFLE_COUNT = 200
EFFECT_SIZES = np.r_[1e-3, np.arange(.1, 8.05, .1)]   # effects between two pure examples
WORKERS = 3


def evidence_by_side(synergy, equations):
    """{side: table of evidence for each typical effect size}."""
    return {side: equations.keep_pairs(synergy.columns[side]).evidence_by_effect_size(EFFECT_SIZES) for side in SIDES}


def fit_improvements(synergy, equations, pair_effect_sds):
    return {side: float(equations.keep_pairs(synergy.columns[side]).fit_improvement(pair_effect_sds[side]))
            for side in SIDES}


def _shuffled_improvement(player_model, factorised_players, player_seasons, blends, measured, pair_effect_sds, seed):
    shuffled = shuffle_blends(player_seasons, blends.values, measured, np.random.default_rng(seed))
    synergy = BlendSynergy(player_model, shuffled, measured)
    return fit_improvements(synergy, synergy.equations(factorised_players), pair_effect_sds)


def shuffled_improvements(player_model, factorised_players, player_seasons, blends, measured, pair_effect_sds,
                          count=SHUFFLE_COUNT):
    return pd.DataFrame(Parallel(WORKERS, max_nbytes="1M")(
        delayed(_shuffled_improvement)(player_model, factorised_players, player_seasons, blends, measured,
                                       pair_effect_sds, seed) for seed in range(count)))


def unseen_season_slopes(synergy, pair_effect_sds, seasons):
    """{side: (by season, slope, standard error)}: learned on five seasons, tested on the sixth."""
    results = Parallel(2, max_nbytes="1M")(
        delayed(test_on_unseen_seasons)(synergy.player_model, synergy.controls, synergy.terms[:, synergy.columns[side]],
                                        pair_effect_sds[side], seasons) for side in SIDES)
    return dict(zip(SIDES, results))


def _one_season(synergy, season):
    in_season = synergy.player_model.lineups.season.values == season
    factorised = synergy.player_model.factorise(in_season)
    return synergy.effects(synergy.equations(factorised, in_season)).assign(season=season)


def effects_by_season(synergy, seasons):
    return pd.concat(Parallel(WORKERS, max_nbytes="1M")(delayed(_one_season)(synergy, season) for season in seasons))


def effects_with_other_season_blends(player_model, player_seasons, blends, measured, average_amounts):
    """The same effects when a blend cannot reflect that year's teammates."""
    other, known = blends_from_other_seasons(player_seasons, blends, measured)
    all_known = known[player_model.lineup_rows].all(axis=(0, 2))
    synergy = BlendSynergy(player_model, other, known, average_amounts)
    effects = synergy.effects(synergy.equations(player_model.factorise(all_known), all_known))
    share = float(player_model.possessions[all_known].sum() / player_model.possessions.sum())
    return effects, share


def simulated_checks(synergy, factorised_players, pair_effect_sds, count=200, seed=0):
    """Simulate seasons with known player effects, with and without a planted pattern.

    Without one, how much does the fit improve by chance? With one, are the
    estimates unbiased and the standard errors honest?
    """
    model, rng = synergy.player_model, np.random.default_rng(seed)
    factor, _ = factorised_players
    equations = synergy.equations(factorised_players)
    terms = np.column_stack([synergy.controls, synergy.terms])
    weighted_terms = terms * model.possessions[:, None]
    overlap = scipy.linalg.solve_triangular(factor, model.design.T @ weighted_terms, lower=True, check_finite=False)
    weighted_design = model.design.multiply(model.possessions[:, None]).tocsr()
    planted = rng.normal(0, np.r_[[pair_effect_sds["offense"]] * len(synergy.columns["offense"]),
                                  [pair_effect_sds["defense"]] * len(synergy.columns["defense"])])
    improvements, errors = [], []
    for _ in range(count):
        effects = np.concatenate([np.zeros(model.context_count)] + [
            rng.normal(0, effect_sd, columns.stop - columns.start)
            for columns, effect_sd in zip(model.effect_groups, PLAYER_EFFECT_SDS)])
        points = 115 + model.design @ effects + rng.normal(size=len(model.possessions)) * np.sqrt(
            POSSESSION_VARIANCE / model.possessions)

        def target(values):
            player_part = scipy.linalg.solve_triangular(factor, weighted_design.T @ values, lower=True, check_finite=False)
            return weighted_terms.T @ values - overlap.T @ player_part

        equations.target = target(points)
        improvements.append(fit_improvements(synergy, equations, pair_effect_sds))
        equations.target = target(points + synergy.terms @ planted)
        estimate, standard_error = equations.plain_estimates()
        errors.append((estimate - planted) / standard_error)
    errors = np.array(errors)
    return pd.DataFrame(improvements), {
        "simulations": count,
        "planted_effect_average_error_in_standard_errors_worst": float(np.abs(errors.mean(axis=0)).max()),
        "planted_effect_average_error_expected_by_chance": float(norm.isf(.5 / errors.shape[1] / 2) / np.sqrt(count)),
        "spread_of_errors_in_standard_errors": float(errors.std())}


def judge_sides(improvements, shuffled, unseen):
    """Does the whole pattern of each side hold up?"""
    verdicts = {}
    for side in SIDES:
        _, slope, error = unseen[side]
        beaten = float((improvements[side] > shuffled[side]).mean())
        verdicts[side] = {
            "fit_improvement": improvements[side], "fit_improvement_shuffled_average": float(shuffled[side].mean()),
            "fit_improvement_shuffled_highest": float(shuffled[side].max()), "share_of_shuffles_beaten": beaten,
            "unseen_season_slope": float(slope), "unseen_season_slope_error": float(error),
            "passes": bool(slope > UNSEEN_SLOPE_STANDARD_ERRORS * error and beaten >= SHUFFLE_PASS_SHARE)}
    return verdicts


def judge_combinations(effects, by_season, other_season_effects, verdicts):
    """Adds each rule's outcome, and `is_finding` when all of them hold."""
    judged = effects.copy()
    judged["p_value"] = 2 * norm.sf(np.abs(judged.effect / judged.standard_error))
    judged["survives_correction"] = False
    for side in SIDES:
        rows = judged.side == side
        judged.loc[rows, "survives_correction"] = false_discovery_threshold(judged.p_value[rows], FALSE_DISCOVERY_RATE)
    keys = ["side", "first", "second"]
    signs = by_season.pivot(index=keys, columns="season", values="effect").reindex(
        pd.MultiIndex.from_frame(judged[keys])).values
    judged["seasons_with_same_sign"] = (np.sign(signs) == np.sign(judged.effect.values)[:, None]).sum(axis=1)
    judged["effect_with_other_season_blends"] = other_season_effects.effect.values
    judged["error_with_other_season_blends"] = other_season_effects.standard_error.values
    judged["is_finding"] = (judged.side.map({side: verdict["passes"] for side, verdict in verdicts.items()})
                            & judged.survives_correction & (judged.seasons_with_same_sign >= SEASONS_WITH_SAME_SIGN)
                            & (np.sign(judged.effect) == np.sign(judged.effect_with_other_season_blends)))
    return judged
