"""Choose how many archetypes, by the rule written in config.Settings."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from models.archetypal_analysis import DistanceSpace, fit_archetypes, match_archetypes, solve_blends
from models.learned_distance import candidate_projections, squared_distances


def _pairwise(points):
    return squared_distances(points)[np.triu_indices(len(points), 1)]


def blends_from_distances(space, fitted_points, archetypes, points):
    """Blend of any player, using only his distances to the fitted players."""
    return solve_blends(space.place(squared_distances(points, fitted_points)), archetypes)


@dataclass
class FittedPlayers:
    """Season-centred features of the player-seasons that shape the archetypes."""
    full: np.ndarray
    odd: np.ndarray
    even: np.ndarray
    player_ids: np.ndarray
    halves_reliable: np.ndarray
    projection: np.ndarray
    distance_name: str

    @classmethod
    def from_space(cls, space, tables):
        chosen = space.fitted
        return cls(space.full_features[chosen], space.odd_features[chosen], space.even_features[chosen],
                   tables.player_seasons.player_id.values[chosen], space.halves_reliable[chosen],
                   space.projection, space.distance_name)


def _evaluate(fitted, count, resample, settings, reference_blends):
    random = np.random.default_rng([settings.random_seed, 77, resample])
    players = np.unique(fitted.player_ids)
    kept_players = random.choice(players, int(settings.resample_player_share * len(players)), replace=False)
    kept = np.isin(fitted.player_ids, kept_players)
    # Relearn the distance from half of the kept players, so its instability counts too.
    learning = np.isin(fitted.player_ids, kept_players[:len(kept_players) // 2]) & fitted.halves_reliable
    projection = candidate_projections(fitted.odd[learning], fitted.even[learning], settings.noise_shrinkages)[fitted.distance_name]
    full, odd, even = fitted.full @ projection, fitted.odd @ projection, fitted.even @ projection
    space = DistanceSpace(squared_distances(full[kept]))
    fit, starts = fit_archetypes(space, count, settings.random_starts_in_resamples, settings.random_seed + resample)
    archetypes = fit.archetype_coordinates
    held_out_blends = blends_from_distances(space, full[kept], archetypes, odd[~kept])
    predicted = _pairwise(held_out_blends @ archetypes)
    actual = _pairwise(even[~kept])
    everyone = blends_from_distances(space, full[kept], archetypes, full)
    _, matched = match_archetypes(reference_blends, everyone)
    return {"count": count, "resample": resample,
            "held_out_distance_fit": np.corrcoef(predicted, actual)[0, 1] ** 2,
            "distance_fit_ceiling": np.corrcoef(_pairwise(odd[~kept]), actual)[0, 1] ** 2,
            "explained_share": fit.explained_share,
            "average_stability": matched.mean(), "worst_archetype_stability": matched.min()}


def apply_rule(resamples, settings):
    """Returns the chosen number (None if none is eligible) and the summary curve."""
    curve = resamples.groupby("count").agg(
        held_out_distance_fit=("held_out_distance_fit", "mean"),
        distance_fit_ceiling=("distance_fit_ceiling", "mean"),
        average_stability=("average_stability", "mean"),
        worst_archetype_stability=("worst_archetype_stability", "mean"),
        explained_share=("explained_share", "mean"))
    curve["eligible"] = ((curve.average_stability >= settings.minimum_average_stability)
                         & (curve.worst_archetype_stability >= settings.minimum_worst_archetype_stability))
    if not curve.eligible.any():
        return None, curve
    eligible = curve[curve.eligible]
    best = eligible.held_out_distance_fit.idxmax()
    spread = resamples[resamples["count"] == best].held_out_distance_fit
    limit = eligible.held_out_distance_fit[best] - spread.std(ddof=1) / np.sqrt(len(spread))
    return int(eligible.index[eligible.held_out_distance_fit >= limit].min()), curve


def bootstrap_votes(resamples, settings, draws=500):
    """How often the rule picks each number when the resamples themselves are redrawn (0 = none)."""
    random = np.random.default_rng(settings.random_seed)
    by_resample = {index: table for index, table in resamples.groupby("resample")}
    votes = []
    for _ in range(draws):
        drawn = random.choice(list(by_resample), size=len(by_resample))
        sample = pd.concat([by_resample[index].assign(resample=position) for position, index in enumerate(drawn)])
        votes.append(apply_rule(sample, settings)[0] or 0)
    return pd.Series(votes).value_counts(normalize=True)


def choose_count(fitted, settings, counts=None):
    counts = settings.candidate_archetype_counts if counts is None else counts
    space = DistanceSpace(squared_distances(fitted.full @ fitted.projection))
    workers = Parallel(settings.parallel_workers)
    fits = workers(delayed(fit_archetypes)(space, count, settings.random_starts_per_count, settings.random_seed)
                   for count in sorted(counts, reverse=True))
    references = {fit.blends.shape[1]: (fit, starts) for fit, starts in fits}
    jobs = [(count, resample) for count in sorted(counts, reverse=True) for resample in range(settings.player_resamples)]
    resamples = pd.DataFrame(workers(
        delayed(_evaluate)(fitted, count, resample, settings, references[count][0].blends)
        for count, resample in jobs))
    chosen, curve = apply_rule(resamples, settings)
    votes = bootstrap_votes(resamples, settings)
    return {"chosen": chosen, "curve": curve, "resamples": resamples, "votes": votes, "references": references}
