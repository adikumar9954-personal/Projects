"""From player-game tables to a chosen distance and the points it is measured between."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from models.learned_distance import candidate_projections, possessions_needed, self_identification
from models.player_profiles import build_profiles, centre_within_season, feature_names, half_season_weights, split_players

LEARN, CHOOSE, CONFIRM = 0, 1, 2


@dataclass
class StyleSpace:
    projection: np.ndarray
    distance_name: str
    candidate_scores: pd.DataFrame
    player_group: np.ndarray            # learn / choose / confirm
    season: np.ndarray
    halves_reliable: np.ndarray         # both halves big enough to learn or test on
    fitted: np.ndarray                  # enough possessions to shape the archetypes
    possessions: np.ndarray
    minimum_possessions: float
    reliability_curve: list
    full_features: np.ndarray           # season-centred
    raw_features: np.ndarray
    season_means: dict
    odd_features: np.ndarray
    even_features: np.ndarray

    @property
    def full(self):
        return self.full_features @ self.projection

    @property
    def odd(self):
        return self.odd_features @ self.projection

    @property
    def even(self):
        return self.even_features @ self.projection


def _centre_on_reliable(features, seasons, weights, reliable):
    _, means = centre_within_season(features[reliable], seasons[reliable], weights[reliable])
    return features - np.stack([means[season] for season in seasons]), means


def build_style_space(tables, settings, split_seed=None, forced_minimum_possessions=None,
                      excluded_feature_text=()):
    seasons = tables.player_seasons.season.values
    odd_weights, even_weights = half_season_weights(tables)
    odd, odd_possessions = build_profiles(tables, settings, odd_weights)
    even, even_possessions = build_profiles(tables, settings, even_weights)
    raw, possessions = build_profiles(tables, settings)
    reliable = np.minimum(odd_possessions, even_possessions) >= settings.minimum_possessions_per_half
    odd, _ = _centre_on_reliable(odd, seasons, odd_possessions, reliable)
    even, _ = _centre_on_reliable(even, seasons, even_possessions, reliable)
    full, means = _centre_on_reliable(raw, seasons, possessions, reliable)

    # Used only by sensitivity checks: blank out features to see whether results depend on them.
    excluded = [any(text in name for text in excluded_feature_text) for name in feature_names(tables)]
    for features in (odd, even, full):
        features[:, excluded] = 0

    seed = settings.random_seed if split_seed is None else split_seed
    group = split_players(tables.player_seasons.player_id.values, settings.player_split_shares, seed)
    learning = reliable & (group == LEARN)
    candidates = candidate_projections(odd[learning], even[learning], settings.noise_shrinkages)
    scores = []
    for name, projection in candidates.items():
        for part, label in ((CHOOSE, "choose"), (CONFIRM, "confirm")):
            result = self_identification(odd[reliable], even[reliable], projection, seasons[reliable],
                                         (group == part)[reliable])
            scores.append({"distance": name, "players": label, **result})
    scores = pd.DataFrame(scores)
    # The rule: highest rate on the "choose" players. The "confirm" rows are only reported.
    chosen = scores[scores.players == "choose"].sort_values("rate", ascending=False, kind="stable").distance.iloc[0]
    projection = candidates[chosen]

    needed, curve = forced_minimum_possessions, []
    if needed is None:
        needed, curve = possessions_needed(odd @ projection, even @ projection, possessions,
                                           settings.required_reliability)
    return StyleSpace(projection, chosen, scores, group, seasons, reliable, possessions >= needed, possessions,
                      needed, curve, full, raw, means, odd, even)
