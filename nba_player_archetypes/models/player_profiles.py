"""Player-season feature profiles from any weighting of games."""
import numpy as np
import pandas as pd

from data.player_game_tables import sum_by_player_season


def feature_names(tables):
    return ([f"rate: {name}" for name in tables.word_names]
            + [f"share of teammates' made shots: {name}" for name in tables.assist_word_names]
            + [f"share of own makes that were assisted: {name}" for name in tables.assisted_type_names]
            + [f"guards players who: {name}" for name in tables.guarded_type_names]
            + [f"guarding pattern: {name}" for name in tables.guarding_pattern_names]
            + [f"makes above league average: {name}" for name in tables.extra_make_names]
            + [f"opponents' results when guarded: {name}" for name in tables.opponent_result_names])


def _shrunk_rates(counts, exposure, seasons, prior):
    rates = np.empty_like(counts, dtype=float)
    exposure = exposure if exposure.ndim == 2 else exposure[:, None]
    for season in np.unique(seasons):
        chosen = seasons == season
        league = counts[chosen].sum(0) / np.maximum(exposure[chosen].sum(0), 1e-9)
        rates[chosen] = (counts[chosen] + prior * league) / (exposure[chosen] + prior)
    return rates


def build_profiles(tables, settings, game_weights=None):
    """Returns (features before season centring, possessions behind each row)."""
    def total(values):
        return sum_by_player_season(tables, values, game_weights)

    seasons = tables.player_seasons.season.values
    possessions = total(tables.player_games.possessions.values.astype(float))
    event_rates = _shrunk_rates(total(tables.word_counts), possessions, seasons, settings.prior_possessions)
    assist_rates = _shrunk_rates(total(tables.assist_counts), total(tables.teammate_made_shots), seasons,
                                 settings.prior_teammate_made_shots)
    assisted_share = _shrunk_rates(total(tables.own_assisted_made_shots), total(tables.own_made_shots), seasons,
                                   settings.prior_own_made_shots)
    matchup_total = total(tables.matchup_possessions)
    shrink = (matchup_total + settings.prior_matchup_possessions)[:, None]
    guarded = total(tables.guarded_sums) / shrink
    pattern = _shrunk_rates(total(tables.guarding_pattern_sums), matchup_total, seasons,
                            settings.prior_matchup_possessions)
    # Square roots even out the noise of rare and common events.
    features = np.hstack([np.sqrt(100 * event_rates), np.sqrt(100 * assist_rates), assisted_share, guarded, pattern])
    if tables.extra_make_names:
        extra = total(tables.extra_make_sums) / (possessions + settings.prior_possessions)[:, None]
        features = np.hstack([features, 100 * extra])
    if tables.opponent_result_names:
        features = np.hstack([features, 100 * total(tables.opponent_result_sums) / shrink])
    return features, possessions


def centre_within_season(features, seasons, weights):
    """Subtract each season's weighted mean; return centred features and the means."""
    centred, means = np.empty_like(features), {}
    for season in np.unique(seasons):
        chosen = seasons == season
        means[season] = np.average(features[chosen], axis=0, weights=weights[chosen])
        centred[chosen] = features[chosen] - means[season]
    return centred, means


def half_season_weights(tables):
    odd = tables.player_games.is_odd_game.values.astype(float)
    return odd, 1 - odd


def split_players(player_ids, shares, seed):
    """Assign whole players (never single seasons) to learn / choose / confirm."""
    unique = np.unique(player_ids)
    order = np.random.default_rng(seed).permutation(len(unique))
    edges = np.cumsum(np.array(shares) * len(unique))
    group = np.searchsorted(edges, order, side="right").clip(0, len(shares) - 1)
    return pd.Series(player_ids).map(dict(zip(unique, group))).values
