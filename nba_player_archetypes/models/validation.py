"""Every test in reports/validation_checks.json. Nothing here feeds back into a choice."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from models.archetypal_analysis import DistanceSpace, fit_archetypes, match_archetypes
from models.archetype_count import blends_from_distances
from models.learned_distance import self_identification, squared_distances
from models.player_profiles import build_profiles, half_season_weights
from models.style_space import CONFIRM


def blend_overlap(first, second):
    """1 means identical blends, 0 means nothing in common."""
    return 1 - np.abs(first - second).sum(1) / 2


def _agreement(first, second, seed):
    shuffled = np.random.default_rng(seed).permutation(len(second))
    return {"pairs": len(first),
            "average_blend_overlap": float(blend_overlap(first, second).mean()),
            "average_overlap_of_random_pairs": float(blend_overlap(first, second[shuffled]).mean()),
            "same_leading_archetype_share": float((first.argmax(1) == second.argmax(1)).mean()),
            "random_pairs_same_leading_archetype_share": float((first.argmax(1) == second[shuffled].argmax(1)).mean()),
            "correlation_by_archetype": [float(np.corrcoef(first[:, k], second[:, k])[0, 1]) for k in range(first.shape[1])]}


def self_identification_tests(space, tables):
    reliable = space.halves_reliable
    chosen = (space.player_group == CONFIRM)[reliable]
    arguments = (space.odd_features[reliable], space.even_features[reliable], space.projection, space.season[reliable], chosen)
    return {"among_all_players_of_the_season": self_identification(*arguments),
            "among_teammates_only": self_identification(*arguments, groups=tables.player_seasons.main_team_id.values[reliable])}


def blend_agreement_tests(space, tables, place, seed):
    halves = space.halves_reliable
    held_out = halves & (space.player_group == CONFIRM)
    seasons = tables.player_seasons.reset_index()[["unit", "season", "player_id"]][space.fitted]
    following = seasons.assign(season=seasons.season - 1)
    pairs = seasons.merge(following, on=["season", "player_id"], suffixes=("", "_next"))
    blends = place(space.full)
    return {"odd_versus_even_games_all_players": _agreement(place(space.odd[halves]), place(space.even[halves]), seed),
            "odd_versus_even_games_players_not_used_for_learning": _agreement(place(space.odd[held_out]), place(space.even[held_out]), seed),
            "consecutive_seasons": _agreement(blends[pairs.unit.values], blends[pairs.unit_next.values], seed)}


def leave_season_out(space, count, blends, season, settings):
    kept = space.fitted & (space.season != season)
    everyone = space.full[space.fitted]
    distance_space = DistanceSpace(squared_distances(space.full[kept]))
    fit, _ = fit_archetypes(distance_space, count, settings.random_starts_per_count, settings.random_seed)
    placed = blends_from_distances(distance_space, space.full[kept], fit.archetype_coordinates, everyone)
    order, matched = match_archetypes(blends, placed)
    left_out = space.season[space.fitted] == season
    return {"season_left_out": int(season), "matched_correlations": matched.tolist(), "average": float(matched.mean()),
            "worst": float(matched.min()),
            "blend_overlap_for_the_left_out_season": float(blend_overlap(blends[left_out], placed[left_out][:, order]).mean())}


def nearest_neighbours(points, player_ids, count, gallery_points=None, gallery_ids=None):
    """Nearest other players in the gallery; each appears once, at his closest season."""
    gallery_points = points if gallery_points is None else gallery_points
    gallery_ids = player_ids if gallery_ids is None else gallery_ids
    distances = np.sqrt(squared_distances(points, gallery_points))
    rows, values = np.empty((len(points), count), int), np.empty((len(points), count))
    for row in range(len(points)):
        seen, kept = {player_ids[row]}, []
        for other in np.argsort(distances[row], kind="stable"):
            if gallery_ids[other] not in seen:
                seen.add(gallery_ids[other])
                kept.append(other)
                if len(kept) == count:
                    break
        rows[row], values[row] = kept, distances[row, kept]
    return rows, values


def _teammate_enrichment(points, seasons, teams, count=10):
    shares, expected = [], []
    for season in np.unique(seasons):
        members = np.flatnonzero(seasons == season)
        distances = squared_distances(points[members])
        np.fill_diagonal(distances, np.inf)
        nearest = np.argsort(distances, axis=1)[:, :count]
        same = teams[members][:, None] == teams[members][None]
        np.fill_diagonal(same, False)
        shares.append(np.take_along_axis(same, nearest, 1).mean(1))
        expected.append(same.sum(1) / (len(members) - 1))
    share, chance = float(np.concatenate(shares).mean()), float(np.concatenate(expected).mean())
    return {"teammate_share_of_ten_nearest": share, "expected_by_chance": chance, "ratio": share / chance}


def contamination_tests(space, tables, settings, home_games):
    fitted = space.fitted
    seasons, teams = space.season[fitted], tables.player_seasons.main_team_id.values[fitted]
    result = {"teammates_all_games": _teammate_enrichment(space.full[fitted], seasons, teams)}
    # A home scorekeeper touches home games only, so his habits show up as extra
    # similarity between teammates at home compared with on the road.
    means = np.stack([space.season_means[season] for season in space.season])
    for label, weights in (("teammates_home_games_only", home_games), ("teammates_road_games_only", 1 - home_games)):
        features, _ = build_profiles(tables, settings, weights.astype(float))
        result[label] = _teammate_enrichment(((features - means) @ space.projection)[fitted], seasons, teams)

    ids = tables.player_seasons.player_id.values[fitted]
    neighbours, _ = nearest_neighbours(space.full[fitted], ids, 10)
    log_possessions = np.log(space.possessions[fitted])
    random = np.random.default_rng(settings.random_seed).integers(len(ids), size=neighbours.shape)
    result["playing_time"] = {
        "correlation_of_log_possessions_with_neighbours_average": float(np.corrcoef(log_possessions, log_possessions[neighbours].mean(1))[0, 1]),
        "typical_log_possession_gap_to_neighbours": float(np.abs(log_possessions[:, None] - log_possessions[neighbours]).mean()),
        "typical_log_possession_gap_to_random_players": float(np.abs(log_possessions[:, None] - log_possessions[random]).mean())}
    same_season = (seasons[neighbours] == seasons[:, None]).mean()
    expected = np.mean([(seasons == season).mean() for season in seasons])
    result["season"] = {"same_season_share_of_ten_nearest": float(same_season), "expected_by_chance": float(expected)}
    return result


def discreteness_tests(space, blends, explained_share, count, settings):
    """Compare with a smooth cloud that has the same spread in every direction but no groups."""
    points = DistanceSpace(squared_distances(space.full[space.fitted])).coordinates
    random = np.random.default_rng(settings.random_seed)
    values, vectors = np.linalg.eigh(np.cov(points.T))
    smooth = random.normal(size=points.shape) * np.sqrt(np.maximum(values, 0)) @ vectors.T

    def silhouettes(cloud):
        return {str(groups): float(silhouette_score(cloud, KMeans(groups, n_init=5, random_state=0).fit_predict(cloud)))
                for groups in (2, 3, 4, 6, 8, 10)}

    smooth_fit, _ = fit_archetypes(DistanceSpace(squared_distances(smooth)), count, 5, settings.random_seed)
    return {"group_separation_players": silhouettes(points), "group_separation_smooth_cloud": silhouettes(smooth),
            "how_to_read": "silhouette: near 1 means separate groups, near 0 means none; above about 0.5 is usually called clear",
            "explained_share_players": float(explained_share), "explained_share_smooth_cloud": float(smooth_fit.explained_share),
            "share_of_players_above_80_percent_one_archetype": float((blends.max(1) > 0.8).mean()),
            "share_of_players_with_no_archetype_above_50_percent": float((blends.max(1) < 0.5).mean()),
            "average_effective_number_of_archetypes_per_player": float((1 / (blends ** 2).sum(1)).mean())}


def small_sample_bias_test(space, tables, place, settings, target_possessions=1200, draws=5):
    """Give heavy-minute players only a few of their games. Do their blends drift one way?"""
    games = tables.player_games
    heavy = space.fitted & (space.possessions >= 4000)
    means = np.stack([space.season_means[season] for season in space.season])
    full_blends = place(space.full)[heavy]
    shift, overlap = [], []
    for draw in range(draws):
        random = np.random.default_rng([settings.random_seed, draw])
        keep = random.random(len(games)) < (target_possessions / space.possessions)[games.unit.values].clip(0, 1)
        features, _ = build_profiles(tables, settings, keep.astype(float))
        blends = place((features - means) @ space.projection)[heavy]
        shift.append((blends - full_blends).mean(0))
        overlap.append(blend_overlap(blends, full_blends).mean())
    return {"player_seasons": int(heavy.sum()), "games_kept_worth_possessions": target_possessions,
            "average_blend_shift_by_archetype": np.mean(shift, 0).tolist(), "average_blend_overlap": float(np.mean(overlap))}


def starting_test(space, tables, place, settings, minimum_possessions=700):
    """Does the same player look different in games he starts and games he comes off the bench?

    Compared with a random split of the same player's games into two sets of the same sizes.
    """
    games = tables.player_games
    unit, started = games.unit.values, games.started.values
    possessions, size = games.possessions.values.astype(float), len(tables.player_seasons)
    both = ((np.bincount(unit, possessions * started, size) >= minimum_possessions)
            & (np.bincount(unit, possessions * ~started, size) >= minimum_possessions))
    random = np.random.default_rng(settings.random_seed)
    shuffled = np.empty(len(games), bool)
    shuffled[np.lexsort((random.random(len(games)), unit))] = started[np.argsort(unit, kind="stable")]
    means = np.stack([space.season_means[season] for season in space.season])
    typical_gap = 2 * space.full[space.fitted].var(0).sum()

    def compare(flags):
        points = [((build_profiles(tables, settings, weights.astype(float))[0] - means) @ space.projection)[both]
                  for weights in (flags, ~flags)]
        blends = [place(side) for side in points]
        return {"squared_distance_relative_to_two_random_players": float(((points[0] - points[1]) ** 2).sum(1).mean() / typical_gap),
                "average_blend_overlap": float(blend_overlap(*blends).mean()),
                "average_blend_shift_by_archetype": (blends[0] - blends[1]).mean(0).tolist()}

    return {"player_seasons": int(both.sum()), "started_versus_bench_games": compare(started),
            "random_split_of_the_same_games": compare(shuffled)}


def playing_time_by_archetype(space, blends):
    """Average season possessions of the players each archetype is made of."""
    possessions = space.possessions[space.fitted]
    return {"average_possessions_weighted_by_blend": ((blends * possessions[:, None]).sum(0) / blends.sum(0)).tolist(),
            "average_possessions_all_players": float(possessions.mean())}


def result_leakage_tests(space, tables, sources, settings):
    """If a player simply shot better in one half than the other, does his profile move?

    Shooting luck is make rate minus what shot type and distance predict, so that taking
    more dunks does not count as luck.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import cross_val_predict
    from data.player_game_tables import sum_by_player_season
    from models.player_profiles import feature_names

    games, reliable = tables.player_games, space.halves_reliable
    halves = half_season_weights(tables)
    shots = sources.events[sources.events.actionType.isin(["2pt", "3pt"])]
    made = (shots.shotResult == "Made").astype(float)
    band = (shots.shotDistance.clip(0, 34) // 2).fillna(-1)
    surplus = made - made.groupby([shots.season, shots.actionType, shots.subType.fillna(""), band]).transform("mean")
    index = pd.MultiIndex.from_frame(games[["game_id", "player_id"]])
    rows = index.get_indexer(pd.MultiIndex.from_arrays([shots.gameId, shots.personId]))
    own_surplus = np.bincount(rows[rows >= 0], surplus.values[rows >= 0], minlength=len(games))
    own_attempts = np.bincount(rows[rows >= 0], minlength=len(games)).astype(float)
    team = [games.game_id.values, games.team_id.values]
    mates_surplus = pd.Series(own_surplus).groupby(team).transform("sum").values - own_surplus
    mates_attempts = pd.Series(own_attempts).groupby(team).transform("sum").values - own_attempts

    def change(top, bottom):
        half = [sum_by_player_season(tables, top, weights) / np.maximum(sum_by_player_season(tables, bottom, weights), 1e-9)
                for weights in halves]
        return (half[0] - half[1])[reliable]

    own_luck, mates_luck = change(own_surplus, own_attempts), change(mates_surplus, mates_attempts)
    feature_change = (space.odd_features - space.even_features)[reliable]
    learned = feature_change @ space.projection
    random = np.random.default_rng(settings.random_seed)

    def held_out_prediction(target):
        scaled = learned / learned.std(0).clip(1e-12)
        return float(np.corrcoef(cross_val_predict(RidgeCV(np.logspace(1, 6, 11)), scaled, target, cv=5), target)[0, 1])

    varying = feature_change.std(0) > 0
    names = np.array(feature_names(tables))[varying]
    correlations = pd.Series(np.corrcoef(feature_change[:, varying].T, own_luck)[-1, :-1], index=names)
    strongest = correlations.reindex(correlations.abs().sort_values(ascending=False).index)[:8]
    shuffled = np.mean([np.abs(np.corrcoef(feature_change[:, varying].T, random.permutation(own_luck))[-1, :-1]).max() for _ in range(20)])
    assists = np.asarray(tables.assist_counts.sum(1)).ravel()
    possessions = games.possessions.values.astype(float)
    return {
        "question": "correlation between change in shooting luck and change in profile, odd to even games; near 0 means results do not leak",
        "player_seasons": int(reliable.sum()),
        "strongest_features_with_own_shooting_luck": strongest.to_dict(),
        "largest_feature_correlation_if_unrelated": float(shuffled),
        "own_shooting_luck_predicted_from_profile_change": held_out_prediction(own_luck),
        "teammates_shooting_luck_predicted_from_profile_change": held_out_prediction(mates_luck),
        "shuffled_luck_predicted_from_profile_change": held_out_prediction(random.permutation(own_luck)),
        "teammates_luck_with_assists_per_possession_not_used": float(np.corrcoef(mates_luck, change(assists, possessions))[0, 1]),
        "teammates_luck_with_share_of_teammates_makes_used": float(np.corrcoef(mates_luck, change(assists, tables.teammate_made_shots))[0, 1]),
    }


def matchup_direction_test(sources):
    """The offensive player's column must track his own shots, the defender's his blocks."""
    shots = sources.events[sources.events.actionType.isin(["2pt", "3pt"])]
    attempts = shots.groupby(["gameId", "personId"]).size()
    blocks = shots[shots.blockPersonId > 0].groupby(["gameId", "blockPersonId"]).size()

    def correlation(actual, column, value):
        table = pd.concat([actual, sources.matchups.groupby(["game_id", column])[value].sum()], axis=1).fillna(0)
        return float(np.corrcoef(table.values.T)[0, 1])

    result = {f"{value} vs own {label}, {column}": correlation(actual, column, value)
              for value, label, actual in (("matchup_field_goals_attempted", "attempts", attempts), ("matchup_blocks", "blocks", blocks))
              for column in ("offensive_player_id", "defender_id")}
    result["conclusion"] = "source column person_id is the offensive player; matchups_person_id is the defender"
    result["nonzero_switches_on"] = int((sources.matchups.switches_on != 0).sum())
    result["nonzero_matchup_potential_assists"] = int((sources.matchups.matchup_potential_assists != 0).sum())
    return result
