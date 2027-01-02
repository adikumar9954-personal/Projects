"""Checks for the style-and-results version. Nothing here feeds back into a choice."""
import numpy as np
import pandas as pd

from data.event_vocabulary import SHOT_ACTIONS
from data.results import OPPONENT_RESULTS, usual_results, _shot_results
from models.learned_distance import squared_distances
from models.style_space import LEARN
from models.validation import _teammate_enrichment, blend_overlap

SHOOTING_KINDS = ("shots at the rim", "other twos", "threes", "free throws")
GUARDED_KINDS = ("opponents' twos when guarded", "opponents' threes when guarded")
MINIMUM_ATTEMPTS = {"shots at the rim": 40, "other twos": 40, "threes": 60, "free throws": 30,
                    "all shots": 150, "opponents' twos when guarded": 100, "opponents' threes when guarded": 80}


def shooting_table(tables, sources):
    """Made, attempted and expected makes per player-season, half season and kind of shot.

    Plain categories used only to describe and test the archetypes, never to find them.
    Expected makes: league average for the same season, shot type and distance; for
    guarded opponents, the shooters' own season averages.
    """
    games = tables.player_games
    index = pd.MultiIndex.from_frame(games[["game_id", "player_id"]])
    events = sources.events
    shots = events[events.actionType.isin(SHOT_ACTIONS) & (events.personId > 0)]
    band = (shots.shotDistance.clip(0, 34) // 2).fillna(-1)
    made = (shots.shotResult == "Made").astype(float)
    expected = made.groupby([shots.season, shots.actionType, shots.subType.fillna(""), band]).transform("mean")
    kind = np.where(shots.actionType == "3pt", "threes", np.where(shots.shotDistance < 5, "shots at the rim", "other twos"))
    parts = [pd.DataFrame({"row": index.get_indexer(pd.MultiIndex.from_arrays([shots.gameId, shots.personId])),
                           "kind": kind, "made": made.values, "expected": expected.values, "attempts": 1.0})]
    free = events[(events.actionType == "freethrow") & (events.personId > 0)]
    made = (free.shotResult == "Made").astype(float)
    parts.append(pd.DataFrame({"row": index.get_indexer(pd.MultiIndex.from_arrays([free.gameId, free.personId])),
                               "kind": "free throws", "made": made.values,
                               "expected": made.groupby(free.season).transform("mean").values, "attempts": 1.0}))
    matchups = sources.matchups
    results = _shot_results(matchups)
    usual = usual_results(matchups)
    keys = pd.MultiIndex.from_arrays([matchups.season, matchups.offensive_player_id])
    rows = index.get_indexer(pd.MultiIndex.from_arrays([matchups.game_id, matchups.defender_id]))
    for position, name in ((0, GUARDED_KINDS[0]), (2, GUARDED_KINDS[1])):
        made_name, missed_name = OPPONENT_RESULTS[position:position + 2]
        accuracy = (usual[made_name] / (usual[made_name] + usual[missed_name])).reindex(keys).fillna(0).values
        attempts = results[:, position] + results[:, position + 1]
        parts.append(pd.DataFrame({"row": rows, "kind": name, "made": results[:, position],
                                   "expected": accuracy * attempts, "attempts": attempts}))
    table = pd.concat(parts)
    table = table[table.row >= 0]
    table["unit"] = games.unit.values[table.row]
    table["half"] = np.where(games.is_odd_game.values[table.row], "odd", "even")
    return table.groupby(["unit", "half", "kind"])[["made", "expected", "attempts"]].sum()


def _by_unit(shooting, kind, size, half=None):
    kinds = SHOOTING_KINDS[:3] if kind == "all shots" else (kind,)
    chosen = shooting[shooting.index.get_level_values("kind").isin(kinds)]
    if half is not None:
        chosen = chosen[chosen.index.get_level_values("half") == half]
    return chosen.groupby("unit").sum().reindex(range(size), fill_value=0.0)


def _nearest_others(points, ids, asked, gallery, count):
    distances = squared_distances(points[asked], points[gallery])
    distances[ids[asked][:, None] == ids[gallery][None]] = np.inf
    return gallery[np.argsort(distances, axis=1)[:, :count]]


def closeness_reflects_results(spaces, tables, shooting, seed, neighbours=10, draws=300):
    """Match players on odd games; do their matches shoot like them in even games?

    `spaces` maps a label to a StyleSpace. Players used to learn the distance are not asked.
    """
    spaces_list, ids = list(spaces.values()), tables.player_seasons.player_id.values
    usable = np.logical_and.reduce([space.fitted & space.halves_reliable for space in spaces_list])
    asked = np.flatnonzero(usable & (spaces_list[0].player_group != LEARN))
    gallery = np.flatnonzero(usable)
    near = {label: _nearest_others(space.odd, ids, asked, gallery, neighbours) for label, space in spaces.items()}
    first, random, result = next(iter(spaces)), np.random.default_rng(seed), {"player_seasons_asked": len(asked)}
    for kind, minimum in MINIMUM_ATTEMPTS.items():
        even = _by_unit(shooting, kind, len(ids), "even")
        extra, attempts = (even.made - even.expected).values, even.attempts.values
        kept = attempts[asked] >= minimum
        own = extra[asked][kept] / attempts[asked][kept]
        theirs = {label: extra[rows[kept]].sum(1) / np.maximum(attempts[rows[kept]].sum(1), 1) for label, rows in near.items()}
        people = ids[asked][kept]
        unique, codes = np.unique(people, return_inverse=True)
        by_label = {label: float(np.corrcoef(own, value)[0, 1]) for label, value in theirs.items()}
        gaps = {label: [] for label in theirs}
        for _ in range(draws):                              # redraw whole players
            weight = np.bincount(random.integers(len(unique), size=len(unique)), minlength=len(unique))[codes]
            drawn = np.repeat(np.arange(len(own)), weight)
            values = {label: np.corrcoef(own[drawn], value[drawn])[0, 1] for label, value in theirs.items()}
            for label in theirs:
                gaps[label].append(values[label] - values[first])
        result[kind] = {"player_seasons": int(kept.sum()), "correlation": by_label,
                        f"gain_over_{first}": {label: [by_label[label] - by_label[first], float(np.std(gaps[label]))]
                                               for label in list(theirs)[1:]}}
    return result


def share_of_distance(space, names):
    """How much average squared distance disappears when a group of measures is blanked out."""
    points, everything = space.full_features[space.fitted], (space.full_features[space.fitted] @ space.projection).var(0).sum()
    groups = {"opponents' twos when guarded": lambda name: name.startswith("opponents' results") and "2pt" in name,
              "opponents' threes when guarded": lambda name: name.startswith("opponents' results") and "3pt" in name,
              "free throws": lambda name: "shoots_free_throw" in name,
              "own shots blocked": lambda name: "is_blocked" in name}
    result = {}
    for label, belongs in groups.items():
        kept = points.copy()
        kept[:, [belongs(name) for name in names]] = 0
        result[label] = float(1 - (kept @ space.projection).var(0).sum() / everything)
    return result


def efficiency(shooting, size):
    """Points per shooting attempt relative to the same shots by an average player, and true shooting."""
    parts = {kind: _by_unit(shooting, kind, size) for kind in SHOOTING_KINDS}
    twos = parts["shots at the rim"] + parts["other twos"]
    shots = twos.attempts + parts["threes"].attempts
    points = 2 * twos.made + 3 * parts["threes"].made + parts["free throws"].made
    extra = (2 * (twos.made - twos.expected) + 3 * (parts["threes"].made - parts["threes"].expected)
             + parts["free throws"].made - parts["free throws"].expected)
    chances = (shots + .44 * parts["free throws"].attempts).clip(lower=1)
    return pd.DataFrame({"true_shooting": points / (2 * chances), "extra_points_per_shot": extra / chances, "shots": shots})


def good_against_bad(blends, efficient, possessions):
    """Does an archetype mean 'efficient' or 'plays a lot' rather than a kind of player?"""
    enough = (efficient.shots >= 200).values
    blends, efficient, minutes = blends[enough], efficient[enough], np.log(possessions[enough])

    def explained(values):
        design = np.column_stack([np.ones(len(blends)), blends[:, 1:]])
        residual = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
        return float(1 - residual.var() / values.var())

    measures = {"extra_points_per_shot": efficient.extra_points_per_shot.values,
                "true_shooting": efficient.true_shooting.values, "log_possessions": minutes}
    return {"player_seasons": int(enough.sum()),
            "share_explained_by_blends": {name: explained(values) for name, values in measures.items()},
            "correlation_by_archetype": {name: [float(np.corrcoef(blends[:, k], values)[0, 1]) for k in range(blends.shape[1])]
                                         for name, values in measures.items()}}


def results_by_archetype(recipes, fitted, shooting, size):
    """Accuracy of the players each archetype is made of. Description only."""
    rows, result = np.flatnonzero(fitted), []
    for recipe in recipes:
        entry = {}
        for kind in SHOOTING_KINDS + GUARDED_KINDS:
            table = _by_unit(shooting, kind, size).iloc[rows]
            attempts = recipe @ table.attempts.values
            entry[kind] = {"accuracy": float(recipe @ table.made.values / attempts),
                           "above_expected": float(recipe @ (table.made - table.expected).values / attempts),
                           "league": float(table.made.sum() / table.attempts.sum())}
        result.append(entry)
    return result


def team_effects_on_defence(space, tables, shooting, blends):
    """Do opponents' results follow the player, or the team he plays for?"""
    seasons = tables.player_seasons.reset_index()[["unit", "season", "player_id", "main_team_id"]]
    pairs = seasons.merge(seasons.assign(season=seasons.season - 1), on=["season", "player_id"], suffixes=("", "_next"))
    pairs = pairs[space.fitted[pairs.unit] & space.fitted[pairs.unit_next]]
    moved = (pairs.main_team_id != pairs.main_team_id_next).values
    twos = _by_unit(shooting, GUARDED_KINDS[0], len(seasons))
    rate = ((twos.made - twos.expected) / twos.attempts.clip(lower=1)).values
    now, later = rate[pairs.unit], rate[pairs.unit_next]
    enough = (twos.attempts.values[pairs.unit] >= 150) & (twos.attempts.values[pairs.unit_next] >= 150)
    names_known = space.fitted & (twos.attempts.values >= 150)
    overlap = blend_overlap(blends[pairs.unit], blends[pairs.unit_next])
    return {"opponents_twos_next_season_correlation": {
                label: {"player_seasons": int((group & enough).sum()),
                        "correlation": float(np.corrcoef(now[group & enough], later[group & enough])[0, 1])}
                for label, group in (("same_team", ~moved), ("changed_team", moved))},
            "blend_overlap_next_season": {"same_team": float(overlap[~moved].mean()), "changed_team": float(overlap[moved].mean())},
            "teammates_alike_in_opponents_twos": _teammate_enrichment(
                rate[names_known][:, None], tables.player_seasons.season.values[names_known],
                tables.player_seasons.main_team_id.values[names_known])}


def compare_with_style_only(blends, other, both_fitted, other_names):
    """Where each style-only archetype went: correlation of blends, and average blend of its purest players."""
    mine, theirs = blends[both_fitted], other[both_fitted]
    count = theirs.shape[1]
    correlations = np.corrcoef(theirs.T, mine.T)[:count, count:]
    leading = theirs.argmax(1)
    purest = [np.argsort(-theirs[:, k])[:60] for k in range(count)]
    return {"style_only_names": list(other_names), "player_seasons": int(both_fitted.sum()),
            "correlation": correlations.tolist(),
            "average_new_blend_of_its_60_purest_players": [mine[rows].mean(0).tolist() for rows in purest],
            "average_new_blend_of_players_led_by_it": [mine[leading == k].mean(0).tolist() for k in range(count)]}


def accurate_and_inaccurate_players(shooting, blends, fitted, minimum_share=.5, minimum_attempts=80):
    """Among players mostly made of the archetype with the most regular three-point shooters: do the most and
    least accurate quarters get different blends, and does their accuracy even last?"""
    odd, even = (_by_unit(shooting, "threes", len(blends), half) for half in ("odd", "even"))
    pure = [(blends[:, k] >= minimum_share) & fitted & (np.minimum(odd.attempts, even.attempts) >= minimum_attempts).values
            for k in range(blends.shape[1])]
    archetype = int(np.argmax([chosen.sum() for chosen in pure]))       # the one with the most such shooters
    rows = np.flatnonzero(pure[archetype])
    first, second = (odd.made / odd.attempts).values[rows], (even.made / even.attempts).values[rows]
    result = {"archetype_position": archetype, "player_seasons": len(rows)}
    for label, chosen in (("most_accurate_quarter", first >= np.quantile(first, .75)),
                          ("least_accurate_quarter", first <= np.quantile(first, .25))):
        result[label] = {"odd_games": float(first[chosen].mean()), "even_games": float(second[chosen].mean()),
                         "average_blend": blends[rows][chosen].mean(0).tolist()}
    return result
