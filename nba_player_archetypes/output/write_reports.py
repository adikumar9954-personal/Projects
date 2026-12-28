"""Write every file in reports/ from the saved stages."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from models.learned_distance import squared_distances
from models.player_profiles import feature_names
from models.results_checks import compare_with_style_only
from models.validation import blend_overlap, nearest_neighbours
from output.archetype_names import NAMES_BY_ANCHOR_PLAYER_SEASON, NAMES_WITH_RESULTS_BY_ANCHOR_PLAYER_SEASON
from output.plain_language import describe_feature
from output.report_page import write_report_page

REQUESTED_PLAYERS = ["Victor Wembanyama", "Stephen Curry", "Nikola Jokić", "Rudy Gobert", "Luka Dončić",
                     "Draymond Green", "Alex Caruso", "Duncan Robinson"]


def season_label(season):
    return f"{season}-{(season + 1) % 100:02d}"


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), 5) if np.isfinite(value) else None
    return value


def closest_players(final, fitted_rows, players, count):
    """Player-seasons nearest each archetype, one season per player."""
    distances = np.sqrt(squared_distances(final["fit"].archetype_coordinates, final["distance_space"].coordinates))
    result = []
    for row in distances:
        seen, kept = set(), []
        for position in np.argsort(row):
            player = players.iloc[fitted_rows[position]]
            if player.player_id not in seen:
                seen.add(player.player_id)
                kept.append({"full_name": player.full_name, "season": int(player.season), "distance": float(row[position])})
            if len(kept) == count:
                break
        result.append(kept)
    return result


def archetype_evidence(tables, space, final, cell_feet, more=10, less=5):
    """Features that most separate each archetype from the average fitted player."""
    names = np.array(feature_names(tables))
    fitted, reliable = space.fitted, space.halves_reliable
    spread = space.full_features[fitted].std(0)
    odd, even = space.odd_features[reliable], space.even_features[reliable]
    # Weight by split-half reliability so noisy features cannot head a list.
    reliability = np.array([np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else 0 for a, b in zip(odd.T, even.T)]).clip(0)
    average = space.full_features[fitted].mean(0)
    raw = space.raw_features[fitted]
    is_rate = np.array([name.startswith(("rate:", "share of teammates'")) for name in names])
    result = []
    for recipe in final["fit"].archetype_recipes:
        difference = (recipe @ space.full_features[fitted] - average) / np.where(spread > 0, spread, 1)
        score = difference * reliability

        def describe(index):
            entry = {"feature": names[index], "plain": describe_feature(names[index], cell_feet),
                     "standard_deviations_from_average": float(difference[index])}
            values = raw[:, index] ** 2 if is_rate[index] else raw[:, index]
            mine, league = float(recipe @ values), float(values.mean())
            if is_rate[index]:
                entry["times_average"] = mine / league
            elif names[index].startswith("share of own"):
                entry["share"], entry["average_share"] = mine, league
            return entry

        order = np.argsort(-score)
        result.append({"more": [describe(i) for i in order[:more]], "less": [describe(i) for i in order[::-1][:less]]})
    return result


def evidence_text(entry):
    if "times_average" in entry:
        return f"{entry['plain']} ({entry['times_average']:.1f}x average)"
    if "share" in entry:
        return f"{entry['plain']} ({entry['share']:.0%} vs {entry['average_share']:.0%})"
    return f"{entry['plain']} ({entry['standard_deviations_from_average']:+.1f} SD)"


def name_archetypes(closest_rows, players, names_by_anchor=NAMES_BY_ANCHOR_PLAYER_SEASON):
    names = []
    for index, rows in enumerate(closest_rows):
        near = {(players.full_name.iloc[row], int(players.season.iloc[row])) for row in rows}
        found = [name for anchor, name in names_by_anchor.items() if anchor in near]
        names.append(found[0] if len(found) == 1 else f"Archetype {index + 1}")
    return names if len(set(names)) == len(names) else [f"Archetype {index + 1}" for index in range(len(names))]


def compare_with_runner_up(count_result, runner_up, blends, names, players, fitted_rows, distance_space):
    """How the next-best number of archetypes differs from the chosen one."""
    if runner_up is None:
        return None
    other = count_result["references"][runner_up][0]
    correlations = np.corrcoef(blends.T, other.blends.T)[:len(names), len(names):]
    rows, columns = linear_sum_assignment(-correlations)
    extra = [column for column in range(runner_up) if column not in columns]
    closest = closest_players({"fit": other, "distance_space": distance_space}, fitted_rows, players, 10)
    return {"number": runner_up,
            "matched_blend_correlation": {names[row]: float(correlations[row, column]) for row, column in zip(rows, columns)},
            "matched_closest_players": {names[row]: [f"{p['full_name']} ({season_label(p['season'])})" for p in closest[column]]
                                        for row, column in zip(rows, columns)},
            "archetypes_without_a_match": [{"average_share": float(other.blends[:, column].mean()),
                                            "closest_players": [f"{p['full_name']} ({season_label(p['season'])})" for p in closest[column]]}
                                           for column in extra]}


def closest_fifteen(final, fitted_rows):
    distances = squared_distances(final["fit"].archetype_coordinates, final["distance_space"].coordinates)
    return [fitted_rows[np.argsort(row)[:15]] for row in distances]


def results_section(saved, style, players, names, blends, space):
    """What makes and misses changed, compared with the style-only archetypes."""
    other, other_space = style.load("final"), style.load("space")
    other_names = name_archetypes(closest_fifteen(other, np.flatnonzero(other_space.fitted)), players)
    both = space.fitted & other_space.fitted
    # What the new blend would be if style alone decided it; the gap is what results did.
    link = np.linalg.lstsq(other["blends"][both], blends[both], rcond=None)[0]
    expected = np.maximum(other["blends"] @ link, 0)
    expected /= expected.sum(1, keepdims=True)
    changed = 1 - blend_overlap(blends, expected)
    changers, seen = [], set()
    for row in np.argsort(-np.where(both & (space.possessions >= 4000), changed, -1)):
        if players.player_id[row] in seen:
            continue
        seen.add(players.player_id[row])
        gap = blends[row] - expected[row]
        changers.append({"full_name": players.full_name[row], "season": season_label(int(players.season[row])),
                         "share_changed": float(changed[row]), "more": names[gap.argmax()], "more_by": float(gap.max()),
                         "less": names[gap.argmin()], "less_by": float(-gap.min())})
        if len(changers) == 12:
            break
    comparison = compare_with_style_only(blends, other["blends"], both, other_names)
    comparison["average_share_of_blend_changed_by_results"] = float(changed[both].mean())
    comparison["most_changed_players"] = changers
    return {**saved.load("results_checks"), "compared_with_style_only": comparison}


def write_ratings(rated, table, players, directory):
    """One row per player-season beside the blends; returns what the page needs."""
    ratings, half = rated["ratings"], rated["half_believed_at"]
    output = table[["season", "player_id", "full_name"]].copy()
    output["seasons_covered"] = rated["seasons_covered"]
    for name, rating in ratings.items():
        output[f"{name}: rating"] = rating.rating.round(2)
        output[f"{name}: low"], output[f"{name}: high"] = rating.low.round(2), rating.high.round(2)
        output[f"{name}: attempts"] = rating.attempts
        output[f"{name}: clearly different from average"] = rating.clearly_different
    output.to_csv(directory / "player_results_ratings.csv", index=False)
    rated["by_season"].to_csv(directory / "player_results_by_season.csv", index=False)
    summary = {
        "unit": "points per 100 attempts above an average player on the same shots; plus is always good, also on defence",
        "seasons_covered": "the season named and the two before it (data starts in 2020-21), every attempt counting equally",
        "clearly_different_share_of_seasons_with_enough_attempts": {
            name: float(rating.clearly_different[rating.attempts >= half[name]].mean()) for name, rating in ratings.items()},
        "checks": rated["checks"]}
    (directory / "results_ratings_checks.json").write_text(json.dumps(_json_ready(summary), indent=1, ensure_ascii=False, allow_nan=False))
    return {"names": list(ratings), "half_believed_at": [round(half[name]) for name in ratings], "summary": _json_ready(summary),
            # Per player-season: rating, half the width of its range (tenths of a point), attempts, clearly different.
            "seasons_covered": [int(count) for count in rated["seasons_covered"]],
            "rows": [[[int(round(10 * r.rating[i])), int(round(5 * (r.high[i] - r.low[i]))), int(r.attempts[i]), int(r.clearly_different[i])]
                      for r in ratings.values()] for i in range(len(players))]}


def write_reports(saved, settings, full_names, directory, style=None):
    tables, space, final = saved.load("tables"), saved.load("space"), saved.load("final")
    count_result, checks = saved.load("count"), saved.load("checks")
    null, sensitivity, redraws = saved.load("null"), saved.load("sensitivity"), saved.load("redraws")
    players = tables.player_seasons.copy()
    players["full_name"] = players.player_id.map(full_names).fillna("unknown")
    fitted_rows = np.flatnonzero(space.fitted)
    cell_feet = settings.events.location_cell_feet

    with_results = settings.events.include_results
    names = name_archetypes(closest_fifteen(final, fitted_rows), players,
                            NAMES_WITH_RESULTS_BY_ANCHOR_PLAYER_SEASON if with_results else NAMES_BY_ANCHOR_PLAYER_SEASON)
    closest = closest_players(final, fitted_rows, players, 12)
    evidence = archetype_evidence(tables, space, final, cell_feet)
    blends = final["blends"]

    table = pd.DataFrame({"season": players.season.map(season_label), "player_id": players.player_id,
                          "full_name": players.full_name,
                          "offensive_plus_defensive_possessions": players.possessions.astype(int)})
    for index, name in enumerate(names):
        table[name] = blends[:, index].round(4)
    table["blend_uncertainty"] = final["uncertainty"].round(4)
    table["used_to_find_archetypes"] = space.fitted
    table.to_csv(directory / "player_archetype_blends.csv", index=False)

    average_share = blends[space.fitted].mean(0)
    pd.DataFrame([{
        "archetype": name, "average_share_of_a_player": round(float(average_share[index]), 4),
        "events_more_than_average": "; ".join(evidence_text(entry) for entry in evidence[index]["more"]),
        "events_less_than_average": "; ".join(evidence_text(entry) for entry in evidence[index]["less"]),
        "closest_players": "; ".join(f"{p['full_name']} ({season_label(p['season'])})" for p in closest[index]),
    } for index, name in enumerate(names)]).to_csv(directory / "archetype_descriptions.csv", index=False)

    points = space.full
    ids = players.player_id.values
    rows, distances = nearest_neighbours(points, ids, 10, points[space.fitted], ids[space.fitted])
    neighbour_rows = fitted_rows[rows]
    repeat = np.repeat(np.arange(len(players)), 10)
    pd.DataFrame({
        "season": players.season.map(season_label).values[repeat], "player_id": ids[repeat],
        "full_name": players.full_name.values[repeat], "closeness_rank": np.tile(np.arange(1, 11), len(players)),
        "closest_player_id": ids[neighbour_rows.ravel()], "closest_full_name": players.full_name.values[neighbour_rows.ravel()],
        "closest_season": players.season.map(season_label).values[neighbour_rows.ravel()],
        "distance": distances.ravel().round(4),
        "used_to_find_archetypes": space.fitted[repeat],
    }).to_csv(directory / "nearest_players.csv", index=False)

    leakage = tables.result_leakage
    chosen, curve = count_result["chosen"], count_result["curve"]
    votes = count_result["votes"]
    others = votes.drop(count_result["used"], errors="ignore")
    count_summary = {
        "chosen": count_result["used"], "passed_the_rule": chosen is not None,
        "share_of_bootstrap_votes": {str(k): float(v) for k, v in votes.items()},
        "clear_winner": bool(votes.get(count_result["used"], 0) >= settings.clear_winner_share),
        "runner_up": int(others.index[0]) if len(others) else None,
        "runner_up_compared": compare_with_runner_up(count_result, int(others.index[0]) if len(others) else None,
                                                     blends[space.fitted], names, players, fitted_rows, final["distance_space"]),
        "curve": curve.reset_index().to_dict("records")}
    requested = [{"season": season_label(int(players.season[row])), "full_name": players.full_name[row],
                  "possessions": int(players.possessions[row]), "uncertainty": float(final["uncertainty"][row]),
                  "blend": dict(zip(names, blends[row]))}
                 for name in REQUESTED_PLAYERS for row in np.flatnonzero((players.full_name == name).values)]
    everything = {
        "archetype_order": names,
        "counts": {"player_seasons": len(players), "used_to_find_archetypes": int(space.fitted.sum()),
                   "distinct_players_used": int(players.player_id[space.fitted].nunique()),
                   "minimum_possessions": space.minimum_possessions,
                   "features": space.full_features.shape[1], "event_words": len(tables.word_names) + len(tables.assist_word_names)},
        "distance_candidates": {"chosen": space.distance_name, "scores": space.candidate_scores.to_dict("records")},
        "possession_threshold": {"rule": f"full-season reliability at least {settings.required_reliability}",
                                 "curve_possessions_reliability": space.reliability_curve},
        "number_of_archetypes": count_summary,
        "random_starts": {"explained_share_best": max(final["starts"]), "explained_share_worst": min(final["starts"]),
                          "agreement_between_independent_batches": final["start_agreement"]},
        **checks,
        "null_comparison": {
            "what": "words shuffled between players within season; each player's event totals and each word's league frequency kept; opponents shuffled within game",
            "self_identification": null["self_identification"], "chosen_number": null["chosen"],
            "curve": null["curve"].reset_index().to_dict("records")},
        "sensitivity": sensitivity,
        "distance_relearned_from_other_players": {
            "note": "added after the first results; not part of the rule that chose the number of archetypes",
            "runs": redraws},
        "event_word_result_leakage": {
            "rule": f"merge into the parent when make rate differs from same shot type and distance by more than {settings.events.maximum_make_rate_gap}",
            "changed": leakage[leakage.action != "kept"].to_dict("records"),
            "kept": leakage[leakage.action == "kept"].to_dict("records"),
            "left_out_by_design": ["shotResult, points, scores, percentages", "defensivegoaltending tag (makes only)",
                                   "free-throw counts on fouls (reveal make or miss)", "all free throws (their number depends on the shot)",
                                   "being blocked (misses only)", "rebounds of one's own miss (misses only)"]},
        "requested_players": requested,
    }
    if with_results:                       # nothing is left out for revealing a make
        everything.pop("event_word_result_leakage")
        everything["makes_and_misses"] = results_section(saved, style, players, names, blends, space)
    everything = _json_ready(everything)
    (directory / "validation_checks.json").write_text(json.dumps(everything, indent=1, ensure_ascii=False, allow_nan=False))

    # Two directions that keep the most distance; only a picture.
    space_points = final["distance_space"]
    values = (space_points.coordinates ** 2).sum(0)
    top = np.argsort(-values)[:2]
    page = {
        "names": names, "evidence": _json_ready(evidence), "closest": [[{"n": p["full_name"], "s": season_label(p["season"])} for p in group] for group in closest],
        "average_share": _json_ready(average_share), "checks": everything,
        "map_share": float(values[top].sum() / values.sum()),
        "map_players": space_points.coordinates[:, top].round(3).tolist(),
        "map_archetypes": final["fit"].archetype_coordinates[:, top].round(3).tolist(),
        "players": [[row.full_name, int(row.season), int(row.possessions), [int(round(100 * w)) for w in blends[i]],
                     int(round(100 * final["uncertainty"][i])), int(space.fitted[i])]
                    for i, row in enumerate(players.itertuples())]}
    if not with_results:
        page["ratings"] = write_ratings(saved.load("ratings"), table, players, directory)
    write_report_page(page, directory / "player_archetypes_report.html")
