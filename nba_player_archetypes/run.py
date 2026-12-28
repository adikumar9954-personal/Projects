"""Reproduce every report from data/cache/.

    python run.py                          everything (about an hour on 4 cores)
    python run.py --stages reports         only rewrite the reports from saved stages
    python run.py --include-results        archetypes from style and shot results together;
                                           needs the saved stages of the style-only run
"""
import argparse
import os
import pickle
import time
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")  # parallelism is by independent job instead

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from config import PROJECT_DIRECTORY, REPORTS_DIRECTORY, RESULTS_REPORTS_DIRECTORY, SEASONS, Settings
from data.load_sources import load_player_names
from data.player_game_tables import build_player_game_tables, load_sources
from data.results import ENCODINGS
from models import results_checks, results_ratings, validation
from models.archetypal_analysis import DistanceSpace, fit_archetypes, match_archetypes
from models.archetype_count import FittedPlayers, blends_from_distances, choose_count
from models.learned_distance import squared_distances
from models.player_profiles import build_profiles, feature_names
from models.style_space import build_style_space

STAGES = ("sources", "tables", "count", "final", "checks", "null", "sensitivity", "redraws", "ratings", "reports")
NULL_SEED = 1
SHUFFLED_RESULTS_SEED = 2


class SavedStages:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def save(self, name, value):
        with open(self.directory / f"{name}.pickle", "wb") as file:
            pickle.dump(value, file, protocol=5)

    def load(self, name):
        with open(self.directory / f"{name}.pickle", "rb") as file:
            return pickle.load(file)


def fit_final(tables, settings, count_result, space):
    """Best of many starts at the chosen number, then place everyone with uncertainty."""
    count = count_result["used"]
    fitted_points = space.full[space.fitted]
    distance_space = DistanceSpace(squared_distances(fitted_points))
    batches = Parallel(settings.parallel_workers)(
        delayed(fit_archetypes)(distance_space, count, settings.random_starts // settings.parallel_workers,
                                settings.random_seed + 1000 * batch)
        for batch in range(settings.parallel_workers))
    fit = max((batch[0] for batch in batches), key=lambda candidate: candidate.explained_share)
    starts = [share for _, shares in batches for share in shares]
    order = np.argsort(-fit.blends.mean(0))  # most common archetype first
    fit.archetype_coordinates, fit.archetype_recipes, fit.blends = (
        fit.archetype_coordinates[order], fit.archetype_recipes[order], fit.blends[:, order])
    start_agreement = [float(match_archetypes(fit.blends, batch[0].blends)[1].mean()) for batch in batches]

    def place(points):
        return blends_from_distances(distance_space, fitted_points, fit.archetype_coordinates, points)

    blends = place(space.full)
    means = np.stack([space.season_means[season] for season in space.season])
    games = tables.player_games
    movement, count_bootstraps = np.zeros(len(blends)), settings.game_bootstraps
    random = np.random.default_rng(settings.random_seed)
    for _ in range(count_bootstraps):
        # Poisson(1) weights resample games.
        features, _ = build_profiles(tables, settings, random.poisson(1, len(games)).astype(float))
        movement += np.abs(place((features - means) @ space.projection) - blends).sum(1) / 2 / count_bootstraps
    return {"fit": fit, "starts": starts, "start_agreement": start_agreement, "distance_space": distance_space,
            "blends": blends, "uncertainty": movement}


def tables_with_encoding(encoding, saved, settings):
    settings = settings.with_events(results_encoding=encoding)
    tables = build_player_game_tables(saved.load("sources"), settings)
    return tables, build_style_space(tables, settings).candidate_scores


def choose_results_encoding(saved, settings):
    """The same rule that picks the distance also picks how makes and misses are written down."""
    built = Parallel(2)(delayed(tables_with_encoding)(encoding, saved, settings) for encoding in ENCODINGS)
    rates = {encoding: float(scores[scores.players == "choose"].rate.max()) for encoding, (_, scores) in zip(ENCODINGS, built)}
    chosen = max(ENCODINGS, key=rates.get)         # a tie goes to the first
    saved.save("encoding", {"chosen": chosen, "self_identification_of_choosing_players": rates})
    return built[ENCODINGS.index(chosen)][0]


def run_results_checks(saved, style, settings, count_result, space, final):
    """Do makes and misses matter, are they skill, and is an archetype only 'good player'?"""
    tables, sources = saved.load("tables"), saved.load("sources")
    style_space, style_final = style.load("space"), style.load("final")
    if not tables.player_seasons.equals(style.load("tables").player_seasons):
        raise ValueError("the style-only run covers other player-seasons; rerun it")
    dealt = settings.with_events(shuffle_results_seed=SHUFFLED_RESULTS_SEED)
    shuffled_tables = build_player_game_tables(sources, dealt)
    shuffled_space = build_style_space(shuffled_tables, dealt, None, space.minimum_possessions)
    shooting = results_checks.shooting_table(tables, sources)
    size, fitted = len(tables.player_seasons), space.fitted
    efficient = results_checks.efficiency(shooting, size)
    spaces = {"style_only": style_space, "style_and_shuffled_results": shuffled_space, "style_and_results": space}
    return {
        "encoding": saved.load("encoding"),
        "closeness_reflects_results": results_checks.closeness_reflects_results(spaces, tables, shooting, settings.random_seed),
        "self_identification_held_out": {label: validation.self_identification_tests(each, tables)["among_all_players_of_the_season"]
                                         for label, each in spaces.items()},
        "share_of_distance_removed_without": results_checks.share_of_distance(space, feature_names(tables)),
        "good_against_bad": {
            "style_and_results": results_checks.good_against_bad(final["blends"][fitted], efficient[fitted], space.possessions[fitted]),
            "style_only": results_checks.good_against_bad(style_final["blends"][fitted], efficient[fitted], space.possessions[fitted])},
        "results_by_archetype": results_checks.results_by_archetype(final["fit"].archetype_recipes, fitted, shooting, size),
        "accurate_and_inaccurate_players": results_checks.accurate_and_inaccurate_players(shooting, final["blends"], fitted),
        "team_effects_on_defence": results_checks.team_effects_on_defence(space, tables, shooting, final["blends"]),
    }


def run_ratings(tables, sources, blends, settings):
    """How well each player shoots and defends shots, kept apart from the archetypes."""
    shooting = results_checks.shooting_table(tables, sources)
    chance = results_checks.shooting_table(tables, results_ratings.shuffled_sources(sources, SHUFFLED_RESULTS_SEED))
    ratings, pulls = results_ratings.rate_players(shooting, tables.player_seasons)
    return {"ratings": ratings, "by_season": results_ratings.results_by_season(shooting, tables.player_seasons),
            "seasons_covered": np.asarray(results_ratings.rolling_window(tables.player_seasons).sum(axis=1)).ravel().astype(int),
            "half_believed_at": {name: pull.half_believed_at for name, pull in pulls.items()},
            "checks": results_ratings.run_ratings_checks(shooting, chance, tables.player_seasons, blends, settings.random_seed)}


def home_game_flags(tables, sources):
    home = sources.matchups.drop_duplicates("game_id").set_index("game_id").home_team_id
    games = tables.player_games
    return (games.game_id.map(home) == games.team_id).values.astype(float)


def run_checks(tables, sources, settings, count_result, space, final):
    distance_space, fitted_points = final["distance_space"], space.full[space.fitted]

    def place(points):
        return blends_from_distances(distance_space, fitted_points, final["fit"].archetype_coordinates, points)

    count = count_result["used"]
    fitted_blends = final["blends"][space.fitted]
    return {
        "matchup_file_direction": validation.matchup_direction_test(sources),
        "self_identification": validation.self_identification_tests(space, tables),
        "blend_agreement": validation.blend_agreement_tests(space, tables, place, settings.random_seed),
        "leave_one_season_out": Parallel(settings.parallel_workers)(
            delayed(validation.leave_season_out)(space, count, fitted_blends, season, settings) for season in SEASONS),
        "contamination": validation.contamination_tests(space, tables, settings, home_game_flags(tables, sources)),
        "discreteness": validation.discreteness_tests(space, fitted_blends, final["fit"].explained_share, count, settings),
        **({} if settings.events.include_results else
           {"result_leakage_by_player": validation.result_leakage_tests(space, tables, sources, settings)}),
        "small_sample_bias": validation.small_sample_bias_test(space, tables, place, settings),
        "starting": validation.starting_test(space, tables, place, settings),
        "playing_time_by_archetype": validation.playing_time_by_archetype(space, fitted_blends),
    }


def sensitivity_variant(label, changes, split_seed, start_seed, excluded_feature_text, directory, reference, settings):
    """Redo everything from the event words on, changing one choice."""
    saved = SavedStages(directory)
    changed = settings.with_events(**changes)
    tables = build_player_game_tables(saved.load("sources"), changed) if changes else saved.load("tables")
    space = build_style_space(tables, changed, split_seed, reference["minimum_possessions"], excluded_feature_text)
    fitted = reference["fitted"]
    distances = squared_distances(space.full[fitted])
    fit, _ = fit_archetypes(DistanceSpace(distances), reference["count"], settings.random_starts_per_count, start_seed)
    order, matched = match_archetypes(reference["blends"], fit.blends)
    upper = np.triu_indices(fitted.sum(), 1)
    confirm = space.candidate_scores.query("distance == @space.distance_name and players == 'confirm'").iloc[0]
    return {"variant": label, "event_words": len(tables.word_names) + len(tables.assist_word_names),
            "distance_chosen": space.distance_name, "self_identification_held_out": float(confirm.rate),
            "distance_correlation_with_main_run": float(np.corrcoef(np.sqrt(distances[upper]), reference["distances"])[0, 1]),
            "matched_blend_correlations": matched.tolist(), "average_blend_correlation": float(matched.mean()),
            "worst_blend_correlation": float(matched.min()),
            "average_blend_overlap": float(validation.blend_overlap(reference["blends"], fit.blends[:, order]).mean())}


def run_sensitivity(saved, settings, count_result, space, final):
    fitted_points = space.full[space.fitted]
    reference = {"fitted": space.fitted, "count": count_result["used"], "blends": final["blends"][space.fitted],
                 "minimum_possessions": space.minimum_possessions,
                 "distances": np.sqrt(squared_distances(fitted_points)[np.triu_indices(len(fitted_points), 1)])}
    variants = [("location cells of 6 feet", {"location_cell_feet": 6.0}, None, 1, ()),
                ("location cells of 12 feet", {"location_cell_feet": 12.0}, None, 1, ()),
                ("back off below 200 events per season", {"minimum_events_per_season": 200}, None, 1, ()),
                ("back off below 1000 events per season", {"minimum_events_per_season": 1000}, None, 1, ()),
                ("no result-leakage removal", {"maximum_make_rate_gap": 1.0}, None, 1, ()),
                ("different learning players", {}, 101, 1, ()), ("different learning players, second draw", {}, 202, 1, ()),
                ("different random starts only", {}, None, 987654, ()),
                ("no defensive assignments at all", {}, None, 1, ("guarding pattern", "guards players who"))]
    if settings.events.include_results:
        other = next(name for name in ENCODINGS if name != settings.events.results_encoding)
        variants = [variant for variant in variants if "leakage" not in variant[0]] + [
            ("the other way of recording makes and misses", {"results_encoding": other}, None, 1, ()),
            ("no opponents' shooting when guarded", {}, None, 1, ("opponents' results",)),
            ("no free throws", {}, None, 1, ("shoots_free_throw",))]
    return Parallel(2)(delayed(sensitivity_variant)(label, changes, split, start, excluded, saved.directory, reference, settings)
                       for label, changes, split, start, excluded in variants)


def redraw_learning_players(count, draw, saved, settings, minimum_possessions, fitted, reference_blends):
    """Relearn the distance from another random half of the players, then refit."""
    tables = saved.load("tables")
    space = build_style_space(tables, settings, draw, minimum_possessions)
    fit, _ = fit_archetypes(DistanceSpace(squared_distances(space.full[fitted])), count,
                            settings.random_starts_per_count, settings.random_seed)
    _, matched = match_archetypes(reference_blends, fit.blends)
    return {"count": count, "learning_draw": draw, "distance_chosen": space.distance_name,
            "matched_blend_correlations": matched.tolist(), "average": float(matched.mean()), "worst": float(matched.min())}


def run_redraws(saved, settings, count_result, space, final):
    """How each number of archetypes fares when only the learned distance changes."""
    jobs = [(count, draw) for count in range(10, 2, -1) for draw in (101, 202, 303, 404, 505, 606)]
    references = {count: result[0].blends for count, result in count_result["references"].items()}
    references[count_result["used"]] = final["blends"][space.fitted]
    return Parallel(settings.parallel_workers)(
        delayed(redraw_learning_players)(count, draw, saved, settings, space.minimum_possessions, space.fitted, references[count])
        for count, draw in jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--include-results", action="store_true", help="style and shot results together")
    parser.add_argument("--work-directory", type=Path,
                        help="where stages are saved between steps (safe to delete)")
    parser.add_argument("--style-only-directory", type=Path, default=PROJECT_DIRECTORY / "intermediate",
                        help="with --include-results: saved stages of the style-only run")
    parser.add_argument("--reports-directory", type=Path)
    arguments = parser.parse_args()
    with_results = arguments.include_results
    settings = Settings().with_results() if with_results else Settings()
    saved = SavedStages(arguments.work_directory or PROJECT_DIRECTORY / ("intermediate_with_results" if with_results else "intermediate"))
    style = SavedStages(arguments.style_only_directory) if with_results else None
    reports = arguments.reports_directory or (RESULTS_REPORTS_DIRECTORY if with_results else REPORTS_DIRECTORY)
    reports.mkdir(exist_ok=True, parents=True)

    for stage in (name for name in STAGES if name in arguments.stages):
        started = time.time()
        if with_results and stage not in ("sources", "tables"):
            settings = settings.with_events(results_encoding=saved.load("encoding")["chosen"])
        if stage == "sources":
            saved.save("sources", load_sources(settings))
        elif stage == "tables":
            saved.save("tables", choose_results_encoding(saved, settings) if with_results
                       else build_player_game_tables(saved.load("sources"), settings))
        elif stage in ("count", "null"):
            if stage == "null":
                tables = build_player_game_tables(saved.load("sources"), settings, NULL_SEED)
                space = build_style_space(tables, settings, None, saved.load("space").minimum_possessions)
            else:
                tables = saved.load("tables")
                space = build_style_space(tables, settings)
            result = choose_count(FittedPlayers.from_space(space, tables), settings)
            # If nothing passes the stability rule, use the most stable number and say so.
            result["used"] = result["chosen"] or int(result["curve"].average_stability.idxmax())
            if stage == "null":
                result.pop("references")
                result["self_identification"] = validation.self_identification_tests(space, tables)
                saved.save("null", result)
            else:
                saved.save("space", space)
                saved.save("count", result)
        elif stage == "final":
            saved.save("final", fit_final(saved.load("tables"), settings, saved.load("count"), saved.load("space")))
        elif stage == "checks":
            saved.save("checks", run_checks(saved.load("tables"), saved.load("sources"), settings, saved.load("count"),
                                            saved.load("space"), saved.load("final")))
            if with_results:
                saved.save("results_checks", run_results_checks(saved, style, settings, saved.load("count"),
                                                                saved.load("space"), saved.load("final")))
        elif stage == "sensitivity":
            saved.save("sensitivity", run_sensitivity(saved, settings, saved.load("count"), saved.load("space"),
                                                      saved.load("final")))
        elif stage == "redraws":
            saved.save("redraws", run_redraws(saved, settings, saved.load("count"), saved.load("space"), saved.load("final")))
        elif stage == "ratings" and not with_results:        # they sit beside the style-only blends
            saved.save("ratings", run_ratings(saved.load("tables"), saved.load("sources"), saved.load("final")["blends"], settings))
        elif stage == "reports":
            from output.write_reports import write_reports
            write_reports(saved, settings, load_player_names(), reports, style)
        print(f"{stage}: {time.time() - started:.0f} seconds", flush=True)


if __name__ == "__main__":
    main()
