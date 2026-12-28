"""Reproduce every report from data/cache/.

    python run.py                          everything (about an hour on 4 cores)
    python run.py --stages reports         only rewrite the reports from saved stages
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

from config import PROJECT_DIRECTORY, REPORTS_DIRECTORY, SEASONS, Settings
from data.load_sources import load_player_names
from data.player_game_tables import build_player_game_tables, load_sources
from models import validation
from models.archetypal_analysis import DistanceSpace, fit_archetypes, match_archetypes
from models.archetype_count import blends_from_distances, choose_count
from models.learned_distance import squared_distances
from models.player_profiles import build_profiles
from models.style_space import build_style_space

STAGES = ("sources", "tables", "count", "final", "checks", "null", "sensitivity", "redraws", "reports")
NULL_SEED = 1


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
        "result_leakage_by_player": validation.result_leakage_tests(space, tables, sources, settings),
        "small_sample_bias": validation.small_sample_bias_test(space, tables, place, settings),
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
                ("no jump balls (they mark starters)", {}, None, 1, ("jumpball",)),
                ("no guarding pattern (it depends on time played)", {}, None, 1, ("guarding pattern",)),
                ("no defensive assignments at all", {}, None, 1, ("guarding pattern", "guards players who"))]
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
    """Added after the first results: the stability rule holds the learned distance fixed,
    so this asks how each number of archetypes fares when the distance is relearned."""
    jobs = [(count, draw) for count in range(10, 2, -1) for draw in (101, 202, 303, 404, 505, 606)]
    references = {count: result[0].blends for count, result in count_result["references"].items()}
    references[count_result["used"]] = final["blends"][space.fitted]
    return Parallel(settings.parallel_workers)(
        delayed(redraw_learning_players)(count, draw, saved, settings, space.minimum_possessions, space.fitted, references[count])
        for count, draw in jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--work-directory", default=PROJECT_DIRECTORY / "intermediate",
                        help="where stages are saved between steps (safe to delete)")
    arguments = parser.parse_args()
    settings, saved = Settings(), SavedStages(arguments.work_directory)
    REPORTS_DIRECTORY.mkdir(exist_ok=True)

    for stage in (name for name in STAGES if name in arguments.stages):
        started = time.time()
        if stage == "sources":
            saved.save("sources", load_sources(settings))
        elif stage == "tables":
            saved.save("tables", build_player_game_tables(saved.load("sources"), settings))
        elif stage in ("count", "null"):
            if stage == "null":
                tables = build_player_game_tables(saved.load("sources"), settings, NULL_SEED)
                space = build_style_space(tables, settings, None, saved.load("space").minimum_possessions)
            else:
                tables = saved.load("tables")
                space = build_style_space(tables, settings)
            fitted = space.fitted
            result = choose_count(space.full[fitted], space.odd[fitted], space.even[fitted],
                                  tables.player_seasons.player_id.values[fitted], settings)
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
        elif stage == "sensitivity":
            saved.save("sensitivity", run_sensitivity(saved, settings, saved.load("count"), saved.load("space"),
                                                      saved.load("final")))
        elif stage == "redraws":
            saved.save("redraws", run_redraws(saved, settings, saved.load("count"), saved.load("space"), saved.load("final")))
        elif stage == "reports":
            from output.write_reports import write_reports
            write_reports(saved, settings, load_player_names(), REPORTS_DIRECTORY)
        print(f"{stage}: {time.time() - started:.0f} seconds", flush=True)


if __name__ == "__main__":
    main()
