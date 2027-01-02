"""Write the four broad roles: the same method and distance as the nine archetypes, zoomed out.

    python export_broad_roles.py       under a minute; needs a finished run.py

Nine archetypes describe a player well but are too many for questions about pairs of players.
The number of roles follows a rule that looks only at playing style, never at results: the most
roles that all come back nearly the same when both the players and the distance are redrawn.
The nine archetypes and their files are not changed.
"""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from config import REPORTS_DIRECTORY, Settings
from data.load_sources import load_player_names
from models.archetypal_analysis import DistanceSpace
from models.archetype_count import blends_from_distances
from models.learned_distance import squared_distances
from models.player_profiles import build_profiles
from output.archetype_names import BROAD_ROLES_BY_ANCHOR_PLAYER_SEASON
from output.write_reports import archetype_evidence, closest_fifteen, closest_players, evidence_text, name_archetypes, season_label
from run import PROJECT_DIRECTORY, SavedStages


def number_of_broad_roles(curve, minimum_stability):
    """The most roles whose least stable one still matches at least this well across redraws."""
    stable = curve.index[curve.worst_archetype_stability >= minimum_stability]
    if len(stable) == 0:
        raise ValueError("no number of roles is stable enough")
    return int(stable.max())


def typical_change_when_games_are_redrawn(tables, space, settings, place, shares):
    """Share of a player's role mix that typically moves when his games are resampled."""
    means = np.stack([space.season_means[season] for season in space.season])

    def one_draw(draw):
        weights = np.random.default_rng([settings.random_seed, draw]).poisson(1, len(tables.player_games)).astype(float)
        features, _ = build_profiles(tables, settings, weights)
        return np.abs(place((features - means) @ space.projection) - shares).sum(1) / 2

    return np.mean(Parallel(settings.parallel_workers)(delayed(one_draw)(draw) for draw in range(settings.game_bootstraps)), axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-directory", default=PROJECT_DIRECTORY / "intermediate")
    saved, settings = SavedStages(parser.parse_args().work_directory), Settings()
    tables, space, count_result = saved.load("tables"), saved.load("space"), saved.load("count")
    count = number_of_broad_roles(count_result["curve"], settings.minimum_broad_role_stability)
    fit = count_result["references"][count][0]
    fitted_points, fitted_rows = space.full[space.fitted], np.flatnonzero(space.fitted)
    final = {"fit": fit, "distance_space": DistanceSpace(squared_distances(fitted_points))}

    def place(points):
        return blends_from_distances(final["distance_space"], fitted_points, fit.archetype_coordinates, points)

    players = tables.player_seasons.copy()
    players["full_name"] = players.player_id.map(load_player_names()).fillna("unknown")
    names = name_archetypes(closest_fifteen(final, fitted_rows), players, BROAD_ROLES_BY_ANCHOR_PLAYER_SEASON)
    order = [names.index(name) for name in BROAD_ROLES_BY_ANCHOR_PLAYER_SEASON.values()]
    shares = place(space.full)
    table = pd.DataFrame({"season": players.season.map(season_label), "player_id": players.player_id,
                          "full_name": players.full_name,
                          "offensive_plus_defensive_possessions": players.possessions.astype(int)})
    for index in order:
        table[names[index]] = shares[:, index].round(4)
    table["role_uncertainty"] = typical_change_when_games_are_redrawn(tables, space, settings, place, shares).round(4)
    table["used_to_find_archetypes"] = space.fitted
    table.to_csv(REPORTS_DIRECTORY / "player_broad_roles.csv", index=False)

    nine = pd.read_csv(REPORTS_DIRECTORY / "player_archetype_blends.csv")
    archetypes = list(nine.columns[4:13])
    evidence = archetype_evidence(tables, space, final, settings.events.location_cell_feet)
    closest = closest_players(final, fitted_rows, players, 12)
    average_share, stability = shares[space.fitted].mean(0), count_result["curve"].loc[count]
    rows = []
    for index in order:
        mostly = space.fitted & (shares[:, index] > .5)
        makeup = nine.loc[mostly, archetypes].mean().sort_values(ascending=False)[:3]
        rows.append({"role": names[index], "average_share_of_a_player": round(float(average_share[index]), 4),
                     "events_more_than_average": "; ".join(map(evidence_text, evidence[index]["more"])),
                     "events_less_than_average": "; ".join(map(evidence_text, evidence[index]["less"])),
                     "closest_players": "; ".join(f"{p['full_name']} ({season_label(p['season'])})" for p in closest[index]),
                     "main_archetypes_of_its_players": "; ".join(f"{name} ({share:.0%})" for name, share in makeup.items()),
                     "worst_match_across_redraws": round(float(stability.worst_archetype_stability), 4)})
    pd.DataFrame(rows).to_csv(REPORTS_DIRECTORY / "broad_role_descriptions.csv", index=False)
    print(count, "roles:", ", ".join(names[index] for index in order))
    print(pd.DataFrame(rows)[["role", "average_share_of_a_player", "main_archetypes_of_its_players"]].to_string(index=False))


if __name__ == "__main__":
    main()
