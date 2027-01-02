"""The four broad roles again, with the 19 overlapping measures of whom players guard collapsed into three.

    python export_roles_with_guarding_collapsed.py       under a minute; needs a finished run.py

Only that one thing differs from the published roles: the distance is learned again by the usual rule and the same
method finds four roles. Writes reports/player_broad_roles_guarding_collapsed.csv, in the layout of
player_broad_roles.csv. ../nba_synergy uses it to ask whether its result depends on how guarding is counted.
"""
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "4")

import argparse

import numpy as np
import pandas as pd

from check_guarding_overlap import STARTS, Check
from config import REPORTS_DIRECTORY, Settings
from models.archetypal_analysis import DistanceSpace, fit_archetypes, match_archetypes
from models.archetype_count import blends_from_distances
from models.learned_distance import candidate_projections, squared_distances
from models.player_profiles import feature_names
from models.style_space import CHOOSE
from run import PROJECT_DIRECTORY, SavedStages


def role_mixes(points, fitted, count, published):
    """Mix of every player-season, roles in the published order, and how well each role matches the published one."""
    space = DistanceSpace(squared_distances(points[fitted]))
    fit, _ = fit_archetypes(space, count, STARTS, 0)
    order, matched = match_archetypes(published[fitted], fit.blends)
    return blends_from_distances(space, points[fitted], fit.archetype_coordinates, points)[:, order], matched


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-directory", default=PROJECT_DIRECTORY / "intermediate")
    saved = SavedStages(parser.parse_args().work_directory)
    tables, space = saved.load("tables"), saved.load("space")
    table = pd.read_csv(REPORTS_DIRECTORY / "player_broad_roles.csv")
    names = list(table.columns[4:8])
    published = table[names].values
    assert (table.player_id.values == tables.player_seasons.player_id.values).all()

    fitted_points, reference = space.full[space.fitted], saved.load("count")["references"][len(names)][0]
    stored = blends_from_distances(DistanceSpace(squared_distances(fitted_points)), fitted_points, reference.archetype_coordinates, space.full)
    stored = stored[:, match_archetypes(published[space.fitted], stored[space.fitted])[0]]
    if np.abs(stored - published).max() > .0002:
        raise SystemExit("These saved stages do not belong to the published roles.")
    again, _ = role_mixes(space.full, space.fitted, len(names), published)
    print(f"Fitting the published roles again, nothing collapsed, moves a share by at most {np.abs(again - published).max():.4f}")

    check = Check(space, feature_names(tables), published[space.fitted], published[space.fitted])
    full, odd, even, _ = check.collapsed(check.combinations_for_most)
    candidates = candidate_projections(odd[check.learning], even[check.learning], Settings().noise_shrinkages)
    chosen = max(candidates, key=lambda name: check.recognised(odd, even, candidates[name], CHOOSE))
    mixes, matched = role_mixes(full @ candidates[chosen], space.fitted, len(names), published)
    print(f"{check.guarding.sum()} measures collapsed into {check.combinations_for_most}; distance: {chosen}")
    print("Match with the published roles:", dict(zip(names, matched.round(3))))
    print(f"Share of a mix in common: {np.minimum(mixes, published)[space.fitted].sum(1).mean():.3f}")
    table[names] = mixes.round(4)
    table.drop(columns="role_uncertainty").to_csv(REPORTS_DIRECTORY / "player_broad_roles_guarding_collapsed.csv", index=False)


if __name__ == "__main__":
    main()
