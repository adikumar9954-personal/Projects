"""Review check: do seven to ten archetypes survive when opening tip-offs are removed?

    python check_without_tip_offs.py       about three minutes; needs a finished run.py

Also reports how much of the distance between players each group of features carries.
"""
import argparse
import json

import numpy as np
from joblib import Parallel, delayed

from config import REPORTS_DIRECTORY, Settings
from models.archetypal_analysis import DistanceSpace, fit_archetypes, match_archetypes
from models.learned_distance import squared_distances
from models.player_profiles import feature_names
from models.style_space import build_style_space
from run import PROJECT_DIRECTORY, SavedStages


def feature_group(name):
    if name.startswith("guard"):
        return "whom the player guards"
    return "opening tip-offs and jump balls" if "jumpball" in name else "everything else"


def share_of_distance(space, names):
    """Squared distance from each group alone, relative to all features together.

    Groups overlap, so the shares need not add to one.
    """
    features = space.full_features[space.fitted]
    features = features - features.mean(0)
    everything = ((features @ space.projection) ** 2).sum()
    groups = np.array([feature_group(name) for name in names])
    return {group: float((((features * (groups == group)) @ space.projection) ** 2).sum() / everything)
            for group in sorted(set(groups))}


def refit(distance_space, count, reference_blends, starts):
    fit, _ = fit_archetypes(distance_space, count, starts, 1)
    matched = match_archetypes(reference_blends, fit.blends)[1]
    return {"number_of_archetypes": count, "average_blend_correlation": float(matched.mean()),
            "worst_blend_correlation": float(matched.min())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-directory", default=PROJECT_DIRECTORY / "intermediate")
    saved, settings = SavedStages(parser.parse_args().work_directory), Settings()
    tables, space, references = saved.load("tables"), saved.load("space"), saved.load("count")["references"]
    changed = build_style_space(tables, settings, None, space.minimum_possessions, ("jumpball",))
    distance_space = DistanceSpace(squared_distances(changed.full[space.fitted]))
    result = {
        "share_of_distance_by_feature_group": share_of_distance(space, feature_names(tables)),
        "without_tip_offs": Parallel(settings.parallel_workers)(
            delayed(refit)(distance_space, count, references[count][0].blends, settings.random_starts_per_count)
            for count in (7, 8, 9, 10))}
    (REPORTS_DIRECTORY / "tip_off_check.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
