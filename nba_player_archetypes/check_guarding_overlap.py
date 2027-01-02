"""Do the nine archetypes depend on whom players guard being described by 19 overlapping measures?

    python check_guarding_overlap.py       a few minutes; needs a finished run.py and export_archetype_profiles.py

Three ways to count that overlap only once, or less. Everything after the measures is redone each time:
  - collapse the 19 into the few combinations that hold 90% of their variation (and into 1, 2, 3 and 5);
  - use the distances that take into account which measures are noisy together, for all 308 measures;
  - keep the distance but turn guarding down to a smaller part of it.
Writes reports/guarding_overlap_check.json. The published archetypes are not changed.
"""
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import brentq

from config import REPORTS_DIRECTORY, Settings
from export_archetype_profiles import behaviour, splitting_order
from models.archetypal_analysis import DistanceSpace, fit_archetypes, match_archetypes
from models.learned_distance import candidate_projections, self_identification, squared_distances
from models.player_profiles import feature_names
from models.style_space import CHOOSE, CONFIRM, LEARN
from run import PROJECT_DIRECTORY, SavedStages

GUARDING = "Whom they guard"
KEPT_VARIATION = .90
STARTS = 10


def combinations_of(columns, learning):
    """(directions, share of variation each holds) of overlapping measures, each first put on the same scale."""
    scaled = columns[learning] / columns[learning].std(0)
    values, vectors = np.linalg.eigh(np.cov(scaled.T))
    return vectors[:, ::-1] / columns[learning].std(0)[:, None], values[::-1] / values.sum()


def share_of_distance(features, projection, chosen, pairs):
    difference = features[pairs[0]] - features[pairs[1]]
    parts = (difference * (difference @ projection @ projection.T)).sum(0)
    return float(parts[chosen].sum() / parts.sum())


class Check:
    def __init__(self, space, names, published, roles):
        self.space, self.published, self.roles = space, published, roles
        self.kinds = np.array([behaviour(name) for name in names])
        self.guarding = self.kinds == GUARDING
        self.pairs = np.random.default_rng(0).integers(0, space.fitted.sum(), (2, 20000))
        self.learning = space.halves_reliable & (space.player_group == LEARN)
        both = np.concatenate([space.odd_features[self.learning], space.even_features[self.learning]])[:, self.guarding]
        self.directions, self.variation = combinations_of(both, np.ones(len(both), bool))
        self.combinations_for_most = int(np.searchsorted(np.cumsum(self.variation), KEPT_VARIATION) + 1)

    def collapsed(self, count):
        """(full, odd, even features, which are guarding) with the 19 replaced by `count` combinations."""
        def change(features):
            return np.hstack([features[:, ~self.guarding], features[:, self.guarding] @ self.directions[:, :count]])
        space = self.space
        return *map(change, (space.full_features, space.odd_features, space.even_features)), np.arange((~self.guarding).sum() + count) >= (~self.guarding).sum()

    def recognised(self, odd, even, projection, group):
        reliable = self.space.halves_reliable
        return self_identification(odd[reliable], even[reliable], projection, self.space.season[reliable],
                                   (self.space.player_group == group)[reliable])["rate"]

    def result(self, label, full, odd, even, guarding, projection, tree=False):
        points = (full @ projection)[self.space.fitted]
        space = DistanceSpace(squared_distances(points))
        fit, _ = fit_archetypes(space, self.published.shape[1], STARTS, 0)
        order, matched = match_archetypes(self.published, fit.blends)
        blends = fit.blends[:, order]
        row = {"variant": label, "guarding_share_of_distance": share_of_distance(full[self.space.fitted], projection, guarding, self.pairs),
               "recognised_held_out_players": self.recognised(odd, even, projection, CONFIRM), "match": matched.tolist(),
               "average_share_of_the_mix_in_common": float(np.minimum(blends, self.published).sum(1).mean()),
               "same_main_archetype": float((blends.argmax(1) == self.published.argmax(1)).mean())}
        four, _ = fit_archetypes(space, self.roles.shape[1], STARTS, 0)
        row["broad_roles_match"] = match_archetypes(self.roles, four.blends)[1].tolist()
        if tree:
            fits = {count: fit_archetypes(space, count, STARTS, 0)[0] for count in range(2, self.published.shape[1])}
            groups = splitting_order(fit.archetype_coordinates[order], fits | {self.published.shape[1]: fit})
            row["groups_by_number"] = {str(count): [np.flatnonzero(member == group).tolist() for group in np.unique(member)]
                                       for count, member in sorted(groups.items())}
        kinds = np.where(guarding, GUARDING, np.r_[self.kinds[~self.guarding], np.repeat("", len(guarding) - (~self.guarding).sum())]
                         if len(guarding) != len(self.guarding) else self.kinds)
        row["distance_made_of"] = {kind: share_of_distance(full[self.space.fitted], projection, kinds == kind, self.pairs) for kind in np.unique(kinds)}
        return row

    def with_combinations(self, count, tree=False):
        full, odd, even, guarding = self.collapsed(count)
        candidates = candidate_projections(odd[self.learning], even[self.learning], Settings().noise_shrinkages)
        chosen = max(candidates, key=lambda name: self.recognised(odd, even, candidates[name], CHOOSE))     # the usual rule
        return self.result(f"19 guarding measures collapsed into {count}", full, odd, even, guarding, candidates[chosen], tree) | {
            "distance_chosen": chosen, "variation_kept": float(self.variation[:count].sum())}

    def with_joint_noise(self, shrinkage, tree=False):
        space = self.space
        candidates = candidate_projections(space.odd_features[self.learning], space.even_features[self.learning], (shrinkage,))
        return self.result(f"joint noise of all measures counted ({1 - shrinkage:.0%})", space.full_features, space.odd_features,
                           space.even_features, self.guarding, candidates[f"whitened, then weighted by reliability, shrinkage {shrinkage}"], tree)

    def turned_down(self, target, tree=False):
        space = self.space
        scale = lambda weight: np.where(self.guarding, weight, 1.0)[:, None] * space.projection
        share = lambda weight: share_of_distance(space.full_features[space.fitted], scale(weight), self.guarding, self.pairs)
        weight = brentq(lambda w: share(w) - target, 1e-3, 1)
        return self.result(f"guarding turned down to {target:.0%} of the distance", space.full_features, space.odd_features, space.even_features,
                           self.guarding, scale(weight), tree)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-directory", default=PROJECT_DIRECTORY / "intermediate")
    saved = SavedStages(parser.parse_args().work_directory)
    tables, space = saved.load("tables"), saved.load("space")
    table = pd.read_csv(REPORTS_DIRECTORY / "player_archetype_blends.csv")
    names = list(table.columns[4:13])
    roles = pd.read_csv(REPORTS_DIRECTORY / "player_broad_roles.csv")
    role_names = list(roles.columns[4:8])
    check = Check(space, feature_names(tables), table[names].values[space.fitted], roles[role_names].values[space.fitted])
    main_count = check.combinations_for_most
    jobs = [delayed(check.with_combinations)(main_count, True)]
    jobs += [delayed(check.with_combinations)(count) for count in (1, 2, 3, 5) if count != main_count]
    jobs += [delayed(check.with_joint_noise)(shrinkage, shrinkage == .4) for shrinkage in (.4, .05)]
    jobs += [delayed(check.turned_down)(target, target == .25) for target in (.35, .25, .15)]
    jobs += [delayed(check.result)("as published", space.full_features, space.odd_features, space.even_features, check.guarding, space.projection)]
    rows = Parallel(Settings().parallel_workers)(jobs)
    result = {"archetypes": names, "broad_roles": role_names, "guarding_measures": int(check.guarding.sum()), "main": rows[0]["variant"],
              "variation_held_by_each_combination": check.variation.tolist(), "variants": rows}
    (REPORTS_DIRECTORY / "guarding_overlap_check.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
