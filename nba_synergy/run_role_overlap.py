"""Do two players who fill the same role get in each other's way?

    python run_role_overlap.py learn     2020-21 to 2025-26: estimate the overlaps and write the predictions
    python run_role_overlap.py test      2014-15 to 2019-20: check the predictions, once

Each takes a few minutes and about 6 GB of memory. The rules are in models/role_overlap_test.py.
"""
import json
import os
import sys
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

PROJECT_FOLDER = Path(__file__).parent
sys.path.insert(0, str(PROJECT_FOLDER))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm

from data.build_possessions import PARTS, load_all_seasons
from models import role_overlap_checks as checks
from models.earlier_season_roles import ROLES, estimate_roles, load_roles, recovery, style_measures
from models.role_overlap import (GAME_GROUPS, RoleOverlap, align_roles, build_player_model, estimates_with_covariance,
                                 joint_test, list_player_seasons, slope_on_prediction)
from models.role_overlap_test import judge, predictions_from

LEARNING_SEASONS = range(2020, 2026)          # 2020-21 .. 2025-26
TEST_SEASONS = range(2014, 2020)              # 2014-15 .. 2019-20
REPORTS_FOLDER = PROJECT_FOLDER / "reports"
PREDICTIONS_FILE = REPORTS_FOLDER / "role_overlap_predictions.json"
WORKERS = 2


class Period:
    """Six seasons: possessions, player-seasons, their roles, and the amounts of overlap."""

    def __init__(self, seasons, roles):
        self.seasons = seasons
        self.possessions, counts = load_all_seasons(seasons)
        self.player_seasons = list_player_seasons(self.possessions, counts)
        self.shares, self.known = align_roles(self.player_seasons, roles)
        self.overlap = RoleOverlap(build_player_model(self.possessions, self.player_seasons), self.shares, self.known)
        self.factor, _ = self.overlap.player_model.factorise()

    def share_of_possessions_with_all_roles(self):
        model = self.overlap.player_model
        return float(model.possessions[self.known[model.lineup_rows].all(axis=(0, 2))].sum() / model.possessions.sum())

    def estimates(self):
        return estimates_with_covariance(self.overlap.equations(self.factor))

    def part_effects(self):
        return {part: estimates_with_covariance(self.overlap.equations(self.factor, part))[0] for part in PARTS}

    def beyond_overlap(self):
        """Do some pairs of DIFFERENT roles do better than others?"""
        terms = np.column_stack([self.overlap.overlap, self.overlap.beyond_overlap])
        effects, covariance = estimates_with_covariance(self.overlap.equations(self.factor, terms=terms))
        return effects[len(ROLES):], covariance[len(ROLES):, len(ROLES):]

    def margins(self):
        """Standard errors of the points and of each part, from leaving out groups of games."""
        left_out = Parallel(WORKERS, max_nbytes="1M")(
            delayed(checks.effects_without_game_group)(self.overlap, group) for group in range(GAME_GROUPS))
        return dict(zip(checks.OUTCOMES, checks.margins_from_left_out_games(np.array(left_out))))


def learning_period():
    return Period(LEARNING_SEASONS, load_roles())


def measured_estimates(seasons, known_seasons=LEARNING_SEASONS):
    """Roles estimated from basic style measures, never from a player's own known roles."""
    known, target = style_measures(known_seasons), style_measures(seasons)
    return estimate_roles(target, known, load_roles(), leave_player_out=True)[target.measured]


def write(path, content):
    path.write_text(json.dumps(content, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(content, indent=1, ensure_ascii=False), flush=True)


def learn():
    period = learning_period()
    overlap, factor = period.overlap, period.factor
    effects, covariance = period.estimates()
    margins = period.margins()
    estimated = measured_estimates(LEARNING_SEASONS)
    shares, known = align_roles(period.player_seasons, estimated)
    with_estimated_roles = RoleOverlap(overlap.player_model, shares, known)

    # How precise will the test be? Only who was on the floor is used: every result is set to zero.
    older = Period(TEST_SEASONS, measured_estimates(TEST_SEASONS))
    older.overlap.player_model = older.overlap.player_model.with_outcome(np.zeros(len(older.overlap.player_model.possessions)))
    _, expected_error = slope_on_prediction(older.overlap, older.factor, effects)
    _, blind_covariance = older.estimates()

    predictions = predictions_from(ROLES, effects, covariance, period.part_effects(), margins, *period.beyond_overlap())
    predictions["all_four_zero_p_value"] = joint_test(effects, covariance)
    predictions["precision_of_the_test"] = {
        "standard_error_of_share_seen": expected_error,
        "chance_to_pass_if_fully_real": float(norm.sf(1.96 - 1 / expected_error)),
        "chance_to_pass_if_half_as_strong": float(norm.sf(1.96 - .5 / expected_error)),
        "standard_errors_of_effects": np.sqrt(np.diag(blind_covariance)).tolist()}
    write(PREDICTIONS_FILE, predictions)

    tasks = [delayed(checks.effects_by_season)(overlap, LEARNING_SEASONS),
             delayed(checks.share_seen_in_unseen_seasons)(overlap, LEARNING_SEASONS),
             delayed(checks.with_roles_from_other_seasons)(overlap, period.player_seasons, period.shares, period.known),
             delayed(checks.next_to_talent)(overlap, factor),
             delayed(checks.next_to_game_situation)(period.possessions, period.player_seasons, period.shares, period.known)]
    names = ["by_season", "unseen_seasons", "roles_from_other_seasons", "next_to_talent", "next_to_game_situation"]
    results = dict(zip(names, Parallel(WORKERS, max_nbytes="1M")(tasks)))
    share, error = slope_on_prediction(with_estimated_roles, factor, effects)
    write(REPORTS_FOLDER / "role_overlap_checks.json", {
        "possessions": len(period.possessions), "share_of_possessions_with_all_roles": period.share_of_possessions_with_all_roles(),
        "average_overlap_per_lineup": (overlap.player_model.possessions @ overlap.overlap / overlap.player_model.possessions.sum()).tolist(),
        "margins_from_left_out_games": {name: values.tolist() for name, values in margins.items()}, **results,
        "estimated_roles": {"recovery": recovery(estimated, load_roles()), "share_seen": share, "standard_error": error}})


def compare_with_predictions(period, predictions) -> dict:
    """Everything the clean test reports."""
    learned = np.array(predictions["effects"])
    share, error = slope_on_prediction(period.overlap, period.factor, learned)
    effects, covariance = period.estimates()
    parts, margins = period.part_effects(), period.margins()
    beyond = period.overlap.beyond_overlap @ np.array(predictions["beyond_overlap"]["effects"])
    slope, slope_covariance = estimates_with_covariance(period.overlap.equations(
        period.factor, terms=np.column_stack([period.overlap.overlap, beyond])))
    verdict = judge(predictions, share, error, effects, np.sqrt(np.diag(covariance)), parts, margins,
                    (float(slope[-1]), float(slope_covariance[-1, -1] ** .5)))
    verdict["parts"] = {name: {"effects": np.asarray(values).tolist(), "standard_errors": margins[name].tolist()}
                        for name, values in parts.items()}
    verdict["points_margins_from_left_out_games"] = margins["points"].tolist()
    verdict["possessions"] = len(period.possessions)
    verdict["share_of_possessions_with_all_roles"] = period.share_of_possessions_with_all_roles()
    tasks = [delayed(checks.effects_by_season)(period.overlap, period.seasons), delayed(checks.next_to_talent)(period.overlap, period.factor)]
    verdict["by_season"], verdict["next_to_talent"] = Parallel(WORKERS, max_nbytes="1M")(tasks)
    return verdict


def test():
    predictions = json.loads(PREDICTIONS_FILE.read_text(encoding="utf-8"))
    period = Period(TEST_SEASONS, measured_estimates(TEST_SEASONS))
    write(REPORTS_FOLDER / "role_overlap_clean_test.json", compare_with_predictions(period, predictions))


if __name__ == "__main__":
    {"learn": learn, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "learn"]()
