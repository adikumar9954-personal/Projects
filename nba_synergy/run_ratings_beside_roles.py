"""Does it matter how well two teammates shoot, beyond what each is worth alone?

    python run_ratings_beside_roles.py learn     2020-21 to 2025-26: estimate, rehearse, write the predictions
    python run_ratings_beside_roles.py test      2014-15 to 2019-20: check the predictions, once
    python run_ratings_beside_roles.py revise    both again, with every player starting from their playing time

About a minute each. The questions and the rules are in models/ratings_beside_roles.py.
"""
import json
import sys

import run_role_overlap as roles                 # sets the number of threads before numpy loads

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import norm

from data.build_possessions import load_shots
from models.ratings_beside_roles import (QUESTIONS, RATINGS, half_believed_at, in_steps, makes_above_expected, question_terms,
                                         ratings_before, typical_step)
from models.role_overlap import GAME_GROUPS, estimates_with_covariance, joint_test, survives_holm
from models.role_overlap_checks import margins_from_left_out_games

PREDICTIONS_FILE = roles.REPORTS_FOLDER / "ratings_beside_roles_predictions.json"
TEST_FILE = roles.REPORTS_FOLDER / "ratings_beside_roles_clean_test.json"


class RatingsPeriod:
    """A period of the role overlap work, plus the amounts the four questions ask about."""

    def __init__(self, period, scale=None):
        self.period, self.overlap, self.factor = period, period.overlap, period.factor
        players, model = period.player_seasons, period.overlap.player_model
        results = makes_above_expected(load_shots(range(max(2014, min(period.seasons) - 3), max(period.seasons) + 1)))
        ratings, self.known = ratings_before(players, results, half_believed_at())
        self.scale = scale or typical_step(ratings, self.known, players.possessions.values)
        rows = model.lineup_rows[0]
        self.controls, self.amounts = question_terms(rows, period.shares, in_steps(ratings, self.known, self.scale), self.known)
        self.controls = np.column_stack([self.overlap.overlap, self.overlap.beyond_overlap, self.controls])
        self.share_rated = float(model.possessions @ self.known[rows].mean(axis=1) / model.possessions.sum())

    def equations(self, mask=None, factor=None, terms=None):
        return self.overlap.equations(self.factor if factor is None else factor, None, mask, self.amounts if terms is None else terms, self.controls)

    def with_points(self, points):
        """The same period with other points per 100 for every lineup."""
        overlap = object.__new__(type(self.overlap))
        overlap.__dict__.update(self.overlap.__dict__, player_model=self.overlap.player_model.with_outcome(points))
        other = object.__new__(RatingsPeriod)
        other.__dict__.update(self.__dict__, overlap=overlap)
        return other

    def share_seen(self, predicted):
        slope, error = self.equations(terms=(self.amounts @ predicted)[:, None]).plain_estimates()
        return float(slope[0]), float(error[0])

    def chosen_lineups(self, mask):
        factor, _ = self.overlap.player_model.factorise(mask)
        return estimates_with_covariance(self.equations(mask, factor))

    def left_out_games(self):
        groups = self.overlap.player_model.lineups.game_group.values
        effects = Parallel(roles.WORKERS, max_nbytes="1M")(delayed(_effects)(self, groups != group) for group in range(GAME_GROUPS))
        return margins_from_left_out_games(np.array(effects))

    def by_season(self):
        season = self.overlap.player_model.lineups.season.values
        used = [s for s in self.period.seasons if self.known[self.period.player_seasons.season.values == s].any()]
        return dict(zip(map(str, used), (np.array(x).tolist() for x in Parallel(roles.WORKERS, max_nbytes="1M")(
            delayed(_effects)(self, season == s) for s in used))))


def _effects(period, mask):
    return period.chosen_lineups(mask)[0]


def summary(names, effects, covariance):
    errors = np.sqrt(np.diag(covariance))
    return [{"question": n, "effect": float(e), "standard_error": float(s), "range": [float(e - 1.96 * s), float(e + 1.96 * s)]}
            for n, e, s in zip(names, effects, errors)]


def learn():
    period = RatingsPeriod(roles.learning_period())
    effects, covariance = estimates_with_covariance(period.equations())
    errors = np.sqrt(np.diag(covariance))
    stands_out = survives_holm(2 * norm.sf(np.abs(effects / errors)))
    margins, by_season = period.left_out_games(), period.by_season()

    # Precision of the coming test: who was on the floor only, every result set to zero.
    older = RatingsPeriod(roles.test_period(), period.scale)
    blind = older.with_points(np.zeros(len(older.overlap.player_model.possessions)))
    _, blind_covariance = estimates_with_covariance(blind.equations())
    roles.write(PREDICTIONS_FILE, {
        "questions": QUESTIONS, "effects": effects.tolist(), "covariance": covariance.tolist(), "standard_errors": errors.tolist(),
        "p_values": (2 * norm.sf(np.abs(effects / errors))).tolist(), "stands_out": stands_out.tolist(),
        "all_four_zero_p_value": joint_test(effects, covariance), "margins_from_left_out_games": margins.tolist(), "by_season": by_season,
        "typical_step_per_100_attempts": dict(zip(RATINGS, (100 * period.scale[1]).tolist())),
        "scale": [period.scale[0].tolist(), period.scale[1].tolist()],
        "share_of_floor_time_with_a_rating": {"2020-26": period.share_rated, "2014-20": older.share_rated},
        "expected_standard_errors_of_the_test": np.sqrt(np.diag(blind_covariance)).tolist(),
        "expected_error_of_share_seen": blind.share_seen(effects)[1]})


def test():
    predictions = json.loads(PREDICTIONS_FILE.read_text(encoding="utf-8"))
    learned, learned_covariance = np.array(predictions["effects"]), np.array(predictions["covariance"])
    period = RatingsPeriod(roles.test_period(), tuple(np.array(x) for x in predictions["scale"]))
    effects, covariance = estimates_with_covariance(period.equations())
    errors = np.sqrt(np.diag(covariance))
    share, share_error = period.share_seen(learned)
    first, second = np.linalg.inv(learned_covariance), np.linalg.inv(covariance)
    both_covariance = np.linalg.inv(first + second)
    both = both_covariance @ (first @ learned + second @ effects)
    confirmed = [bool(norm.sf(np.sign(a) * b / e) < .05) if out else None
                 for a, b, e, out in zip(learned, effects, errors, predictions["stands_out"])]
    roles.write(TEST_FILE, {
        "test": [{**row, "predicted": float(p), "confirmed": c} for row, p, c in zip(summary(QUESTIONS, effects, covariance), learned, confirmed)],
        "whole_pattern": {"share_seen": share, "standard_error": share_error, "passes": bool(share - 1.96 * share_error > 0)},
        "all_four_zero_p_value": joint_test(effects, covariance), "by_season": period.by_season(),
        "margins_from_left_out_games": period.left_out_games().tolist(),
        "both_periods": summary(QUESTIONS, both, both_covariance), "both_periods_all_zero_p_value": joint_test(both, both_covariance)})


def revise():
    """Made after the clean test (see `revise` in run_role_overlap.py): do the answers depend on where players start?"""
    scale = tuple(np.array(x) for x in json.loads(PREDICTIONS_FILE.read_text(encoding="utf-8"))["scale"])
    found = [estimates_with_covariance(RatingsPeriod(build(revised=True), scale).equations()) for build in (roles.learning_period, roles.test_period)]
    inverses = [np.linalg.inv(covariance) for _, covariance in found]
    both_covariance = np.linalg.inv(sum(inverses))
    both = both_covariance @ sum(inverse @ effects for inverse, (effects, _) in zip(inverses, found))
    roles.write(roles.REPORTS_FOLDER / "ratings_beside_roles_revised.json", {
        "2020-21 to 2025-26": summary(QUESTIONS, *found[0]), "2014-15 to 2019-20": summary(QUESTIONS, *found[1]),
        "both_periods": summary(QUESTIONS, both, both_covariance), "both_periods_all_zero_p_value": joint_test(both, both_covariance)})


if __name__ == "__main__":
    {"learn": learn, "test": test, "revise": revise}[sys.argv[1] if len(sys.argv) > 1 else "learn"]()
