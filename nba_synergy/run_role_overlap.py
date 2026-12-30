"""Do two players who fill the same role get in each other's way?

    python run_role_overlap.py learn     2020-21 to 2025-26: estimate the overlaps and write the predictions
    python run_role_overlap.py test      2014-15 to 2019-20: check the predictions, once
    python run_role_overlap.py revise    both periods again with a better starting point for every player
    python run_role_overlap.py why       both periods: which shots stop going in, and whose?
    python run_role_overlap.py duos      what each whole duo is worth, 2020-21 to 2025-26
    python run_role_overlap.py together  the main duos: together against the sum of the two players' ratings

Each takes a few minutes and about 6 GB of memory. The rules are in models/role_overlap_test.py.

`learn` and `test` are the clean test as it was run, with every player starting at league average. That turned out
to be wrong: players with little playing time are worse. Everything after it starts players from their playing time.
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

from data.build_possessions import PARTS, load_all_seasons, load_shots
from models import role_overlap_checks as checks
from models.duo_estimates import (MINIMUM_DUO_POSSESSIONS, UNEXPLAINED_DUO_SD, DuoEstimates, check_on_other_half, compare_with_seen,
                                  creator_overlap_alone, evidence_for_unexplained_duo_size, shared_possessions, simulated_coverage,
                                  DUO_SIZES, DuosInOneModel)
from models.earlier_season_roles import ROLES, estimate_roles, load_roles, recovery, style_measures
from models.role_overlap import (GAME_GROUPS, RoleOverlap, align_roles, build_player_model, estimates_with_covariance,
                                 joint_test, list_player_seasons, playing_time_scale, slope_on_prediction)
from models.pair_synergy_model import PLAYER_EFFECT_SDS, PLAYER_EFFECT_SDS_BESIDE_PLAYING_TIME
from models.role_overlap_test import judge, predictions_from
from models.why_creators_overlap import same_shooter, shots_by_kind_and_shooter

LEARNING_SEASONS = range(2020, 2026)          # 2020-21 .. 2025-26
TEST_SEASONS = range(2014, 2020)              # 2014-15 .. 2019-20
REPORTS_FOLDER = PROJECT_FOLDER / "reports"
PREDICTIONS_FILE = REPORTS_FOLDER / "role_overlap_predictions.json"
WORKERS = 2
MAIN_DUO_POSSESSIONS = 1500                   # shared on offense in a season; about 13 duos per team


class Period:
    """Six seasons: possessions, player-seasons, their roles, and the amounts of overlap.
    `revised` starts every player from what their playing time suggests, not from league average."""

    def __init__(self, seasons, roles, revised=False):
        self.seasons, self.revised = seasons, revised
        self.possessions, counts = load_all_seasons(seasons)
        self.player_seasons = list_player_seasons(self.possessions, counts)
        self.shares, self.known = align_roles(self.player_seasons, roles)
        model = build_player_model(self.possessions, self.player_seasons)
        if revised:
            model.player_effect_sds = PLAYER_EFFECT_SDS_BESIDE_PLAYING_TIME
        self.overlap = RoleOverlap(model, self.shares, self.known, playing_time_scale(self.player_seasons.possessions) if revised else None)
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


def learning_period(revised=False):
    return Period(LEARNING_SEASONS, load_roles(), revised)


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
    period = test_period()
    write(REPORTS_FOLDER / "role_overlap_clean_test.json", compare_with_predictions(period, predictions))


def test_period(revised=False):
    return Period(TEST_SEASONS, measured_estimates(TEST_SEASONS), revised)


def _revised_period(build) -> dict:
    period = build(revised=True)
    model, factor, playing_time = period.overlap.player_model, period.factor, playing_time_scale(period.player_seasons.possessions)

    def effects(overlap, factor):
        found, covariance = estimates_with_covariance(overlap.equations(factor))
        return {"effects": found.tolist(), "standard_errors": np.sqrt(np.diag(covariance)).tolist()}

    league_average = RoleOverlap(model, period.shares, period.known)
    versions = {"starting from playing time": effects(period.overlap, factor),
                "starting from playing time in other seasons": effects(
                    RoleOverlap(model, period.shares, period.known, checks.playing_time_in_other_seasons(period.player_seasons)), factor)}
    model.player_effect_sds = PLAYER_EFFECT_SDS
    original = model.factorise()[0]
    versions["starting from league average, as tested"] = effects(league_average, original)
    model.player_effect_sds = tuple(10 * sd for sd in PLAYER_EFFECT_SDS)
    versions["players hardly pulled toward any start"] = effects(league_average, model.factorise()[0])
    model.player_effect_sds = PLAYER_EFFECT_SDS_BESIDE_PLAYING_TIME
    slopes, slope_covariance = estimates_with_covariance(league_average.equations(
        factor, terms=np.column_stack([checks.on_floor(model, playing_time), league_average.overlap])))
    left_out = np.array([checks.effects_without_game_group(period.overlap, group)[0] for group in range(GAME_GROUPS)])
    return {"versions": versions, "margins_from_left_out_games": checks.margins_from_left_out_games(left_out).tolist(),
            "points_per_log_possession": {"scored": float(slopes[0]), "allowed": float(slopes[1]),
                                          "standard_errors": np.sqrt(np.diag(slope_covariance))[:2].tolist()},
            "log_likelihood_gained_on_unseen_games": checks.gain_on_unseen_games(period.overlap, PLAYER_EFFECT_SDS, PLAYER_EFFECT_SDS_BESIDE_PLAYING_TIME),
            "by_season": checks.effects_by_season(period.overlap, period.seasons), "next_to_talent": checks.next_to_talent(period.overlap, factor),
            "next_to_game_situation": checks.next_to_game_situation(period.possessions, period.player_seasons, period.shares, period.known, playing_time,
                                                                    PLAYER_EFFECT_SDS_BESIDE_PLAYING_TIME)}


def revise():
    """Made after the clean test, so it is a correction and not a second confirmation."""
    recent, older = Parallel(WORKERS)(delayed(_revised_period)(build) for build in (learning_period, test_period))
    both = {}
    for name in recent["versions"]:
        a, b = recent["versions"][name], older["versions"][name]
        weight = np.array([a["standard_errors"], b["standard_errors"]]) ** -2.0
        both[name] = {"effects": ((np.array([a["effects"], b["effects"]]) * weight).sum(0) / weight.sum(0)).tolist(),
                      "standard_errors": (weight.sum(0) ** -.5).tolist()}
    write(REPORTS_FOLDER / "role_overlap_revised.json", {"roles": list(ROLES), "2020-21 to 2025-26": recent, "2014-15 to 2019-20": older, "both_periods": both})


def why():
    result = {}
    for label, build in (("2020-21 to 2025-26", learning_period), ("2014-15 to 2019-20", test_period)):
        period = build(revised=True)
        shots = load_shots(period.seasons)
        result[label] = {
            "shots": shots_by_kind_and_shooter(period.overlap, period.factor, period.possessions, shots, period.player_seasons,
                                               period.shares).to_dict("records"),
            "same_shooter": same_shooter(period.possessions, shots, period.player_seasons, period.shares, period.known)}
    write(REPORTS_FOLDER / "role_overlap_reasons.json", result)


def together():
    """Uses the committed overlap of 2014-20, like `duos`, so the predicted differences are the same."""
    checks = json.loads((REPORTS_FOLDER / "duo_estimates_checks.json").read_text(encoding="utf-8"))
    earlier, period = checks["creator_overlap"]["2014-15 to 2019-20"], learning_period(revised=True)
    model, players = period.overlap.player_model, period.player_seasons
    pairs = shared_possessions(model.lineup_rows[0], model.possessions).reset_index()
    pairs = pairs[(pairs.possessions >= MAIN_DUO_POSSESSIONS) & period.known[pairs["first"]] & period.known[pairs["second"]]]
    first, second = pairs["first"].values, pairs["second"].values
    season = players.season.values

    def by_season(estimates, rows_a, rows_b, sizes, with_error=False):
        """{sizes: table} for duos given as rows of player_seasons, in their order; and the evidence for each."""
        solution = estimates.solve(model.select(estimates.lineup_mask)[2])
        found, evidence = {size: [] for size in sizes}, dict.fromkeys(sizes, 0.0)
        for year in period.seasons:
            chosen = np.flatnonzero(season[rows_a] == year)
            fit = DuosInOneModel(estimates, solution, year)
            for size in sizes:
                table = fit.solve(size).table(rows_a[chosen], rows_b[chosen], with_error)
                found[size].append(table.set_index(chosen))
                evidence[size] += fit.evidence
        return {size: pd.concat(tables).sort_index() for size, tables in found.items()}, evidence

    table = by_season(DuoEstimates(period.overlap, period.shares, period.known, earlier), first, second, (DUO_SIZES,), True)[0][DUO_SIZES]
    # Learn from half of the games, compare with the other half: hardly pulled, pulled as chosen, no duo numbers.
    sizes, rows = {"hardly regularized": (10.0, 10.0), "as used": DUO_SIZES, "sum of ratings and predicted difference only": (1e-3, 1e-3)}, []
    for half in (0, 1):
        unseen = check_on_other_half(period.overlap, period.shares, period.known, earlier, half, minimum=MAIN_DUO_POSSESSIONS)
        estimates = DuoEstimates(period.overlap, period.shares, period.known, earlier, model.lineups.game_group.values % 2 == half)
        tables, _ = by_season(estimates, unseen["first"].values, unseen["second"].values, tuple(sizes.values()))
        rows.append(pd.DataFrame({name: tables[size].combined_rating.values for name, size in sizes.items()}).assign(
            seen=unseen.seen, weight=1 / unseen.chance_error ** 2))
    rows, kept = pd.concat(rows), {}
    for name in sizes:
        x, w = rows[name] - np.average(rows[name], weights=rows.weight), rows.weight
        kept[name] = {"share_of_a_gap_that_shows_up_again": float((w * x * rows.seen).sum() / (w * x ** 2).sum()),
                      "typical_error": float(np.sqrt(np.average((rows.seen - rows[name]) ** 2, weights=w)))}
    names = pd.DataFrame({"season": [f"{s}-{(s + 1) % 100:02d}" for s in season[first]], "team": players.team.values[first],
                          "player_a_id": players.player_id.values[first], "player_b_id": players.player_id.values[second],
                          "player_a": players.name.values[first], "player_b": players.name.values[second],
                          "shared_offensive_possessions": pairs.possessions.astype(int).values})
    table = pd.concat([names, table], axis=1)
    table.round(3).sort_values(["season", "combined_rating"], ascending=[False, False]).to_csv(REPORTS_FOLDER / "main_duos.csv", index=False)
    published = pd.read_csv(REPORTS_FOLDER / "duo_estimates.csv").set_index(["season", "player_a_id", "player_b_id"])
    published = published.reindex(pd.MultiIndex.from_frame(table[["season", "player_a_id", "player_b_id"]]))
    assert np.abs(published.role_overlap.values - table.predicted_difference).max() < .002
    beyond = table.difference - table.predicted_difference
    write(REPORTS_FOLDER / "main_duos_checks.json", {
        "duos": len(table), "fewest_shared_offensive_possessions": MAIN_DUO_POSSESSIONS, "sizes_offense_defense": DUO_SIZES,
        "difference": {"typical_size": float(table.difference.std()), "lowest": float(table.difference.min()), "highest": float(table.difference.max()),
                       "typical_95_percent_margin": float(1.96 * table.difference_error.median()),
                       "clearly_not_zero": float((table.difference.abs() > 1.96 * table.difference_error).mean()),
                       "average_from_worst_to_best_fifth_by_sum": table.difference.groupby(pd.qcut(table.sum_of_two, 5, labels=False)).mean().tolist(),
                       "typical_size_beyond_predicted": float(beyond.std())},
        "rating_moves_from_duo_estimates_at_most": float(np.abs(table.rating_a - published.offense_a.values - published.defense_a.values).max()),
        "other_half_of_the_games": kept,
        "predicted_difference": {"typical_size": float(table.predicted_difference.std()), "lowest": float(table.predicted_difference.min()), "highest": float(table.predicted_difference.max())}})


def duos():
    earlier = test_period(revised=True)
    from_earlier = creator_overlap_alone(earlier.overlap, earlier.factor)
    del earlier
    period = learning_period(revised=True)
    model = period.overlap.player_model
    recent = creator_overlap_alone(period.overlap, period.factor)
    estimates = DuoEstimates(period.overlap, period.shares, period.known, from_earlier)
    solution = estimates.solve(model.points_per_100)
    together = shared_possessions(model.lineup_rows[0], model.possessions).reset_index()
    together = together[(together.possessions >= MINIMUM_DUO_POSSESSIONS) & period.known[together["first"]] & period.known[together["second"]]]
    first, second = together["first"].values, together["second"].values
    table = estimates.duos(first, second, solution)
    players = period.player_seasons
    names = pd.DataFrame({"season": [f"{s}-{(s + 1) % 100:02d}" for s in players.season.values[first]],
                          "player_a_id": players.player_id.values[first], "player_b_id": players.player_id.values[second],
                          "player_a": players.name.values[first], "player_b": players.name.values[second],
                          "shared_offensive_possessions": together.possessions.astype(int).values,
                          "shot_creator_a": period.shares[first, 0], "shot_creator_b": period.shares[second, 0]})
    pd.concat([names, table], axis=1).round(3).sort_values(["season", "whole_duo"], ascending=[False, False]).to_csv(
        REPORTS_FOLDER / "duo_estimates.csv", index=False)
    halves = [check_on_other_half(period.overlap, period.shares, period.known, from_earlier, half) for half in (0, 1)]
    creators = [half[(period.shares[half["first"], 0] >= .5) & (period.shares[half["second"], 0] >= .5)] for half in halves]
    sizes = (1e-3, .2, .35, .5, .65, .8, .95, 1.1)
    evidence = {side: sum(Parallel(WORKERS, max_nbytes="1M")(delayed(evidence_for_unexplained_duo_size)(
        period.overlap, season, solution[1][-1] if side == 0 else 0.0, side, sizes) for season in period.seasons)) for side in (0, 1)}
    write(REPORTS_FOLDER / "duo_estimates_checks.json", {
        "evidence_for_unexplained_duo_size": {"sizes": sizes, "offense": evidence[0].tolist(), "defense": evidence[1].tolist()},
        "creator_overlap": {"2014-15 to 2019-20": from_earlier, "2020-21 to 2025-26": recent, "combined": [float(solution[1][-1]), estimates.overlap_error()]},
        "average_shot_creator_share": estimates.average_creation, "duos": len(table), "unexplained_duo_sd": UNEXPLAINED_DUO_SD,
        "typical_range_half_width": float((1.96 * table.standard_error).median()),
        "clearly_better_than_two_average_players": float((table.low > 0).mean()), "clearly_worse": float((table.high < 0).mean()),
        "other_half_of_the_games": compare_with_seen(pd.concat(halves, ignore_index=True)),
        "other_half_two_shot_creators": compare_with_seen(pd.concat(creators, ignore_index=True), groups=3),
        "simulated": simulated_coverage(estimates, first, second)})


if __name__ == "__main__":
    {"learn": learn, "test": test, "revise": revise, "why": why, "duos": duos, "together": together}[sys.argv[1] if len(sys.argv) > 1 else "learn"]()
