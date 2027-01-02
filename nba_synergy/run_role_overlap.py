"""Do two players who fill the same role get in each other's way?

    python run_role_overlap.py learn     2020-21 to 2025-26: estimate the overlaps and write the predictions
    python run_role_overlap.py test      2014-15 to 2019-20: check the predictions, once
    python run_role_overlap.py revise    both periods again with a better starting point for every player
    python run_role_overlap.py collapsed both periods with roles that count whom players guard only once
    python run_role_overlap.py why       both periods: which shots stop going in, and whose?
    python run_role_overlap.py duos      what today's players and duos are worth, older games counting less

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
from data.minutes_together import minutes_together
from models import role_overlap_checks as checks
from models.current_ratings import (DUO_SDS, PLAYER_SDS, QUARTERS, SEASONS_UNTIL_HALF, CurrentRatings, QuarterlyResults, compare_with_seen,
                                    next_quarters, shared_possessions)
from models.earlier_season_roles import COLLAPSED_ROLE_FILE, ROLES, estimate_roles, load_roles, recovery, style_measures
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
DUO_MINUTES_THIS_SEASON = 100                 # together in the latest season, so that the list has today's duos
MAIN_DUO_MINUTES = 750                        # together since 2020-21: what both reports show unless asked for less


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


def measured_estimates(seasons, known_seasons=LEARNING_SEASONS, roles=None):
    """Roles estimated from basic style measures, never from a player's own known roles."""
    known, target = style_measures(known_seasons), style_measures(seasons)
    return estimate_roles(target, known, load_roles() if roles is None else roles, leave_player_out=True)[target.measured]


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


def _versions(period) -> dict:
    """The four overlaps for every way of setting where a player's rating starts. `period` is a revised one."""
    model, factor = period.overlap.player_model, period.factor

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
    return versions


def _revised_period(build) -> dict:
    period = build(revised=True)
    model, factor, playing_time = period.overlap.player_model, period.factor, playing_time_scale(period.player_seasons.possessions)
    versions, league_average = _versions(period), RoleOverlap(model, period.shares, period.known)
    slopes, slope_covariance = estimates_with_covariance(league_average.equations(
        factor, terms=np.column_stack([checks.on_floor(model, playing_time), league_average.overlap])))
    left_out = np.array([checks.effects_without_game_group(period.overlap, group)[0] for group in range(GAME_GROUPS)])
    return {"versions": versions, "margins_from_left_out_games": checks.margins_from_left_out_games(left_out).tolist(),
            "points_per_log_possession": {"scored": float(slopes[0]), "allowed": float(slopes[1]),
                                          "standard_errors": np.sqrt(np.diag(slope_covariance))[:2].tolist()},
            "log_likelihood_gained_on_unseen_games": checks.gain_on_unseen_games(period.overlap, PLAYER_EFFECT_SDS, PLAYER_EFFECT_SDS_BESIDE_PLAYING_TIME),
            "shot_creators_only": checks.creator_overlap_alone(period.overlap, factor),
            "by_season": checks.effects_by_season(period.overlap, period.seasons), "next_to_talent": checks.next_to_talent(period.overlap, factor),
            "next_to_game_situation": checks.next_to_game_situation(period.possessions, period.player_seasons, period.shares, period.known, playing_time,
                                                                    PLAYER_EFFECT_SDS_BESIDE_PLAYING_TIME)}


def _both_periods(recent, older) -> dict:
    """Each version's two estimates, averaged by how precise they are."""
    both = {}
    for name in recent:
        a, b = recent[name], older[name]
        weight = np.array([a["standard_errors"], b["standard_errors"]]) ** -2.0
        both[name] = {"effects": ((np.array([a["effects"], b["effects"]]) * weight).sum(0) / weight.sum(0)).tolist(),
                      "standard_errors": (weight.sum(0) ** -.5).tolist()}
    return both


def _collapsed_period(build, older) -> dict:
    """Everything `revise` estimates for the overlaps, with the other roles, and how far each estimate moved."""
    period, roles = build(revised=True), load_roles(COLLAPSED_ROLE_FILE)
    published_mixes = measured_estimates(period.seasons) if older else load_roles()
    published, published_versions = period.overlap, _versions(period)
    mixes, result = measured_estimates(period.seasons, roles=roles), {}
    if not older:
        result["recovery"], mixes = recovery(mixes, roles), roles
    # Shares can spread more or less than before, which alone rescales "two pure creators". These allow a fair comparison.
    result["typical_difference_in_shot_creation"] = {"published": float(published_mixes[ROLES[0]].std()), "collapsed": float(mixes[ROLES[0]].std())}
    shares, known = align_roles(period.player_seasons, mixes)
    assert (known == period.known).all()                     # the same players in both, so only their mixes differ
    period.shares = shares
    period.overlap = RoleOverlap(published.player_model, shares, known, published.starting_point)
    result["versions"], result["published_versions"] = _versions(period), published_versions
    result["shot_creators_only"] = checks.creator_overlap_alone(period.overlap, period.factor)
    result["by_season"] = checks.effects_by_season(period.overlap, period.seasons)

    def without(group):
        kept = published.player_model.lineups.game_group.values != group
        factor, _ = published.player_model.factorise(kept)
        return [estimates_with_covariance(overlap.equations(factor, lineup_mask=kept))[0] for overlap in (period.overlap, published)]

    left_out = np.array([without(group) for group in range(GAME_GROUPS)])
    result["margins_from_left_out_games"] = checks.margins_from_left_out_games(left_out[:, 0]).tolist()
    result["moved_by"] = (np.array(result["versions"]["starting from playing time"]["effects"])
                          - published_versions["starting from playing time"]["effects"]).tolist()
    result["moved_by_standard_errors"] = checks.margins_from_left_out_games(left_out[:, 0] - left_out[:, 1]).tolist()
    return result


def collapsed():
    """Does the overlap depend on whom players guard being described by 19 overlapping measures? Collapsing them into three
    changes the roles (../nba_player_archetypes/export_roles_with_guarding_collapsed.py); everything after that is the same.
    Both periods have been seen before, so this is a check and not a new test."""
    recent, older = Parallel(WORKERS)(delayed(_collapsed_period)(build, old) for build, old in ((learning_period, False), (test_period, True)))
    alone = np.array([recent["shot_creators_only"], older["shot_creators_only"]])
    weight = alone[:, 1] ** -2.0
    write(REPORTS_FOLDER / "role_overlap_guarding_collapsed.json", {
        "roles": list(ROLES), "2020-21 to 2025-26": recent, "2014-15 to 2019-20": older,
        "both_periods": _both_periods(recent["versions"], older["versions"]),
        "shot_creators_only_both_periods": [float(alone[:, 0] @ weight / weight.sum()), float(weight.sum() ** -.5)]})


def revise():
    """Made after the clean test, so it is a correction and not a second confirmation."""
    recent, older = Parallel(WORKERS)(delayed(_revised_period)(build) for build in (learning_period, test_period))
    both = _both_periods(recent["versions"], older["versions"])
    # With only the overlap that passed the test in the model. This is the size the duo ratings use.
    alone = np.array([recent.pop("shot_creators_only"), older.pop("shot_creators_only")])
    weight = alone[:, 1] ** -2.0
    alone = {"2020-21 to 2025-26": alone[0].tolist(), "2014-15 to 2019-20": alone[1].tolist(),
             "both_periods": [float(alone[:, 0] @ weight / weight.sum()), float(weight.sum() ** -.5)]}
    write(REPORTS_FOLDER / "role_overlap_revised.json", {"roles": list(ROLES), "shot_creators_only": alone, "2020-21 to 2025-26": recent, "2014-15 to 2019-20": older, "both_periods": both})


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


def duos():
    """One current rating per player and per duo, from every game since 2020-21 with older games counting less."""
    overlap = json.loads((REPORTS_FOLDER / "role_overlap_revised.json").read_text(encoding="utf-8"))["shot_creators_only"]["both_periods"]
    possessions, counts = load_all_seasons(LEARNING_SEASONS)
    players, shares = list_player_seasons(possessions, counts), load_roles()[ROLES[0]]
    results, latest = QuarterlyResults(possessions, shares), max(LEARNING_SEASONS)
    names = players[players.season == latest].set_index("player_id").reindex(results.player_ids)
    creation = {season: shares.reindex(pd.MultiIndex.from_product([[season], results.player_ids])).values for season in LEARNING_SEASONS}

    model = CurrentRatings(results, overlap)
    minutes = minutes_together(LEARNING_SEASONS)
    minutes = minutes[minutes["first"] != minutes["second"]]
    together = minutes.groupby(["first", "second"]).minutes.sum().to_frame()
    together["this_season"] = minutes[minutes.season == latest].groupby(["first", "second"]).minutes.sum()
    shared = shared_possessions(results.lineup_rows[0], results.possessions).possessions
    shared.index = pd.MultiIndex.from_arrays([results.player_ids[shared.index.get_level_values(k)] for k in (0, 1)])
    together["possessions"] = shared.reindex(together.index)
    together = together[together.this_season >= DUO_MINUTES_THIS_SEASON].reset_index()
    first, second, share = (*(np.searchsorted(results.player_ids, together[k].values) for k in ("first", "second")), creation[latest])
    rated = ~np.isnan(share[first] + share[second])
    together, first, second = together[rated], first[rated], second[rated]
    table = pd.concat([pd.DataFrame({
        "team": names.team.values[first], "player_a_id": results.player_ids[first], "player_b_id": results.player_ids[second],
        "player_a": names.name.values[first], "player_b": names.name.values[second],
        "minutes_together": together.minutes.values, "of_these_in_2025_26": together.this_season.values,
        "shared_offensive_possessions": together.possessions.astype(int).values,
        "shot_creator_a": share[first], "shot_creator_b": share[second]}), model.duos(first, second, share[first], share[second])], axis=1)
    table.round(3).sort_values("combined_rating", ascending=False).to_csv(REPORTS_FOLDER / "duo_ratings.csv", index=False)
    playing = np.flatnonzero(names.name.notna().values)
    single = model.players(playing)
    single.insert(1, "name", names.name.values[playing])
    single.insert(2, "team", names.team.values[playing])
    single["possessions_since_2020_21"] = sum(s[3].sum(axis=0) for s in results.sums)[playing].astype(int)
    single.round(3).sort_values("rating", ascending=False).to_csv(REPORTS_FOLDER / "player_ratings.csv", index=False)
    del model

    # Every second quarter from the third season on: rate from the games before it, compare with what happened in it.
    tested = range(2 * QUARTERS + 1, len(results.sums), 2)
    by_quarter = {quarter: creation[min(LEARNING_SEASONS) + quarter // QUARTERS] for quarter in tested}
    seen = pd.concat(Parallel(WORKERS, max_nbytes="1M")(delayed(next_quarters)(results, by_quarter, overlap, quarter) for quarter in tested))
    team = players.set_index(["season", "player_id"]).team
    seen["team_season"] = [f"{team[(min(LEARNING_SEASONS) + q // QUARTERS, results.player_ids[a])]} {q // QUARTERS}" for q, a in zip(seen.quarter, seen["first"])]
    gained = seen.groupby(["quarter", "sizes"]).improvement.first().unstack()
    gained = gained["as used"] - gained["no numbers for duos"]
    listed, table = len(table), table[table.minutes_together >= MAIN_DUO_MINUTES]
    difference = table.difference
    write(REPORTS_FOLDER / "duo_ratings_checks.json", {
        "creator_overlap": overlap, "average_shot_creator_share": results.average_creation, "players": len(single),
        "duos_listed": listed, "fewest_minutes_in_2025_26": DUO_MINUTES_THIS_SEASON,
        "main_duos": len(table), "fewest_minutes_of_main_duos": MAIN_DUO_MINUTES,      # the numbers below are about these
        "seasons_until_a_game_counts_half": SEASONS_UNTIL_HALF, "typical_differences": {"players": PLAYER_SDS, "duos": DUO_SDS},
        "combined_rating": {"typical_95_percent_margin": float(1.96 * table.combined_rating_error.median()),
                            "clearly_better_than_two_average_players": float((table.combined_rating > 1.96 * table.combined_rating_error).mean()),
                            "clearly_worse": float((table.combined_rating < -1.96 * table.combined_rating_error).mean())},
        "difference": {"typical_size": float(difference.std()), "lowest": float(difference.min()), "highest": float(difference.max()),
                       "typical_95_percent_margin": float(1.96 * table.difference_error.median()),
                       "clearly_not_zero": int((difference.abs() > 1.96 * table.difference_error).sum()),
                       "typical_size_beyond_predicted": float(table.beyond_predicted.std()), "lowest_predicted": float(table.predicted_difference.min())},
        "next_quarter": {name: compare_with_seen(rows, rows.team_season) for name, rows in seen.groupby("sizes")},
        "gained_by_giving_duos_a_number": {"log_likelihood": float(gained.sum()), "standard_error": float(gained.std() * len(gained) ** .5)}})


if __name__ == "__main__":
    {"learn": learn, "test": test, "revise": revise, "collapsed": collapsed, "why": why, "duos": duos}[sys.argv[1] if len(sys.argv) > 1 else "learn"]()
