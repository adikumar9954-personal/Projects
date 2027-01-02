"""Reading the older play-by-play, splitting points into parts, and estimating roles."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from data.basic_style_measures import count_basic_measures
from data.build_possessions import points_in_parts, value_of_attempts
from data.older_play_by_play import (FOUL, FREE_THROW, HOME_PLAYER, MADE, SUBSTITUTION, _shot_labels, period_starters)
from models.earlier_season_roles import ROLES, estimate_roles, nearest_mix, recovery


def _event(kind, player=0, second=0, detail=1, clock="11:00", team=1):
    person = HOME_PLAYER if player else 0
    return SimpleNamespace(EVENTMSGTYPE=kind, EVENTMSGACTIONTYPE=detail, PCTIMESTRING=clock, PLAYER1_ID=player, PLAYER1_TEAM_ID=team,
                           PERSON1TYPE=person, PLAYER2_ID=second, PLAYER2_TEAM_ID=team if second else np.nan,
                           PERSON2TYPE=HOME_PLAYER if second else 0, PLAYER3_ID=0, PLAYER3_TEAM_ID=np.nan, PERSON3TYPE=0)


def test_starters_are_those_who_act_before_being_substituted_in():
    events = [_event(MADE, 1, second=2), _event(SUBSTITUTION, 3, second=6, clock="8:00"),
              _event(MADE, 6, clock="7:00"), _event(MADE, 4, clock="5:00"), _event(MADE, 5, clock="4:00")]
    assert period_starters(events) == {1: {1, 2, 3, 4, 5}}


def test_a_starter_who_leaves_and_returns_still_counts():
    events = [_event(MADE, 1), _event(SUBSTITUTION, 1, second=2, clock="8:00"), _event(SUBSTITUTION, 2, second=1, clock="5:00")]
    assert period_starters(events) == {1: {1}}


def test_bench_technicals_do_not_make_starters():
    events = [_event(FOUL, 7, detail=11), _event(FREE_THROW, 8, detail=16), _event(MADE, 1)]
    assert period_starters(events) == {1: {1}}


def test_events_logged_just_before_their_own_substitution_do_not_make_starters():
    events = [_event(MADE, 1), _event(FREE_THROW, 9, detail=11, clock="3:00"), _event(SUBSTITUTION, 1, second=9, clock="3:00")]
    assert period_starters(events) == {1: {1}}


def test_shot_labels_match_the_newer_feed():
    kind, label = _shot_labels(pd.Series(["Driving Reverse Layup Shot", "Running Pull-Up Jump Shot", "Alley Oop Dunk Shot", "Jump Shot"]))
    assert list(kind) == ["Layup", "Jump Shot", "DUNK", "Jump Shot"]
    assert label.fillna("").tolist() == ["driving reverse", "running pullup", "alley-oop", ""]


def test_parts_add_up_to_the_points_less_one_number_per_season():
    random = np.random.default_rng(0)
    turnover = random.random(400) < .15
    first = np.where(turnover, 0, random.random(400) * 2)
    second = random.random(400) * (random.random(400) < .2)
    possessions = pd.DataFrame({"season": np.repeat([2020, 2021], 200), "pts": random.integers(0, 4, 400).astype(float),
                                "first_chance_turnover": turnover.astype(int), "first_chance_value": first, "second_chance_value": second})
    leftover = possessions.pts - points_in_parts(possessions).sum(axis=1)
    assert leftover.groupby(possessions.season).std().max() < 1e-12


def test_a_look_is_worth_the_league_average_so_luck_adds_up_to_nothing():
    random = np.random.default_rng(1)
    shots = pd.DataFrame({"actionType": random.choice(["2pt", "3pt"], 3000), "subType": "Jump Shot", "descriptor": None,
                          "shotDistance": random.integers(0, 28, 3000), "shotResult": random.choice(["Made", "Missed"], 3000)})
    value = value_of_attempts(shots)
    points = np.where(shots.actionType == "2pt", 2, 3) * (shots.shotResult == "Made")
    assert abs(value.mean() - points.mean()) < 1e-9


def test_nearest_mix_adds_up_to_one_and_leaves_real_mixes_alone():
    mixes = nearest_mix(np.array([[.2, .3, .1, .4], [1.4, -.2, 0, 0], [.5, .5, .5, .5]]))
    assert np.allclose(mixes.sum(axis=1), 1) and (mixes >= 0).all()
    assert np.allclose(mixes[0], [.2, .3, .1, .4]) and np.allclose(mixes[1], [1, 0, 0, 0]) and np.allclose(mixes[2], .25)


def test_nobody_is_estimated_from_his_own_known_roles():
    random = np.random.default_rng(2)
    index = pd.MultiIndex.from_product([[2020], range(160)], names=["season", "player_id"])
    measures = pd.DataFrame(random.normal(size=(160, 80)), index=index).add_prefix("m").assign(measured=True)
    noise = pd.DataFrame(random.dirichlet(np.ones(4), 160), index=index, columns=ROLES)       # unrelated to the measures
    left_out = recovery(estimate_roles(measures, measures, noise, True), noise)
    seen = recovery(estimate_roles(measures, measures, noise, False), noise)
    assert left_out["Shot creator"] < 0 < .5 < seen["Shot creator"]


def test_contacts_count_fouls_blocks_and_steals():
    columns = dict(gameId=1, subType="", descriptor=None, qualifiers=None, shotDistance=2.0, shotResult=None, xLegacy=0.0, yLegacy=0.0,
                   assistPersonId=np.nan, stealPersonId=np.nan, blockPersonId=np.nan, foulDrawnPersonId=np.nan)
    events = pd.DataFrame([{**columns, "actionType": "foul", "subType": "personal", "personId": 1, "foulDrawnPersonId": 11},
                           {**columns, "actionType": "foul", "subType": "offensive", "personId": 1, "foulDrawnPersonId": 11},
                           {**columns, "actionType": "2pt", "subType": "Layup", "shotResult": "Missed", "personId": 12, "blockPersonId": 1},
                           {**columns, "actionType": "turnover", "personId": 13, "stealPersonId": 1}])
    possessions = pd.DataFrame([{**{f"offense_player_{i}": 11 + i for i in range(5)}, **{f"defense_player_{i}": 1 + i for i in range(5)}}])
    counts, contacts = count_basic_measures(events, possessions, 2014)
    assert set(contacts.opponent_id) == {11, 12, 13} and contacts.contacts.sum() == 3
    assert counts.set_index("player_id").offensive_fouls[1] == 1
