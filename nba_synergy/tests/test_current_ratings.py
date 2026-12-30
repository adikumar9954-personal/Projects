"""Current ratings on a small league where every true value is known."""
import numpy as np
import pandas as pd
import pytest

from models.current_ratings import (DUO_SDS, PLAYER_SDS, CurrentRatings, QuarterlyResults, add_quarters, fading, next_quarters,
                                    shared_possessions)
from models.pair_synergy_model import DEFENSE_COLUMNS, OFFENSE_COLUMNS
from models.why_creators_overlap import _within_player

PLAYERS, OVERLAP = 14, (-6.0, 1.0)


def make_league(change=0.0, games=240, each=60, seed=5):
    """Two seasons. Player 0 gets better by `change` on offense in the second one."""
    random = np.random.default_rng(seed)
    creation = random.random(PLAYERS)
    offense, defense = random.normal(0, 2, PLAYERS), random.normal(0, 2, PLAYERS)
    rows, points = [], []
    for game in range(games):
        season, ten = 2020 + game // (games // 2), random.permutation(PLAYERS)[:10]
        value = offense + np.eye(PLAYERS)[0] * change * (season == 2021)
        expected = 110 + value[ten[:5]].sum() - defense[ten[5:]].sum()
        rows += [[season, game, game % 2, 0, *ten]] * each
        points.append(expected / 100 + random.normal(0, 1.183, each))
    table = pd.DataFrame(rows, columns=["season", "gameId", "home", "margin", *OFFENSE_COLUMNS, *DEFENSE_COLUMNS]).assign(pts=np.concatenate(points))
    shares = pd.Series(np.tile(creation, 2), index=pd.MultiIndex.from_product([[2020, 2021], np.arange(PLAYERS)]))
    return table, shares, creation, offense, defense


@pytest.fixture(scope="module")
def league():
    table, shares, *truth = make_league()
    return table, QuarterlyResults(table, shares), truth


def test_quarters_follow_the_schedule(league):
    quarter = add_quarters(league[0]).drop_duplicates("gameId").quarter.values
    assert (np.diff(quarter) >= 0).all() and (np.bincount(quarter) == 30).all() and len(np.bincount(quarter)) == 8


def test_a_game_counts_half_after_the_chosen_time():
    assert np.isclose(fading(6)[0], .5) and fading(6)[-1] == 1 and np.isclose(fading(8, 1)[0], .25)


def test_match_solving_everything_at_once_possession_by_possession(league):
    table, results, (creation, *_) = league
    model, count = CurrentRatings(results, OVERLAP), len(table)
    table = add_quarters(table)
    weight, on_floor = fading(7)[table.quarter.values], np.zeros((2, count, PLAYERS))
    for side, columns in enumerate((OFFENSE_COLUMNS, DEFENSE_COLUMNS)):
        on_floor[side][np.arange(count)[:, None], table[columns].values] = 1
    start, above = model.start, creation - results.average_creation
    keys = [divmod(code, PLAYERS) for code in results.duo_codes[0]]
    assert len(keys) == PLAYERS * (PLAYERS - 1) // 2 and (results.duo_codes[0] == results.duo_codes[1]).all()
    duos = [np.column_stack([on_floor[side][:, a] * on_floor[side][:, b] for a, b in keys]) for side in (0, 1)]
    meeting = sum(above[a] * above[b] * duos[0][:, k] for k, (a, b) in enumerate(keys))
    context = pd.get_dummies(table.quarter, dtype=float).values, pd.get_dummies(table.home, dtype=float).values
    everything = np.column_stack([*on_floor, *duos, *context, *(side @ start for side in on_floor)])
    kept = np.array([duo.T @ weight for duo in duos]).min() >= 300
    assert kept, "every duo should have a number of its own here"
    sizes = np.repeat([*PLAYER_SDS, *DUO_SDS], [PLAYERS, PLAYERS, len(keys), len(keys)])
    penalty = np.r_[118.3 ** 2 / sizes ** 2, np.full(everything.shape[1] - len(sizes), 1e-3)]
    square = np.linalg.inv((everything * weight[:, None]).T @ everything + np.diag(penalty))
    solve = lambda size: square @ (everything.T @ (weight * (table.pts.values * 100 - size * meeting)))
    recent = [side[table.quarter >= 4].sum(0) / side[table.quarter >= 4].sum() for side in on_floor]

    def depends(a, b):
        total = np.zeros(everything.shape[1])
        for side, sign in ((0, 1), (1, -1)):
            for player in (a, b):
                total[side * PLAYERS:(side + 1) * PLAYERS] += sign * (np.eye(PLAYERS)[player] - recent[side])
                total[-2 + side] += sign * (start[player] - recent[side] @ start)
            total[2 * PLAYERS + side * len(keys) + keys.index((min(a, b), max(a, b)))] += sign
        return total

    first, second = np.array([0, 9, 4]), np.array([1, 3, 12])
    found = model.duos(first, second, creation[first], creation[second])
    for k, (a, b) in enumerate(zip(first, second)):
        whole = lambda size: depends(a, b) @ solve(size) + size * above[a] * above[b]
        assert np.isclose(found.combined_rating[k], whole(OVERLAP[0]), atol=1e-5)
        from_overlap = whole(OVERLAP[0] + OVERLAP[1]) - whole(OVERLAP[0])
        assert np.isclose(found.combined_rating_error[k], np.hypot(118.3 * np.sqrt(depends(a, b) @ square @ depends(a, b)), from_overlap), rtol=1e-5)
    single = model.players(np.arange(PLAYERS))
    assert np.allclose(found.rating_a, single.rating[first]) and np.allclose(found.rating_b, single.rating[second])


def test_the_parts_add_up(league):
    _, results, (creation, *_) = league
    first, second = np.triu_indices(PLAYERS, 1)
    duos = CurrentRatings(results, OVERLAP).duos(first, second, creation[first], creation[second], with_error=False)
    parts = duos[["offense_a", "offense_b", "together_offense", "defense_a", "defense_b", "together_defense", "predicted_difference"]].sum(axis=1)
    assert np.allclose(parts, duos.combined_rating) and np.allclose(duos.sum_of_two + duos.difference, duos.combined_rating)


def test_ratings_follow_a_player_who_improves():
    table, shares, *_ = make_league(change=12.0, games=1600)
    results = QuarterlyResults(table, shares)
    faded, all_alike = (CurrentRatings(results, weights=w).players(np.arange(PLAYERS)).offense[0] for w in (None, np.ones(8)))
    before = CurrentRatings(results, latest=3).players(np.arange(PLAYERS)).offense[0]
    assert before < all_alike < faded


def test_later_games_do_not_enter_earlier_ratings(league):
    table, results, _ = league
    earlier = QuarterlyResults(add_quarters(table).query("quarter < 5"))
    whole = QuarterlyResults(table)
    assert np.allclose(CurrentRatings(whole, latest=4).players(np.arange(PLAYERS)).rating, CurrentRatings(earlier).players(np.arange(PLAYERS)).rating)


def test_next_quarter_compares_with_games_not_used(league):
    _, results, (creation, *_) = league
    rows = next_quarters(results, {5: creation}, OVERLAP, 5, fewest=50)
    used = rows[rows.sizes == "as used"]
    assert set(rows.sizes) == {"as used", "duos hardly pulled", "no numbers for duos"} and used.combined_rating_error.notna().all()
    assert np.allclose(rows[rows.sizes == "no numbers for duos"].beyond_predicted, 0, atol=1e-3)


def test_shared_possessions_count_each_pair_once():
    table = shared_possessions(np.array([[0, 1, 2, 3, 4], [4, 3, 2, 1, 5]]), np.array([10.0, 5.0]), np.array([1.0, 4.0]))
    assert table.possessions[(3, 4)] == 15 and table.average[(3, 4)] == 2 and table.possessions[(1, 5)] == 5


def test_a_player_is_compared_only_with_himself():
    # Player 1 is far better but always loses 2 beside creators, like player 0.
    player, group = np.repeat([0, 1], 4), np.tile(np.arange(4), 2)
    changes, _ = _within_player(player, group, np.array([5., 3, 3, 3, 50, 48, 48, 48]), np.ones(8), 2)
    assert np.allclose(changes, [-2, -2, -2])
