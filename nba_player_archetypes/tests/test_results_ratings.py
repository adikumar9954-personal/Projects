import numpy as np
import pandas as pd

from models.results_ratings import RATINGS, Pull, Results, check_rating, learn_pull, pool, rate_players, rolling_window


def simulated(skill_points, players=1500, seed=0):
    """Halves of a season for players with known skill, in make-rate points."""
    random = np.random.default_rng(seed)
    skill = random.normal(0, skill_points / 100, players)
    attempts = random.integers(5, 300, (2, players))
    odd, even = (random.binomial(n, np.clip(.45 + skill, 0, 1)) / n - .45 for n in attempts)
    total = attempts.sum(0)
    return skill, Results(odd, even, (odd * attempts[0] + even * attempts[1]) / total, *attempts.astype(float), total.astype(float))


def test_no_attempts_means_exactly_average_and_more_attempts_mean_less_pull():
    rating, deviation = Pull(.05 ** 2, .25).rate(np.array([.1, .1, .1]), np.array([0.0, 50.0, 500.0]))
    assert rating[0] == 0 and rating[0] < rating[1] < rating[2] < .1
    assert deviation[0] == .05 and (np.diff(deviation) < 0).all()


def test_half_of_a_result_is_believed_at_the_stated_attempts():
    pull = Pull(.05 ** 2, .25)
    assert np.isclose(pull.rate(np.array([.08]), np.array([pull.half_believed_at]))[0][0], .04)


def test_planted_skill_is_recovered_and_ranges_are_honest():
    skill, results = simulated(5)
    pull = learn_pull(results)
    assert .043 < np.sqrt(pull.skill_variance) < .057
    rating, deviation = pull.rate(results.full, results.attempts)
    assert .93 < (np.abs(skill - rating) <= 1.96 * deviation).mean() < .97
    assert ((rating - skill) ** 2).mean() < ((results.full - skill) ** 2).mean()


def test_pure_luck_collapses_to_average():
    _, results = simulated(0)
    rating, _ = learn_pull(results).rate(results.full, results.attempts)
    assert np.abs(rating).max() < .02 < np.abs(results.full).max()


def test_plus_is_good_on_offence_and_defence():
    rows = []
    for name, (kind, _) in RATINGS.items():
        for unit, made in enumerate((70, 30)):
            rows += [(unit, half, kind, float(made), 50.0, 100.0) for half in ("odd", "even")]
    shooting = pd.DataFrame(rows, columns=["unit", "half", "kind", "made", "expected", "attempts"]).set_index(["unit", "half", "kind"])
    ratings, _ = rate_players(shooting, pd.DataFrame({"season": 2020, "player_id": [1, 2]}))
    assert all(table.rating[0] > 0 > table.rating[1] for name, table in ratings.items() if name != "Defending two-point shots")
    assert ratings["Defending two-point shots"].rating[0] < 0 < ratings["Defending two-point shots"].rating[1]


def two_seasons_of_the_same_players(seed):
    skill, results = simulated(5, 1000, seed)
    random = np.random.default_rng(1000 + seed)
    for half, attempts in (("odd", results.odd_attempts), ("even", results.even_attempts)):
        # Rows i and i + 500 are one player in two seasons, with the same skill.
        setattr(results, half, random.binomial(attempts.astype(int), .45 + np.tile(skill[:500], 2)) / attempts - .45)
    results.full = (results.odd * results.odd_attempts + results.even * results.even_attempts) / results.attempts
    seasons = pd.DataFrame({"season": np.repeat([2020, 2021], 500), "player_id": np.tile(np.arange(500), 2),
                            "main_team_id": np.r_[np.zeros(500), np.arange(500) % 2]})
    seasons.index.name = "unit"
    return check_rating(results, seasons, np.full((1000, 2), .5), 0)


def test_check_finds_skill_that_lasts_into_the_next_season():
    checks = [two_seasons_of_the_same_players(seed) for seed in range(8)]     # one league alone is too noisy
    for group in ("rating", "rating_same_team", "rating_changed_team"):
        assert abs(np.mean([check["next_season"][group]["slope"] for check in checks]) - 1) < .06
    for check in checks:
        assert check["next_season"]["rating"]["explained"] > check["next_season"]["raw_percentage_explained"]
        assert abs(check["share_of_lasting_differences_the_blend_already_explains"]) < .1
    for period in ("next_season", "even_games_from_odd_games"):
        assert .935 < np.mean([check["share_of_results_inside_95_percent_range"][period] for check in checks]) < .965


def test_a_rating_covers_its_season_and_the_two_before_it():
    # Player 1 misses 2022; player 2 shares no seasons with player 1's ratings.
    seasons = pd.DataFrame({"season": [2020, 2021, 2023, 2024, 2020, 2023], "player_id": [1, 1, 1, 1, 2, 2]})
    window = rolling_window(seasons).toarray()
    assert [np.flatnonzero(row).tolist() for row in window] == [[0], [0, 1], [1, 2], [2, 3], [4], [5]]


def test_pooling_counts_every_attempt_equally_and_ignores_later_seasons():
    seasons = pd.DataFrame({"season": [2020, 2021, 2022], "player_id": 1})
    full, attempts = np.array([.10, -.05, .30]), np.array([100.0, 300.0, 50.0])
    pooled = pool(Results(full, full, full, attempts, attempts, attempts), rolling_window(seasons))
    assert np.allclose(pooled.full, [.10, -5 / 400, 10 / 450]) and np.allclose(pooled.attempts, [100, 400, 450])
