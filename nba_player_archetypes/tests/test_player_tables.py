import numpy as np

from models.learned_distance import candidate_projections, self_identification
from models.player_profiles import split_players


def test_players_never_straddle_groups():
    ids = np.repeat(np.arange(100), 3)
    groups = split_players(ids, (0.5, 0.25, 0.25), 0)
    assert all(len(set(groups[ids == player])) == 1 for player in range(100))
    assert np.bincount(groups[::3]).tolist() == [50, 25, 25]


def test_learned_distance_ignores_noise_features():
    random = np.random.default_rng(0)
    style = random.normal(size=(300, 3))
    halves = [np.hstack([style + random.normal(0, 0.3, style.shape), random.normal(0, 5, (300, 20))]) for _ in range(2)]
    odd, even = halves
    candidates = candidate_projections(odd[:150], even[:150], (0.4,))
    everyone, season = np.ones(150, bool), np.zeros(150)
    scores = {name: self_identification(odd[150:], even[150:], projection, season, everyone)["rate"]
              for name, projection in candidates.items()}
    assert scores["whitened, then weighted by reliability, shrinkage 0.4"] > scores["unweighted"] + 0.2
