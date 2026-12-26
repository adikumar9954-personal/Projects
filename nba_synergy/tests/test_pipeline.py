"""Run: python -m pytest tests   (needs one season of data; downloads it if absent)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pytest

from data.ingest import load_pbp
from data.possessions import _is_technical, build_season
from models.archetypes import build_features, fit_archetypes
from models.skills import family_design, score_skills
from models.synergy import DEF, OFF, SIGMA2, TAU, PlayerModel, aggregate, schur, unshrunk

SEASON = 2025


@pytest.fixture(scope="module")
def season():
    return build_season(SEASON)


def test_points_match_final_scores(season):
    """Possession points + technical FTs must equal the scoreboard, every game."""
    poss, _ = season
    d = load_pbp(SEASON)
    final = d.groupby("gameId")[["scoreHome", "scoreAway"]].max().sum(axis=1)
    tech = d[(d.actionType == "freethrow") & (d.shotResult == "Made")]
    tech = tech[[_is_technical(r) for r in tech.itertuples()]].groupby("gameId").size()
    ours = poss.groupby("gameId").pts.sum().add(tech, fill_value=0)
    assert (ours - final).abs().max() == 0


def test_ten_distinct_players(season):
    poss, _ = season
    ids = np.sort(poss[OFF + DEF].values, axis=1)
    assert (np.diff(ids, axis=1) > 0).all()


def test_recovers_planted_synergy(season):
    """Simulate outcomes with known player effects and one known pair effect."""
    poss, counts = season
    table, _ = fit_archetypes(build_features(poss, counts), 9)
    m = PlayerModel(aggregate(poss), table)
    C, P, _ = family_design(m, score_skills(table))
    truth = np.array([-20.0, 0, 0, 0, 0, 0])
    rng, est = np.random.default_rng(1), []
    for _ in range(4):
        u = np.concatenate([np.zeros(m.n_fix)] + [rng.normal(0, t, g.stop - g.start)
                                                  for g, t in zip(m.groups[1:], TAU)])
        m.y = 115 + m.X @ u + P @ truth + rng.normal(size=len(m.w)) * np.sqrt(SIGMA2 / m.w)
        e, se = unshrunk(*schur(m, *m.factor(TAU, SIGMA2), np.column_stack([C, P])), C.shape[1])
        est.append((e - truth) / se)
    z = np.array(est)
    assert np.abs(z.mean(0)).max() < 3 / np.sqrt(4)      # unbiased within noise
    assert .5 < z.std() < 1.6                            # standard errors honest
