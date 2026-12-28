"""Run: python -m pytest tests   (needs one season of data; downloads it if absent)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pytest

from data.build_possessions import _is_technical, build_season_possessions
from data.download_play_by_play import load_play_by_play
from models.pair_synergy_model import (DEFENSE_COLUMNS, OFFENSE_COLUMNS, PLAYER_EFFECT_SDS, POSSESSION_VARIANCE,
                                       PairEquations, PlayerEffectsModel, group_possessions)
from models.player_archetypes import assign_archetypes, build_player_seasons
from models.player_skills import score_skills, skill_group_pair_terms

SEASON = 2025


@pytest.fixture(scope="module")
def season_data():
    return build_season_possessions(SEASON)


def test_points_match_final_scores(season_data):
    """Possession points + technical free throws must equal the scoreboard, every game."""
    possessions, _ = season_data
    events = load_play_by_play(SEASON)
    final_scores = events.groupby("gameId")[["scoreHome", "scoreAway"]].max().sum(axis=1)
    made_free_throws = events[(events.actionType == "freethrow") & (events.shotResult == "Made")]
    is_technical = [_is_technical(event) for event in made_free_throws.itertuples()]
    technical_points = made_free_throws[is_technical].groupby("gameId").size()
    our_points = possessions.groupby("gameId").pts.sum().add(technical_points, fill_value=0)
    assert (our_points - final_scores).abs().max() == 0


def test_ten_distinct_players(season_data):
    possessions, _ = season_data
    player_ids = np.sort(possessions[OFFENSE_COLUMNS + DEFENSE_COLUMNS].values, axis=1)
    assert (np.diff(player_ids, axis=1) > 0).all()


def test_recovers_planted_synergy(season_data):
    """Simulate outcomes with known player effects and one known pair effect."""
    possessions, player_counts = season_data
    player_seasons = assign_archetypes(build_player_seasons(possessions, player_counts))
    model = PlayerEffectsModel(group_possessions(possessions), player_seasons)
    controls, pair_terms, _ = skill_group_pair_terms(model, score_skills(player_seasons))
    planted_effects = np.array([-20.0, 0, 0, 0, 0, 0])
    rng, errors_in_se = np.random.default_rng(1), []
    for _ in range(4):
        player_effects = np.concatenate([np.zeros(model.context_count)] + [
            rng.normal(0, effect_sd, columns.stop - columns.start)
            for columns, effect_sd in zip(model.effect_groups, PLAYER_EFFECT_SDS)])
        noise = rng.normal(size=len(model.possessions)) * np.sqrt(POSSESSION_VARIANCE / model.possessions)
        model.points_per_100 = 115 + model.design @ player_effects + pair_terms @ planted_effects + noise
        estimates, standard_errors = PairEquations(model, model.factorise(), controls, pair_terms).plain_estimates()
        errors_in_se.append((estimates - planted_effects) / standard_errors)
    errors_in_se = np.array(errors_in_se)
    assert np.abs(errors_in_se.mean(axis=0)).max() < 3 / np.sqrt(4)      # unbiased within noise
    assert .5 < errors_in_se.std() < 1.6                                 # standard errors honest
