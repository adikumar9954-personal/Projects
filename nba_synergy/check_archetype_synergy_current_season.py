"""Do the archetype pair effects from 2020-21..2025-26 predict 2026-27?

Usage: python check_archetype_synergy_current_season.py [--offline]
Run run_archetype_synergy.py first. The effects are frozen in
reports/archetype_pair_effects.csv, and every blend comes from earlier seasons,
so nothing about 2026-27 reaches the prediction. As in check_current_season.py,
offense is exact and the defenders faced are approximate.
"""
import json
import sys
from pathlib import Path

PROJECT_FOLDER = Path(__file__).parent
sys.path.insert(0, str(PROJECT_FOLDER))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
from nba_api.stats.static import players as player_directory

from data.build_possessions import load_all_seasons
from data.download_current_season import download_lineup_results, read_lineup_results
from models.archetype_blend_pairs import (BlendSynergy, add_duo_uncertainty, effect_matrix, lineup_terms,
                                          load_blends, predict_duos)
from models.current_season_check import NewSeasonModel, approximate_defender_shares
from models.duo_overlap import MINIMUM_DUO_POSSESSIONS
from models.pair_synergy_model import (FIRST_OF_PAIR, SECOND_OF_PAIR, PairEquations, PlayerEffectsModel,
                                       group_possessions)
from models.player_archetypes import assign_archetypes, build_player_seasons

EARLIER_SEASONS = range(2020, 2026)
CURRENT_SEASON = 2026
REPORTS_FOLDER = PROJECT_FOLDER / "reports"


def average_earlier_blends(player_seasons, blends, measured) -> pd.DataFrame:
    """Each player's average blend over all measured earlier seasons, by player id."""
    return blends[measured].groupby(player_seasons.player_id.values[measured]).mean()


def frozen_effects(names) -> np.ndarray:
    table = pd.read_csv(REPORTS_FOLDER / "archetype_pair_effects.csv")
    index = {name: position for position, name in enumerate(names)}
    return effect_matrix(table.assign(first=table.archetype_a.map(index), second=table.archetype_b.map(index)),
                         "offense", len(names), "best_guess")


def test_frozen_prediction(earlier_model, synergy, earlier_blends, matrix, rows, defender_shares) -> dict:
    """Slope near 1: the pattern holds. Slope near 0: it does not."""
    players = np.array(rows.players.tolist())
    usable = (np.isin(players, earlier_blends.index.values).all(axis=1) & (rows.offensive_possessions > 0).values
              & defender_shares.notna().all(axis=1).values)
    players, used, shares = players[usable], rows[usable], defender_shares[usable]
    model = NewSeasonModel(earlier_model, players, shares.loc[:, shares.sum() > 0], used.home.values,
                           used.offensive_possessions.values.astype(float), used.points_scored.values)
    lineup_rows = earlier_blends.index.get_indexer(players.ravel()).reshape(-1, 5)
    new_controls, amounts, pairs = lineup_terms(lineup_rows, earlier_blends.values, np.ones(len(earlier_blends), bool))
    predicted = amounts @ np.array([matrix[a, b] for a, b in pairs])
    # Earlier seasons keep their own pair effects as controls beside the new season's.
    earlier_terms = np.column_stack([synergy.controls, synergy.terms])
    controls = np.block([[earlier_terms, np.zeros((len(earlier_terms), new_controls.shape[1]))],
                         [np.zeros((len(players), earlier_terms.shape[1])), new_controls]])
    term = np.r_[np.zeros(len(earlier_terms)), predicted][:, None]
    slope, error = PairEquations(model, model.factorise(), controls, term).plain_estimates()
    weights = used.offensive_possessions.values
    return {"games": int(used.game_id.nunique()), "offensive_possessions": int(weights.sum()),
            "share_of_possessions_used": float(weights.sum() / rows.offensive_possessions.sum()),
            "spread_of_lineup_predictions": float(np.sqrt(np.cov(predicted, fweights=weights.astype(int)))),
            "prediction_slope": float(slope[0]), "prediction_slope_error": float(error[0])}


test_frozen_prediction.__test__ = False      # a model check, not a pytest test


def current_duos(rows, earlier_blends, matrix) -> pd.DataFrame:
    """This season's duos, worst predicted overlap first. Rookies cannot be scored."""
    players = np.array(rows.players.tolist())
    duos = pd.DataFrame({"team": np.repeat(rows.team.values, 10),
                         "player_a_id": players[:, FIRST_OF_PAIR].ravel(), "player_b_id": players[:, SECOND_OF_PAIR].ravel(),
                         "shared_offensive_possessions": np.repeat(rows.offensive_possessions.values, 10)})
    duos = duos.groupby(["team", "player_a_id", "player_b_id"], as_index=False).sum()
    known = duos.player_a_id.isin(earlier_blends.index) & duos.player_b_id.isin(earlier_blends.index)
    duos = duos[known & (duos.shared_offensive_possessions >= MINIMUM_DUO_POSSESSIONS)]
    names = {player["id"]: player["full_name"] for player in player_directory.get_players()}
    duos.insert(0, "season", "2026-27")
    duos.insert(2, "player_a", duos.player_a_id.map(names))
    duos.insert(3, "player_b", duos.player_b_id.map(names))
    first, second = earlier_blends.loc[duos.player_a_id].values, earlier_blends.loc[duos.player_b_id].values
    duos["predicted_points_per_100"] = predict_duos(first, second, matrix)
    covariance = pd.read_csv(REPORTS_FOLDER / "archetype_pair_error_covariance.csv").values
    duos = add_duo_uncertainty(duos, first, second, covariance)
    return duos.sort_values("predicted_points_per_100", ignore_index=True)


def main():
    offline = "--offline" in sys.argv          # use only games already downloaded
    rows = (read_lineup_results if offline else download_lineup_results)(CURRENT_SEASON)
    possessions, player_counts = load_all_seasons(EARLIER_SEASONS)
    player_seasons = assign_archetypes(build_player_seasons(possessions, player_counts))
    blends, measured = load_blends(player_seasons)
    earlier_model = PlayerEffectsModel(group_possessions(possessions), player_seasons)
    earlier_blends = average_earlier_blends(player_seasons, blends, measured)
    matrix = frozen_effects(list(blends))
    result = test_frozen_prediction(earlier_model, BlendSynergy(earlier_model, blends, measured), earlier_blends,
                                    matrix, rows, approximate_defender_shares(rows))
    result["games_downloaded"] = int(rows.game_id.nunique())
    (REPORTS_FOLDER / "archetype_synergy_current_season.json").write_text(json.dumps(result, indent=1))
    current_duos(rows, earlier_blends, matrix).round(3).to_csv(
        REPORTS_FOLDER / "archetype_duo_predictions_current_season.csv", index=False)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
