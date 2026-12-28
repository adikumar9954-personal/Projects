"""Tests the frozen rating patterns on the 2026-27 games played so far.

Usage: python check_rating_synergy_current_season.py [--offline]    (about a minute, plus any new games)
Run run_rating_synergy.py first. Players are rated from earlier seasons only.
Offense only: the 2026-27 data does not say which defenders a lineup faced.
"""
import json
import sys
from pathlib import Path

PROJECT_FOLDER = Path(__file__).parent
sys.path.insert(0, str(PROJECT_FOLDER))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

from check_archetype_synergy_current_season import CURRENT_SEASON, EARLIER_SEASONS, average_earlier_blends, frozen_effects
from data.build_possessions import load_all_seasons
from data.download_current_season import download_lineup_results, read_lineup_results
from models.archetype_blend_pairs import BlendSynergy, lineup_terms, load_blends
from models.current_season_check import NewSeasonModel, approximate_defender_shares
from models.pair_synergy_model import PairEquations, PlayerEffectsModel, group_possessions
from models.player_archetypes import assign_archetypes, build_player_seasons
from models.rating_pairs import (RATINGS, RATINGS_BY_SIDE, WITH_ARCHETYPE, WITH_RATING, load_results, rating_terms,
                                 ratings_from_other_seasons, typical_step)

REPORTS_FOLDER = PROJECT_FOLDER / "reports"


def frozen_rating_effects(archetypes, names):
    """Published best guesses on offense: (archetypes x ratings, {(rating, rating): effect})."""
    table = pd.read_csv(REPORTS_FOLDER / "rating_pair_effects.csv").query("side == 'offense'")
    with_archetype = table[table.kind == WITH_ARCHETYPE].pivot(index="player", columns="teammate_rating", values="best_guess")
    with_rating = table[table.kind == WITH_RATING].set_index(["player", "teammate_rating"]).best_guess
    return with_archetype.loc[archetypes, names].values, with_rating.to_dict()


def main():
    rows = (read_lineup_results if "--offline" in sys.argv else download_lineup_results)(CURRENT_SEASON)
    possessions, player_counts = load_all_seasons(EARLIER_SEASONS)
    player_seasons = assign_archetypes(build_player_seasons(possessions, player_counts))
    blends, measured = load_blends(player_seasons)
    results, half_believed_at = load_results()
    ratings, known = ratings_from_other_seasons(player_seasons, results, half_believed_at)
    step = typical_step(ratings, known, player_seasons.possessions.values)
    earlier_model = PlayerEffectsModel(group_possessions(possessions), player_seasons)
    archetypes = BlendSynergy(earlier_model, blends, measured)
    earlier_blends = average_earlier_blends(player_seasons, blends, measured)
    new_players = pd.DataFrame({"season": CURRENT_SEASON, "player_id": earlier_blends.index})
    earlier_ratings = ratings_from_other_seasons(new_players, results, half_believed_at)[0] / step

    shares, players = approximate_defender_shares(rows), np.array(rows.players.tolist())
    usable = (np.isin(players, earlier_blends.index.values).all(axis=1) & (rows.offensive_possessions > 0).values
              & shares.notna().all(axis=1).values)
    players, used, shares = players[usable], rows[usable], shares[usable]
    model = NewSeasonModel(earlier_model, players, shares.loc[:, shares.sum() > 0], used.home.values,
                           used.offensive_possessions.values.astype(float), used.points_scored.values)
    lineup_rows = earlier_blends.index.get_indexer(players.ravel()).reshape(-1, 5)
    names = RATINGS_BY_SIDE["offense"]
    archetype_controls, archetype_amounts, pairs = lineup_terms(lineup_rows, earlier_blends.values, np.ones(len(earlier_blends), bool))
    rating_controls, amounts, rating_amounts, rating_pairs = rating_terms(
        earlier_blends.values[lineup_rows], earlier_ratings[lineup_rows][:, :, [RATINGS.index(name) for name in names]],
        np.ones(lineup_rows.shape, bool))
    matrix = frozen_effects(list(blends))
    with_archetype, with_rating = frozen_rating_effects(list(blends), names)
    predicted = {WITH_ARCHETYPE: np.einsum("lar,ar->l", amounts, with_archetype),
                 WITH_RATING: rating_amounts @ [with_rating[names[a], names[b]] for a, b in rating_pairs]}
    # The archetype prediction is a control; earlier seasons keep their own archetype effects.
    new_controls = np.column_stack([archetype_controls, archetype_amounts @ [matrix[a, b] for a, b in pairs], rating_controls])
    earlier_terms = np.column_stack([archetypes.controls, archetypes.terms])
    controls = np.block([[earlier_terms, np.zeros((len(earlier_terms), new_controls.shape[1]))],
                         [np.zeros((len(players), earlier_terms.shape[1])), new_controls]])
    factorised, weights = model.factorise(), used.offensive_possessions.values
    summary = {"games": int(used.game_id.nunique()), "games_downloaded": int(rows.game_id.nunique()),
               "offensive_possessions": int(weights.sum()),
               "share_of_possessions_used": float(weights.sum() / rows.offensive_possessions.sum()), "patterns": {}}
    for kind, prediction in predicted.items():
        slope, error = PairEquations(model, factorised, controls, np.r_[np.zeros(len(earlier_terms)), prediction][:, None]).plain_estimates()
        summary["patterns"][kind] = {"prediction_slope": float(slope[0]), "prediction_slope_error": float(error[0]),
                                     "spread_of_lineup_predictions": float(np.sqrt(np.cov(prediction, fweights=weights.astype(int))))}
    (REPORTS_FOLDER / "rating_synergy_current_season.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
