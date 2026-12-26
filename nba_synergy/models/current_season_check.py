"""
models/current_season_check.py
==============================
Does the skill-overlap pattern hold in a season the model has never seen, using
only lineup results by game?

  * Offense is exact: we know which five players scored each lineup's points.
  * Defense is approximate: each lineup is assumed to have faced the opposing
    team's lineups in proportion to how much they played that game.
  * Skills come only from earlier seasons, so nothing about the new season
    leaks into them. Lineups with a player who has no earlier season (rookies,
    very low minutes) are left out.
  * Career player effects are shared with the earlier seasons; each player also
    gets a new-season effect.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sparse

from models.pair_synergy_model import (DEFENSE_COLUMNS, OFFENSE_COLUMNS, PLAYER_EFFECT_SDS, POSSESSION_VARIANCE,
                                       PairEquations, PlayerEffectsModel)
from models.player_archetypes import MINIMUM_POSSESSIONS
from models.player_skills import skill_group_pair_terms, skill_pair_terms


class NewSeasonModel(PlayerEffectsModel):
    """Earlier seasons plus new-season rows that share the career player effects."""

    def __init__(self, earlier_model, offense_players, defender_shares, home, possessions, points):
        """offense_players: rows x 5 player ids.
        defender_shares: DataFrame, rows x player ids, each row summing to 5."""
        career_ids = np.unique(earlier_model.player_seasons.player_id.values)
        new_ids = np.unique(np.r_[offense_players.ravel(), defender_shares.columns.values])
        row_count = len(offense_players)
        offense = sparse.csr_matrix((np.ones(5 * row_count), (
            np.repeat(np.arange(row_count), 5), np.searchsorted(new_ids, offense_players.ravel()))),
            (row_count, len(new_ids)))
        defense = sparse.csr_matrix(defender_shares.reindex(columns=new_ids, fill_value=0.0).values)
        has_career = np.isin(new_ids, career_ids)
        to_career = sparse.csr_matrix((np.ones(has_career.sum()), (
            np.where(has_career)[0], np.searchsorted(career_ids, new_ids[has_career]))),
            (len(new_ids), len(career_ids)))

        career_offense, season_offense, career_defense, season_defense = [
            group.stop - group.start for group in earlier_model.effect_groups]
        new_rows = sparse.hstack([
            sparse.csr_matrix((row_count, earlier_model.context_count)),
            offense @ to_career, sparse.csr_matrix((row_count, season_offense)),
            defense @ to_career, sparse.csr_matrix((row_count, season_defense)),
            offense, defense, sparse.csr_matrix(np.eye(2)[home])])
        added_columns = 2 * len(new_ids) + 2
        earlier_rows = sparse.hstack([earlier_model.design,
                                      sparse.csr_matrix((len(earlier_model.possessions), added_columns))])
        self.design = sparse.vstack([earlier_rows, new_rows]).tocsr()
        self.possessions = np.r_[earlier_model.possessions, possessions]
        self.points_per_100 = np.r_[earlier_model.points_per_100, 100 * points / possessions]

        # Players without a career effect carry its uncertainty in their season effect.
        variances = [season ** 2 + np.where(has_career, 0, career ** 2) for career, season in
                     (PLAYER_EFFECT_SDS[:2], PLAYER_EFFECT_SDS[2:])]
        self._penalty = np.r_[earlier_model.penalty(), POSSESSION_VARIANCE / np.r_[variances[0], variances[1]],
                              1e-6, 1e-6]

    def penalty(self):
        return self._penalty


class _Lineups:
    """Just enough of PlayerEffectsModel for the skill-pair functions."""

    def __init__(self, offense_rows):
        self.lineup_rows = np.stack([offense_rows, offense_rows])


def skills_before(player_seasons: pd.DataFrame, skill_scores: pd.DataFrame) -> pd.DataFrame:
    """Average skill scores over all the given seasons, by player id."""
    has_minutes = (player_seasons.possessions >= MINIMUM_POSSESSIONS).values
    return skill_scores[has_minutes].groupby(player_seasons.player_id.values[has_minutes]).mean()


def approximate_defender_shares(rows: pd.DataFrame) -> pd.DataFrame:
    """Average defenders faced, from the opposing team's playing time that game."""
    long = rows.explode("players")
    long["weight"] = long.defensive_possessions.astype(float)
    totals = rows.groupby(["game_id", "home"]).defensive_possessions.sum()
    shares = long.pivot_table(index=["game_id", "home"], columns="players", values="weight",
                              aggfunc="sum", fill_value=0.0)
    shares = shares.div(totals.reindex(shares.index), axis=0)
    opponent = pd.MultiIndex.from_arrays([rows.game_id, 1 - rows.home])
    result = shares.reindex(opponent).reset_index(drop=True)
    result.columns = result.columns.astype("int64")
    return result


def check_new_season(earlier_model, player_seasons, skill_scores, rows, defender_shares, pair_effect_sd=.4) -> dict:
    """Overlap effect and prediction slope in the new season.

    rows: game_id, home, players, offensive_possessions, points_scored.
    """
    earlier_skills = skills_before(player_seasons, skill_scores)
    players = np.array(rows.players.tolist())
    usable = (np.isin(players, earlier_skills.index.values).all(axis=1)
              & (rows.offensive_possessions > 0).values & defender_shares.notna().all(axis=1).values)
    players, used = players[usable], rows[usable]
    shares = defender_shares[usable]
    model = NewSeasonModel(earlier_model, players, shares.loc[:, shares.sum() > 0], used.home.values,
                           used.offensive_possessions.values.astype(float), used.points_scored.values)
    lineups = _Lineups(earlier_skills.index.get_indexer(players.ravel()).reshape(-1, 5))
    earlier_count, row_count = len(earlier_model.possessions), len(players)

    def stack(earlier, new):
        """Earlier-season terms stay as controls beside the new season's own terms."""
        return np.block([[earlier, np.zeros((earlier_count, new.shape[1]))],
                         [np.zeros((row_count, earlier.shape[1])), new]])

    # Predicted synergy from the earlier seasons' full skill grid.
    controls, pair_terms, labels = skill_pair_terms(earlier_model, skill_scores.values)
    offense = np.array([label[0] == "offense" for label in labels])
    learned, _ = PairEquations(earlier_model, earlier_model.factorise(), controls, pair_terms
                               ).shrunken_estimates(pair_effect_sd)
    learned = learned[controls.shape[1]:][offense]
    _, new_grid, _ = skill_pair_terms(lineups, earlier_skills.values)
    predicted = (new_grid[:, offense] @ learned)[:, None]
    new_controls, new_terms, group_labels = skill_group_pair_terms(lineups, earlier_skills)
    earlier_controls, earlier_terms, _ = skill_group_pair_terms(earlier_model, skill_scores)
    earlier_block = np.column_stack([earlier_controls, earlier_terms])

    factorised = model.factorise()
    controls = stack(earlier_block, new_controls)
    padded = lambda terms: np.vstack([np.zeros((earlier_count, terms.shape[1])), terms])
    effects, errors = PairEquations(model, factorised, controls, padded(new_terms)).plain_estimates()
    slope, slope_error = PairEquations(model, factorised, controls, padded(predicted)).plain_estimates()
    return {"games": int(used.game_id.nunique()),
            "offensive_possessions": int(used.offensive_possessions.sum()),
            "share_of_possessions_used": float(used.offensive_possessions.sum() / rows.offensive_possessions.sum()),
            "on_ball_overlap": float(effects[0]), "on_ball_overlap_error": float(errors[0]),
            "prediction_slope": float(slope[0]), "prediction_slope_error": float(slope_error[0])}


def lineup_results_from_possessions(possessions: pd.DataFrame):
    """The same lineup-by-game table built from full play-by-play, plus the
    true defenders each lineup faced. Used to test the approximation."""
    frame = possessions[["gameId", "home", "pts"]].copy()
    frame["players"] = list(map(tuple, possessions[OFFENSE_COLUMNS].values))
    frame["defenders"] = list(map(tuple, possessions[DEFENSE_COLUMNS].values))
    offense = frame.groupby(["gameId", "home", "players"]).pts.agg(["size", "sum"])
    offense.columns = ["offensive_possessions", "points_scored"]
    defense = frame.assign(home=1 - frame.home).groupby(["gameId", "home", "defenders"]).size()
    defense.index.names = offense.index.names
    rows = offense.join(defense.rename("defensive_possessions"), how="outer").fillna(0).reset_index()
    rows = rows.rename(columns={"gameId": "game_id"})
    faced = frame.explode("defenders").groupby(["gameId", "home", "players", "defenders"]).size()
    faced = faced.unstack(fill_value=0)
    faced = faced.div(faced.sum(axis=1) / 5, axis=0)
    keys = pd.MultiIndex.from_frame(rows[["game_id", "home", "players"]])
    true_shares = faced.reindex(keys).reset_index(drop=True)
    true_shares.columns = true_shares.columns.astype("int64")
    return rows, true_shares


def predict_duo_fit(earlier_skills, rows, skill_pairs, minimum_possessions=300) -> pd.DataFrame:
    """This season's duos, scored only from skills shown in earlier seasons.

    skill_pairs: the offensive skill-pair effects from the main model. Fit is
    relative to the average duo this season. Duos with a player who has no
    earlier season cannot be scored and are left out.
    """
    first, second = np.triu_indices(5, 1)
    players = np.array(rows.players.tolist())
    duos = pd.DataFrame({
        "player_a_id": players[:, first].ravel(), "player_b_id": players[:, second].ravel(),
        "team": np.repeat(rows.team.values, 10),
        "shared_offensive_possessions": np.repeat(rows.offensive_possessions.values, 10)})
    duos = duos.groupby(["team", "player_a_id", "player_b_id"], as_index=False).sum()
    known = duos.player_a_id.isin(earlier_skills.index) & duos.player_b_id.isin(earlier_skills.index)
    duos = duos[known].reset_index(drop=True)
    skills_a = earlier_skills.loc[duos.player_a_id].reset_index(drop=True)
    skills_b = earlier_skills.loc[duos.player_b_id].reset_index(drop=True)
    fit = np.zeros(len(duos))
    for pair in skill_pairs[skill_pairs.side == "offense"].itertuples():
        product = skills_a[pair.skill_a] * skills_b[pair.skill_b]
        if pair.skill_a != pair.skill_b:
            product = product + skills_a[pair.skill_b] * skills_b[pair.skill_a]
        fit += pair.effect * product.values
    duos["fit_from_skills"] = fit - np.average(fit, weights=duos.shared_offensive_possessions)
    duos = duos[duos.shared_offensive_possessions >= minimum_possessions]
    return duos.sort_values("fit_from_skills", ascending=False)
