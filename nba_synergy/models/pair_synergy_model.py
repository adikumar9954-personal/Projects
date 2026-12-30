"""
models/pair_synergy_model.py
============================
Joint model of points per possession:

    points = season x home x score margin
             + sum of 5 offensive player effects + sum of 5 defensive player effects
             + single-player controls (how much of each skill is on the floor)
             + PAIR TERMS (every two teammates)

Player effects have a career part and a season part, both ridge-shrunk (a
mixed model). Because all ten players are controlled for, a pair term only
picks up what the two do *together* beyond their individual impact.

The player effects are factorised once (Cholesky). Pair terms are then
estimated from what the players leave unexplained (the Schur complement),
which makes repeated reshuffle tests cheap.
All effects are in points per 100 possessions.
"""

import copy

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sparse

OFFENSE_COLUMNS = [f"offense_player_{i}" for i in range(5)]
DEFENSE_COLUMNS = [f"defense_player_{i}" for i in range(5)]
FIRST_OF_PAIR, SECOND_OF_PAIR = np.triu_indices(5, 1)      # the 10 pairs in a lineup

SCORE_MARGIN_BINS = [-np.inf, -15.5, -5.5, 5.5, 15.5, np.inf]

# Standard deviations in points per 100, from estimate_effect_sizes():
# player effects (career offense, season offense, career defense, season defense)
PLAYER_EFFECT_SDS = (1.65, 1.05, 1.55, .78)
# The same once every player starts from what their playing time suggests (models/role_overlap.py). Estimated by
# maximum likelihood on 2020-26 and, separately, 2014-20: (1.35, 1.03, 1.56, .79) and (1.33, .87, 1.61, .75).
PLAYER_EFFECT_SDS_BESIDE_PLAYING_TIME = (1.35, 1.0, 1.58, .78)
POSSESSION_VARIANCE = 118.3 ** 2          # randomness of a single possession
CONTROL_PENALTY = 1e-2                    # near zero: controls are left free


def group_possessions(possessions: pd.DataFrame, extra_columns=(), averaged_columns=()) -> pd.DataFrame:
    """Combine possessions with the same season, home side, margin and ten players.
    `averaged_columns` are averaged per group and kept, next to the points.

    Margin is controlled because teams ease off with a lead: without it, good
    duos would look worse than they are simply for being ahead.
    """
    possessions = possessions.assign(margin_bin=np.digitize(possessions.margin, SCORE_MARGIN_BINS))
    keys = ["season", "home", "margin_bin", *extra_columns, *OFFENSE_COLUMNS, *DEFENSE_COLUMNS]
    groups = possessions.groupby(keys, sort=False)
    grouped = groups.pts.agg(["size", "mean"])
    if averaged_columns:
        grouped = grouped.join(groups[list(averaged_columns)].mean())
    return grouped.reset_index().rename(columns={"size": "possessions", "mean": "points_per_possession"})


class PlayerEffectsModel:
    """Season x home x margin averages plus an effect for all ten players."""
    player_effect_sds = PLAYER_EFFECT_SDS     # how much players differ; a model may carry its own

    def __init__(self, lineups: pd.DataFrame, player_seasons: pd.DataFrame):
        self.lineups, self.player_seasons = lineups, player_seasons
        lineup_count = len(lineups)
        player_season_index = pd.MultiIndex.from_frame(player_seasons[["season", "player_id"]])
        repeated_seasons = np.repeat(lineups.season.values, 5)
        # lineup_rows[side][lineup] = the 5 rows of `player_seasons` on the floor (0 offense, 1 defense)
        self.lineup_rows = np.stack([
            player_season_index.get_indexer(pd.MultiIndex.from_arrays(
                [repeated_seasons, lineups[columns].values.ravel()])).reshape(lineup_count, 5)
            for columns in (OFFENSE_COLUMNS, DEFENSE_COLUMNS)])
        assert (self.lineup_rows >= 0).all()

        # Low-minute players share one season effect.
        season_ids = np.where(player_seasons.archetype_id.values >= 0, np.arange(len(player_seasons)),
                              len(player_seasons) + player_seasons.season.values)
        season_ids = np.unique(season_ids, return_inverse=True)[1]
        career_ids = np.unique(player_seasons.player_id.values, return_inverse=True)[1]
        context_ids = np.unique(lineups.season.values * 100 + lineups.home.values * 10
                                + lineups.margin_bin.values, return_inverse=True)[1]
        self.context_count = context_ids.max() + 1
        self.effect_ids = career_ids, season_ids          # each player-season's place within the effect groups

        blocks = [sparse.csr_matrix((np.ones(lineup_count), (np.arange(lineup_count), context_ids)),
                                    (lineup_count, self.context_count))]
        self.effect_groups = []           # column ranges, same order as PLAYER_EFFECT_SDS
        next_column = self.context_count
        repeated_lineups = np.repeat(np.arange(lineup_count), 5)
        for side in (0, 1):
            for effect_ids in (career_ids, season_ids):
                effect_count = effect_ids.max() + 1
                columns = effect_ids[self.lineup_rows[side]].ravel()
                blocks.append(sparse.csr_matrix((np.ones(5 * lineup_count), (repeated_lineups, columns)),
                                                (lineup_count, effect_count)))
                self.effect_groups.append(slice(next_column, next_column + effect_count))
                next_column += effect_count
        self.design = sparse.hstack(blocks).tocsr()
        self.possessions = lineups.possessions.values.astype(float)
        self.points_per_100 = lineups.points_per_possession.values * 100.0

    def penalty(self, player_effect_sds=None, possession_variance=POSSESSION_VARIANCE):
        penalty = np.full(self.design.shape[1], 1e-6)
        for columns, effect_sd in zip(self.effect_groups, player_effect_sds or self.player_effect_sds):
            penalty[columns] = possession_variance / effect_sd ** 2
        return penalty

    def select(self, lineup_mask=None):
        """(design, possessions, points per 100), optionally for some lineups only."""
        if lineup_mask is None:
            return self.design, self.possessions, self.points_per_100
        return self.design[lineup_mask], self.possessions[lineup_mask], self.points_per_100[lineup_mask]

    def factorise(self, lineup_mask=None):
        """Cholesky factor of the penalised player equations, and the solved target."""
        design, possessions, _ = self.select(lineup_mask)
        weighted_design = design.multiply(possessions[:, None]).tocsr()
        equations = (weighted_design.T @ design).toarray()
        equations[np.diag_indices_from(equations)] += self.penalty()
        factor = scipy.linalg.cholesky(equations, lower=True, overwrite_a=True, check_finite=False)
        return factor, self.solved_target(factor, lineup_mask)

    def solved_target(self, factor, lineup_mask=None):
        design, possessions, points = self.select(lineup_mask)
        return scipy.linalg.solve_triangular(factor, design.T @ (possessions * points), lower=True, check_finite=False)

    def with_outcome(self, values_per_100):
        """The same players and lineups with something else in place of points, one value per lineup."""
        other = copy.copy(self)
        other.points_per_100 = np.asarray(values_per_100, dtype=float)
        return other


def archetype_pair_terms(player_model: PlayerEffectsModel, archetype_count: int):
    """One-label comparison: counts of each archetype, then of each archetype pair.
    Offense comes first, then defense. Low-minute players form an extra category."""
    archetype_ids = player_model.player_seasons.archetype_id.values
    archetype_ids = np.where(archetype_ids < 0, archetype_count, archetype_ids)
    category_count = archetype_count + 1
    upper = np.triu_indices(category_count)
    pair_count = len(upper[0])
    pair_column = np.zeros((category_count, category_count), int)
    pair_column[upper] = np.arange(pair_count)
    pair_column = np.maximum(pair_column, pair_column.T)
    lineup_count = len(player_model.possessions)
    controls, pair_terms = [], []
    for side in (0, 1):
        lineup = archetype_ids[player_model.lineup_rows[side]]
        pairs = pair_column[lineup[:, FIRST_OF_PAIR], lineup[:, SECOND_OF_PAIR]]
        controls.append(sparse.csr_matrix(
            (np.ones(5 * lineup_count), (np.repeat(np.arange(lineup_count), 5), lineup.ravel())),
            (lineup_count, category_count)))
        pair_terms.append(sparse.csr_matrix(
            (np.ones(10 * lineup_count), (np.repeat(np.arange(lineup_count), 10), pairs.ravel())),
            (lineup_count, pair_count)))
    return sparse.hstack(controls).toarray(), sparse.hstack(pair_terms).toarray()


class PairEquations:
    """Equations for the pair terms after removing what the players explain."""

    def __init__(self, player_model, factorised_players, controls, pair_terms, lineup_mask=None):
        factor, player_target = factorised_players
        design, possessions, points = player_model.select(lineup_mask)
        terms = np.column_stack([controls, pair_terms])
        if lineup_mask is not None:
            terms = terms[lineup_mask]
        weighted_terms = terms * possessions[:, None]
        overlap = scipy.linalg.solve_triangular(factor, design.T @ weighted_terms, lower=True, check_finite=False)
        self.control_count = controls.shape[1]
        self.matrix = weighted_terms.T @ terms - overlap.T @ overlap
        self.target = weighted_terms.T @ points - overlap.T @ player_target

    def keep_pairs(self, pair_columns):
        """The same equations with only some of the pair terms."""
        columns = np.r_[np.arange(self.control_count), self.control_count + np.asarray(pair_columns)]
        subset = object.__new__(PairEquations)
        subset.control_count = self.control_count
        subset.matrix, subset.target = self.matrix[np.ix_(columns, columns)], self.target[columns]
        return subset

    def _inverse(self, pair_penalty):
        penalty = np.full(len(self.target), float(pair_penalty))
        penalty[:self.control_count] = CONTROL_PENALTY
        return np.linalg.inv(self.matrix + np.diag(penalty))

    def shrunken_estimates(self, pair_effect_sd):
        """(all coefficients, pair-term standard deviations), pulled toward zero."""
        inverse = self._inverse(POSSESSION_VARIANCE / pair_effect_sd ** 2)
        return inverse @ self.target, np.sqrt(POSSESSION_VARIANCE * np.diag(inverse)[self.control_count:])

    def plain_estimates(self):
        """(pair effects, standard errors) without any shrinkage."""
        inverse = self._inverse(1e-9)
        effects = (inverse @ self.target)[self.control_count:]
        return effects, np.sqrt(POSSESSION_VARIANCE * np.diag(inverse)[self.control_count:])

    def fit_improvement(self, pair_effect_sd):
        """How much better the model fits with pair terms than without them."""
        coefficients, _ = self.shrunken_estimates(pair_effect_sd)
        n = self.control_count
        control_matrix = self.matrix[:n, :n] + CONTROL_PENALTY * np.eye(n)
        without_pairs = self.target[:n] @ np.linalg.solve(control_matrix, self.target[:n])
        return (self.target @ coefficients - without_pairs) / POSSESSION_VARIANCE

    def evidence_by_effect_size(self, effect_sizes=np.r_[1e-3, np.arange(.05, 1.55, .05)]) -> pd.DataFrame:
        """Log-likelihood over 'no synergy' if pair effects had each typical size."""
        n = self.control_count
        control_matrix = self.matrix[:n, :n] + CONTROL_PENALTY * np.eye(n)
        projection = self.matrix[n:, :n] @ np.linalg.inv(control_matrix)
        pair_matrix = self.matrix[n:, n:] - projection @ self.matrix[:n, n:]
        pair_target = self.target[n:] - projection @ self.target[:n]
        eigenvalues, eigenvectors = np.linalg.eigh(pair_matrix)
        eigenvalues, squared_target = np.maximum(eigenvalues, 0), (eigenvectors.T @ pair_target) ** 2
        evidence = [.5 * (squared_target / (eigenvalues + POSSESSION_VARIANCE / size ** 2)).sum() / POSSESSION_VARIANCE
                    - .5 * np.log1p(eigenvalues * size ** 2 / POSSESSION_VARIANCE).sum() for size in effect_sizes]
        return pd.DataFrame({"effect_size": effect_sizes, "log_likelihood": evidence})

    def strongest_evidence(self) -> float:
        return self.evidence_by_effect_size().log_likelihood.max()


def estimate_effect_sizes(player_model, controls, pair_terms, iterations=12,
                          player_effect_sds=(1.5, 1, 1.2, .8), pair_effect_sd=.3) -> pd.DataFrame:
    """EM estimates of how much players and pairs differ, and of POSSESSION_VARIANCE (slow; run by hand).
    `pair_terms` without columns leaves pairs out; the controls are not shrunk."""
    design, possessions, points = player_model.select()
    everything = sparse.hstack([design, sparse.csr_matrix(controls), sparse.csr_matrix(pair_terms)]).tocsr()
    weighted = everything.multiply(possessions[:, None]).tocsr()
    equations, target = (weighted.T @ everything).toarray(), weighted.T @ points
    total_squares = (possessions * points ** 2).sum()
    pair_columns = slice(design.shape[1] + controls.shape[1], everything.shape[1])
    effect_columns = [*player_model.effect_groups, pair_columns]
    variance = np.average((points - np.average(points, weights=possessions)) ** 2 * possessions)
    history = []
    for _ in range(iterations):
        penalty = np.r_[player_model.penalty(player_effect_sds, variance),
                        np.full(controls.shape[1], CONTROL_PENALTY),
                        np.full(pair_terms.shape[1], variance / max(pair_effect_sd, 1e-9) ** 2)]
        penalised = equations.copy()
        penalised[np.diag_indices_from(penalised)] += penalty
        factor = scipy.linalg.cho_factor(penalised, lower=True, overwrite_a=True, check_finite=False)
        effects = scipy.linalg.cho_solve(factor, target, check_finite=False)
        inverse, _ = scipy.linalg.lapack.dpotri(factor[0], lower=1, overwrite_c=1)
        uncertainty = np.diag(inverse).copy()
        *player_effect_sds, pair_effect_sd = [
            float(np.sqrt(np.sum(effects[c] ** 2 + variance * uncertainty[c]) / max(len(effects[c]), 1))) for c in effect_columns]
        used_parameters = len(effects) - (penalty * uncertainty).sum()
        residual_squares = total_squares - 2 * effects @ target + effects @ (equations @ effects)
        variance = float(residual_squares / (len(points) - used_parameters))
        history.append([*player_effect_sds, pair_effect_sd, variance ** .5])
    return pd.DataFrame(history, columns=["career_offense", "season_offense", "career_defense",
                                          "season_defense", "pair", "possession"])


def test_on_unseen_seasons(player_model, controls, pair_terms, pair_effect_sd, seasons):
    """Learn pair effects on the other seasons, then regress the unseen season on
    the predicted synergy, with that season's own player effects refitted.
    A real pattern has slope near 1; noise has slope 0."""
    lineup_seasons = player_model.lineups.season.values
    results = []
    for season in seasons:
        unseen = lineup_seasons == season
        training = PairEquations(player_model, player_model.factorise(~unseen), controls, pair_terms, ~unseen)
        learned_effects = training.shrunken_estimates(pair_effect_sd)[0][controls.shape[1]:]
        predicted_synergy = (pair_terms @ learned_effects)[:, None]
        test = PairEquations(player_model, player_model.factorise(unseen), controls, predicted_synergy, unseen)
        slope, standard_error = test.plain_estimates()
        results.append((season, slope[0], standard_error[0]))
    by_season = pd.DataFrame(results, columns=["season", "slope", "standard_error"])
    weights = 1 / by_season.standard_error ** 2
    return by_season, (by_season.slope * weights).sum() / weights.sum(), weights.sum() ** -.5


test_on_unseen_seasons.__test__ = False      # a model check, not a pytest test
