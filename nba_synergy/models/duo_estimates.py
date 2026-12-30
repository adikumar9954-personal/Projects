"""
models/duo_estimates.py
=======================
What a whole duo is worth, not only its synergy, and how sure we can be.

    duo = A's offense + B's offense + role overlap + A's defense + B's defense

in points per 100 possessions against two average players of that season. A player's own
value is what he adds beside typical teammates. Role overlap is what changes because these
two are together:

    points lost when two pure shot creators meet
        x (A's shot-creator share - average share) x (B's shot-creator share - average share)

Only the shot-creator overlap is used: it is the one that passed the clean test. Its size
combines both periods. The range covers doubt about both players' values and the overlap, plus
the part of a duo that no role explains (`UNEXPLAINED_DUO_SD`).
"""

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sparse

from models.pair_synergy_model import (CONTROL_PENALTY, FIRST_OF_PAIR, PLAYER_EFFECT_SDS, POSSESSION_VARIANCE, SECOND_OF_PAIR)
from models.role_overlap import DEFENSE, OFFENSE, RoleOverlap, estimates_with_covariance

CREATOR = 0
MINIMUM_DUO_POSSESSIONS = 500
# Typical size of real differences between duos on offense that neither the players nor their
# roles explain, in points per 100: the best supported size in `evidence_for_unexplained_duo_size`.
# On defense the support for any size is too weak to use.
UNEXPLAINED_DUO_SD = .65
# For the duo list, which needs a number on both sides: the best supported sizes on offense and defense when all
# duos are fitted together. The support on defense is weak.
DUO_SIZES = (UNEXPLAINED_DUO_SD, .3)


def creator_overlap_alone(overlap: RoleOverlap, factor):
    """(points per 100, standard error) with only the shot-creator overlap in the model."""
    effect, covariance = estimates_with_covariance(overlap.equations(factor, terms=overlap.overlap[:, [CREATOR]]))
    return float(effect[0]), float(covariance[0, 0] ** .5)


def _single_player_controls(shares, known, starting_point):
    """The controls of models/role_overlap.py for one player at a time."""
    first, second = np.triu_indices(shares.shape[1])
    return np.column_stack([shares, shares[:, first] * shares[:, second], ~known, starting_point])


class DuoEstimates:
    """Values of players and duos from one joint fit. `earlier` is (overlap, standard error) from other seasons."""

    def __init__(self, overlap: RoleOverlap, shares, known, earlier, lineup_mask=None):
        model = overlap.player_model
        self.model, self.shares, self.known, self.starting_point = model, shares, known, overlap.starting_point
        self.earlier_effect, earlier_error = earlier
        self.design, self.possessions, _ = model.select(lineup_mask)
        terms = np.column_stack([overlap.controls, overlap.overlap[:, CREATOR]])
        self.terms = terms if lineup_mask is None else terms[lineup_mask]
        self.lineup_rows = model.lineup_rows if lineup_mask is None else model.lineup_rows[:, lineup_mask]
        self.lineup_mask = lineup_mask
        self.factor, _ = model.factorise(lineup_mask)
        weighted = self.terms * self.possessions[:, None]
        self.shared = scipy.linalg.solve_triangular(self.factor, self.design.T @ weighted, lower=True, check_finite=False)
        penalty = np.full(self.terms.shape[1], CONTROL_PENALTY)
        penalty[-1] = POSSESSION_VARIANCE / earlier_error ** 2
        self.terms_inverse = np.linalg.inv(weighted.T @ self.terms - self.shared.T @ self.shared + np.diag(penalty))
        self._describe_values()

    def solve(self, points):
        """(player effects, controls and overlap) for one set of points per 100."""
        adjusted = self.possessions * (points - self.terms[:, -1] * self.earlier_effect)
        target = scipy.linalg.solve_triangular(self.factor, self.design.T @ adjusted, lower=True, check_finite=False)
        terms = self.terms_inverse @ (self.terms.T @ adjusted - self.shared.T @ target)
        players = scipy.linalg.solve_triangular(self.factor, target - self.shared @ terms, lower=True, trans="T", check_finite=False)
        terms[-1] += self.earlier_effect
        return players, terms

    def overlap_error(self) -> float:
        return float(np.sqrt(POSSESSION_VARIANCE * self.terms_inverse[-1, -1]))

    def _describe_values(self):
        """Every player-season's offense and defense as weights on the model's numbers."""
        model, count = self.model, len(self.model.player_seasons)
        weights = [np.bincount(rows.ravel(), np.repeat(self.possessions, 5), count) for rows in self.lineup_rows]
        self.average_creation = float(weights[OFFENSE] @ self.shares[:, CREATOR] / weights[OFFENSE][self.known].sum())
        creation = np.where(self.known, self.shares[:, CREATOR] - self.average_creation, 0.0)
        self.creation_above_average = creation
        single = _single_player_controls(self.shares, self.known, self.starting_point)
        seasons = model.player_seasons.season.values
        self.on_players, self.on_terms = [], []
        for side, sign in ((OFFENSE, 1.0), (DEFENSE, -1.0)):
            on_players = np.zeros((model.design.shape[1], count))
            for ids, columns in zip(model.effect_ids, model.effect_groups[2 * side:2 * side + 2]):
                on_players[columns.start + ids, np.arange(count)] += 1
            on_terms = np.zeros((self.terms.shape[1], count))
            on_terms[side * single.shape[1]:(side + 1) * single.shape[1]] = single.T
            for season in np.unique(seasons):                       # against that season's average player
                chosen = seasons == season
                share = np.where(chosen, weights[side], 0) / weights[side][chosen].sum()
                on_players[:, chosen] -= (on_players @ share)[:, None]
                on_terms[:, chosen] -= (on_terms @ share)[:, None]
            if side == OFFENSE:                                     # beside four typical teammates
                on_terms[-1] += 4 * self.average_creation * creation
            self.on_players.append(sign * on_players)
            self.on_terms.append(sign * on_terms)
        # What each value depends on once the doubt about the players has been worked through.
        both_players, both_terms = sum(self.on_players), sum(self.on_terms)
        self.reach = scipy.linalg.solve_triangular(self.factor, both_players, lower=True, check_finite=False)
        self.remaining = both_terms - self.shared.T @ self.reach

    def own_values(self, solution):
        """(offense, defense) of every player-season; positive is good on both."""
        players, terms = solution
        return [on_players.T @ players + on_terms.T @ terms for on_players, on_terms in zip(self.on_players, self.on_terms)]

    def duos(self, first, second, solution) -> pd.DataFrame:
        """One row per duo, given as rows of `player_seasons`."""
        offense, defense = self.own_values(solution)
        together = self.creation_above_average[first] * self.creation_above_average[second]
        table = pd.DataFrame({"offense_a": offense[first], "offense_b": offense[second], "role_overlap": solution[1][-1] * together,
                              "defense_a": defense[first], "defense_b": defense[second]})
        table["whole_duo"] = table.sum(axis=1)
        squares = np.einsum("ij,ij->j", self.reach, self.reach)
        cross = np.array([self.reach[:, a] @ self.reach[:, b] for a, b in zip(first, second)])
        remaining = self.remaining[:, first] + self.remaining[:, second]
        remaining[-1] += together
        variance = POSSESSION_VARIANCE * (squares[first] + squares[second] + 2 * cross
                                          + np.einsum("ij,ij->j", remaining, self.terms_inverse @ remaining))
        table["standard_error"] = np.sqrt(variance + UNEXPLAINED_DUO_SD ** 2)
        table["low"], table["high"] = table.whole_duo - 1.96 * table.standard_error, table.whole_duo + 1.96 * table.standard_error
        return table


class DuosInOneModel:
    """Every duo of one season gets its own number on offense and on defense, in the same fit as the players.

    The players' ratings are pulled toward average, so the duos' numbers must be pulled too: otherwise a cautious
    sum is compared with a raw total, and strong duos look better than their sum for no reason. A duo is pulled
    toward what its shot-creator overlap predicts, by `sizes`: how much duos typically differ beyond that.
        rating_a + rating_b + difference = combined_rating
    """

    def __init__(self, estimates: DuoEstimates, solution, season, minimum=100):
        self.estimates, self.solution = estimates, solution
        model, weight = estimates.model, estimates.possessions
        count = len(model.player_seasons)
        points = model.select(estimates.lineup_mask)[2]
        left_over = weight * (points - estimates.design @ solution[0] - estimates.terms @ solution[1])
        lineups = np.flatnonzero(model.player_seasons.season.values[estimates.lineup_rows[OFFENSE][:, 0]] == season)
        columns, self.codes = [], []
        for rows in estimates.lineup_rows:
            pairs = np.sort(np.stack([rows[lineups][:, FIRST_OF_PAIR], rows[lineups][:, SECOND_OF_PAIR]]), axis=0).astype(np.int64)
            codes, ids = np.unique((pairs[0] * count + pairs[1]).ravel(), return_inverse=True)
            enough = np.bincount(ids, np.repeat(weight[lineups], 10)) >= minimum
            column, used = (np.cumsum(enough) - 1)[ids], enough[ids]
            columns.append(sparse.csr_matrix((np.ones(used.sum()), (np.repeat(lineups, 10)[used], column[used])), (len(weight), enough.sum())))
            self.codes.append(codes[enough])
        duos = sparse.hstack(columns).tocsr()
        weighted = _weighted(duos, weight)
        self.reach = scipy.linalg.solve_triangular(estimates.factor, _dense(estimates.design.T @ weighted), lower=True, check_finite=False)
        terms = (weighted.T @ estimates.terms).T - estimates.shared.T @ self.reach
        self.on_terms = estimates.terms_inverse @ terms
        self.matrix = _dense(duos.T @ weighted) - self.reach.T @ self.reach - terms.T @ self.on_terms
        self.target = duos.T @ left_over

    def solve(self, sizes=DUO_SIZES):
        attacking = len(self.codes[OFFENSE])
        penalty = POSSESSION_VARIANCE / np.repeat(np.square(sizes), [attacking, len(self.target) - attacking])
        self.solved = scipy.linalg.cho_factor(self.matrix + np.diag(penalty), lower=True, check_finite=False)
        self.effects = scipy.linalg.cho_solve(self.solved, self.target)
        estimates = self.estimates
        terms = -self.on_terms @ self.effects
        players = -scipy.linalg.solve_triangular(estimates.factor, self.reach @ self.effects + estimates.shared @ terms,
                                                 lower=True, trans="T", check_finite=False)
        self.creator_effect = self.solution[1][-1] + terms[-1]
        self.values = sum(estimates.own_values((self.solution[0] + players, self.solution[1] + terms)))
        # Log-likelihood over 'duos never differ beyond the overlap'.
        self.evidence = float(.5 * self.target @ self.effects / POSSESSION_VARIANCE
                              - np.log(np.diag(self.solved[0])).sum() + .5 * np.log(penalty).sum())
        return self

    def table(self, first, second, with_error=True) -> pd.DataFrame:
        estimates, count = self.estimates, len(self.values)
        codes = np.minimum(first, second).astype(np.int64) * count + np.maximum(first, second)
        weights = np.zeros((len(self.target), len(codes)))             # what each difference depends on
        for side, sign in ((OFFENSE, 1.0), (DEFENSE, -1.0)):
            place = np.minimum(np.searchsorted(self.codes[side], codes), len(self.codes[side]) - 1)
            found = self.codes[side][place] == codes
            weights[place[found] + side * len(self.codes[OFFENSE]), np.flatnonzero(found)] = sign
        meeting = estimates.creation_above_average[first] * estimates.creation_above_average[second]
        table = pd.DataFrame({"rating_a": self.values[first], "rating_b": self.values[second]})
        table["sum_of_two"] = table.rating_a + table.rating_b
        table["difference"] = weights.T @ self.effects + self.creator_effect * meeting
        table["predicted_difference"] = self.solution[1][-1] * meeting
        table.insert(3, "combined_rating", table.sum_of_two + table.difference)
        if with_error:
            weights -= np.outer(self.on_terms[-1], meeting)
            reach = scipy.linalg.solve_triangular(self.solved[0], weights, lower=True, check_finite=False)
            table["difference_error"] = np.sqrt(POSSESSION_VARIANCE * (np.einsum("ij,ij->j", reach, reach)
                                                                       + meeting ** 2 * estimates.terms_inverse[-1, -1]))
        return table


def evidence_for_unexplained_duo_size(overlap: RoleOverlap, season, creator_effect, side=OFFENSE,
                                      sizes=(1e-3, .2, .35, .5, .65, .8, .95, 1.1), minimum=100) -> np.ndarray:
    """One season's evidence (log-likelihood over 'none') that duos really differ by each typical size,
    after the players, their roles and the shot-creator overlap. Add seasons up."""
    model = overlap.player_model
    chosen = model.lineups.season.values == season
    factor, _ = model.factorise(chosen)
    design, possessions, points = model.select(chosen)
    points = points - creator_effect * overlap.overlap[chosen, CREATOR]
    rows, count = model.lineup_rows[side][chosen], len(model.player_seasons)
    pairs = np.sort(np.stack([rows[:, FIRST_OF_PAIR], rows[:, SECOND_OF_PAIR]]), axis=0).astype(np.int64)
    _, ids = np.unique((pairs[0] * count + pairs[1]).ravel(), return_inverse=True)
    enough = np.bincount(ids, np.repeat(possessions, 10)) >= minimum
    column, used = (np.cumsum(enough) - 1)[ids], enough[ids]
    duos = sparse.csr_matrix((np.ones(used.sum()), (np.repeat(np.arange(len(rows)), 10)[used], column[used])), (len(rows), enough.sum()))
    controls = overlap.controls[chosen]

    def without_players(left, right):
        """left' W right after removing what the players explain."""
        reach = [scipy.linalg.solve_triangular(factor, _dense(design.T @ _weighted(x, possessions)), lower=True, check_finite=False)
                 for x in (left, right)]
        return _dense(left.T @ _weighted(right, possessions)) - reach[0].T @ reach[1]

    both = sparse.hstack([sparse.csr_matrix(controls), duos, sparse.csr_matrix(points[:, None])]).tocsr()
    matrix, first = without_players(both, both), controls.shape[1]
    control_part = np.linalg.solve(matrix[:first, :first] + CONTROL_PENALTY * np.eye(first), matrix[:first, first:])
    rest = matrix[first:, first:] - matrix[first:, :first] @ control_part
    values, vectors = np.linalg.eigh(rest[:-1, :-1])
    values, squares = np.maximum(values, 0), (vectors.T @ rest[:-1, -1]) ** 2
    return np.array([.5 * (squares / (values + POSSESSION_VARIANCE / size ** 2)).sum() / POSSESSION_VARIANCE
                     - .5 * np.log1p(values * size ** 2 / POSSESSION_VARIANCE).sum() for size in sizes])


def _dense(matrix):
    return matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)


def _weighted(matrix, weights):
    return matrix.multiply(weights[:, None]).tocsr()


def shared_possessions(lineup_rows, possessions, values=None) -> pd.DataFrame:
    """Every pair of teammates (rows of `player_seasons`): possessions together, and the average of `values`."""
    pairs = np.sort(np.stack([lineup_rows[:, FIRST_OF_PAIR].ravel(), lineup_rows[:, SECOND_OF_PAIR].ravel()]), axis=0)
    weight = np.repeat(possessions, 10)
    table = pd.DataFrame({"first": pairs[0], "second": pairs[1], "possessions": weight,
                          "average": weight * (0 if values is None else np.repeat(values, 10))}).groupby(["first", "second"]).sum()
    table["average"] /= table.possessions
    return table


def check_on_other_half(overlap: RoleOverlap, shares, known, earlier, half: int, minimum=MINIMUM_DUO_POSSESSIONS) -> pd.DataFrame:
    """Estimate every duo from half of the games and compare with what it did in the other half.

    `seen` is the duo's result after subtracting what the model says about everybody else on the floor.
    """
    model = overlap.player_model
    learned = model.lineups.game_group.values % 2 == half
    estimates = DuoEstimates(overlap, shares, known, earlier, learned)
    solution = estimates.solve(model.points_per_100[learned])
    design, possessions, points = model.select(~learned)
    terms = np.column_stack([overlap.controls, overlap.overlap[:, CREATOR]])[~learned]
    left_over = points - design @ solution[0] - terms @ solution[1]
    attack = shared_possessions(model.lineup_rows[OFFENSE][~learned], possessions, left_over)
    defend = shared_possessions(model.lineup_rows[DEFENSE][~learned], possessions, -left_over)
    both = attack.join(defend, lsuffix="_attacking", rsuffix="_defending", how="inner").reset_index()
    enough = (both.possessions_attacking >= minimum / 2) & known[both["first"]] & known[both["second"]]
    both = both[enough].reset_index(drop=True)
    table = estimates.duos(both["first"].values, both["second"].values, solution)
    table["seen"] = table.whole_duo + both.average_attacking + both.average_defending
    table["chance_error"] = np.sqrt(POSSESSION_VARIANCE * (1 / both.possessions_attacking + 1 / both.possessions_defending))
    season, team = model.player_seasons.season.values[both["first"]], model.player_seasons.team.values[both["first"]]
    return table.assign(first=both["first"], second=both["second"], team_season=[f"{t} {s}" for t, s in zip(team, season)])


def compare_with_seen(table: pd.DataFrame, groups=10) -> dict:
    """Do duos deliver what was estimated? Slope 1 = in full. Margins leave out one team-season at a time."""
    weight = 1 / (table.chance_error ** 2 + table.standard_error ** 2)
    x, y = table.whole_duo, table.seen

    def slope(w):
        mean_x, mean_y = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()
        return (w * (x - mean_x) * (y - mean_y)).sum() / (w * (x - mean_x) ** 2).sum()

    left_out = np.array([slope(weight.where(table.team_season != team, 0.0)) for team in table.team_season.unique()])
    order = pd.qcut(x, groups, labels=False)
    surprise = (y - x) / np.sqrt(table.chance_error ** 2 + table.standard_error ** 2)
    return {"duos": len(table), "slope": float(slope(weight)),
            "slope_error": float(np.sqrt((len(left_out) - 1) / len(left_out) * ((left_out - left_out.mean()) ** 2).sum())),
            "share_inside_95_percent_range": float((surprise.abs() < 1.96).mean()),
            "groups": [{"estimated": float(np.average(x[order == g], weights=weight[order == g])),
                        "seen": float(np.average(y[order == g], weights=weight[order == g])), "duos": int((order == g).sum())}
                       for g in range(groups)]}


def simulated_coverage(estimates: DuoEstimates, first, second, count=40, seed=0) -> dict:
    """In simulated seasons where every true value is known, how often do the ranges contain it?"""
    model, rng = estimates.model, np.random.default_rng(seed)
    rows = estimates.lineup_rows[OFFENSE]
    pairs = np.sort(np.stack([rows[:, FIRST_OF_PAIR], rows[:, SECOND_OF_PAIR]]), axis=0)
    codes, pair_ids = np.unique(pairs[0].astype(np.int64) * len(model.player_seasons) + pairs[1], return_inverse=True)
    pair_ids = pair_ids.reshape(pairs[0].shape)
    lookup = np.searchsorted(codes, np.minimum(first, second).astype(np.int64) * len(model.player_seasons) + np.maximum(first, second))
    base_players, base_terms = estimates.solve(model.select(estimates.lineup_mask)[2])
    inside, errors = [], []
    for _ in range(count):
        players = np.concatenate([base_players[:model.context_count]] + [
            rng.normal(0, sd, group.stop - group.start) for group, sd in zip(model.effect_groups, PLAYER_EFFECT_SDS)])
        terms = base_terms.copy()
        terms[-1] = rng.normal(estimates.earlier_effect, estimates.overlap_error())
        own = rng.normal(0, UNEXPLAINED_DUO_SD, len(codes))
        points = (estimates.design @ players + estimates.terms @ terms + own[pair_ids].sum(axis=1)
                  + rng.normal(size=len(estimates.possessions)) * np.sqrt(POSSESSION_VARIANCE / estimates.possessions))
        truth = estimates.duos(first, second, (players, terms)).whole_duo + own[lookup]
        found = estimates.duos(first, second, estimates.solve(points))
        inside.append(((found.low < truth) & (truth < found.high)).mean())
        errors.append(((found.whole_duo - truth) / found.standard_error).mean())
    return {"simulations": count, "share_inside_95_percent_range": float(np.mean(inside)), "average_error_in_standard_errors": float(np.mean(errors))}
