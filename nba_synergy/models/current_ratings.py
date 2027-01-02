"""
models/current_ratings.py
=========================
How good are a player and a duo now? One rating each, from every game since 2020-21, with older games counting less.

A season is only how the calendar is cut. `check_rating_window.py` tried many windows: a game that counts half as much
every 1.5 seasons predicted the next games best, and no fixed window came close.

One weighted fit of points per 100 possessions holds everything at once:

    quarter of the season, home side, score margin
    + every player on offense and on defense      pulled toward what is usual for their playing time
    + every duo on offense and on defense         pulled toward what its roles predict
    + overlap of shot creators                    fixed at the size found in models/role_overlap.py

    combined rating = A's rating + B's rating + predicted difference + what the two did beyond that

Players and duos are pulled by the same rule in the same fit. Ratings are against the average player on the floor in the
latest four quarters, and plus is good on defense too.
"""
import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sparse

from models.pair_synergy_model import (DEFENSE_COLUMNS, FIRST_OF_PAIR, OFFENSE_COLUMNS, POSSESSION_VARIANCE, SECOND_OF_PAIR,
                                       group_possessions)
from models.role_overlap import DEFENSE, OFFENSE, playing_time_scale

QUARTERS = 4                         # each season is cut into four equal parts, about 20 games per team
SEASONS_UNTIL_HALF = 1.5             # check_rating_window.py: 1.25 to 2 do about equally well
PLAYER_SDS = (2.0, 2.2)              # offense, defense: how much players differ beyond playing time (same check)
DUO_SDS = (.65, .3)                  # offense, defense: how much duos differ beyond their roles (`next_quarters`)
# Duos with fewer possessions together on a side, after fading, get no number of their own on it. It would be pulled
# almost all the way back anyway: on offense a duo needs about 33,000 possessions to be half signal.
FEWEST_TOGETHER = 300
SIDES = ((OFFENSE, 1.0), (DEFENSE, -1.0))


def add_quarters(possessions: pd.DataFrame) -> pd.DataFrame:
    """Number the quarters of all seasons 0, 1, 2, ... Game numbers follow the schedule."""
    if "quarter" in possessions:
        return possessions
    games = possessions[["season", "gameId"]].drop_duplicates().sort_values(["season", "gameId"])
    by_season = games.groupby("season").gameId
    quarter = (games.season - games.season.min()) * QUARTERS + by_season.cumcount() * QUARTERS // by_season.transform("size")
    return possessions.assign(quarter=possessions.gameId.map(dict(zip(games.gameId, quarter))))


class QuarterlyResults:
    """Everything the fits need, added up per quarter, so that games of any age can be weighted without rereading them."""

    def __init__(self, possessions: pd.DataFrame, creation: pd.Series = None):
        """`creation`: shot-creator share by (season, player_id); missing players count as average.
        Without it only the players are rated: no duos and no overlap."""
        lineups = group_possessions(add_quarters(possessions), ("quarter",))
        rows = lineups[OFFENSE_COLUMNS + DEFENSE_COLUMNS].values
        self.player_ids, found = np.unique(rows, return_inverse=True)
        self.players, self.quarter = len(self.player_ids), lineups.quarter.values
        self.lineup_rows = found.reshape(-1, 10).reshape(-1, 2, 5).transpose(1, 0, 2)
        self.possessions, self.points = lineups.possessions.values.astype(float), lineups.points_per_possession.values * 100

        self.meeting, self.average_creation = np.zeros(len(lineups)), 0.0
        if creation is not None:
            self._add_meeting(lineups, creation)
        context = np.unique(np.column_stack([lineups.home, lineups.margin_bin]), axis=0, return_inverse=True)[1].ravel()
        columns = [_indicator(self.lineup_rows[side], self.players) for side in (OFFENSE, DEFENSE)]
        self.duo_codes = []
        for side in (OFFENSE, DEFENSE):
            codes, ids = np.unique(self.codes(self.lineup_rows[side][:, FIRST_OF_PAIR], self.lineup_rows[side][:, SECOND_OF_PAIR]), return_inverse=True)
            ids = ids.reshape(-1, 10)
            enough = (np.bincount(ids.ravel(), np.repeat(self.possessions, 10)) >= FEWEST_TOGETHER) & (creation is not None)
            columns.append(_indicator(ids, len(codes))[:, enough])
            self.duo_codes.append(codes[enough])
        columns += [_indicator(self.quarter[:, None], self.quarter.max() + 1), _indicator(context[:, None], context.max() + 1)]
        self.design = sparse.hstack(columns).tocsr()
        # Where each kind of number starts: players on offense and defense, duos on offense and defense, the rest.
        self.starts = np.cumsum([0] + [c.shape[1] for c in columns[:4]])
        self.sums = [self._add_up(self.quarter == q) for q in range(self.quarter.max() + 1)]

    def _add_meeting(self, lineups, creation):
        season = np.repeat(lineups.season.values, 5)
        share = creation.reindex(pd.MultiIndex.from_arrays([season, lineups[OFFENSE_COLUMNS].values.ravel()])).values.reshape(-1, 5)
        self.average_creation = float(np.nansum(share * self.possessions[:, None]) / ((~np.isnan(share)) * self.possessions[:, None]).sum())
        above = np.nan_to_num(share - self.average_creation)
        self.meeting = (above[:, FIRST_OF_PAIR] * above[:, SECOND_OF_PAIR]).sum(axis=1)

    def codes(self, first, second):
        return np.minimum(first, second).astype(np.int64) * self.players + np.maximum(first, second)

    def _add_up(self, chosen):
        design, weight = self.design[chosen], self.possessions[chosen]
        weighted = design.multiply(weight[:, None]).tocsr()
        played = np.stack([np.bincount(rows[chosen].ravel(), np.repeat(weight, 5), self.players) for rows in self.lineup_rows])
        return (weighted.T @ design).tocsr(), weighted.T @ self.points[chosen], weighted.T @ self.meeting[chosen], played


def _indicator(ids, count):
    lineups, each = ids.shape
    return sparse.csr_matrix((np.ones(ids.size), (np.repeat(np.arange(lineups), each), ids.ravel())), (lineups, count))


def fading(latest, seasons_until_half=SEASONS_UNTIL_HALF) -> np.ndarray:
    """How much each quarter up to `latest` counts."""
    return .5 ** ((latest - np.arange(latest + 1)) / QUARTERS / seasons_until_half)


class CurrentRatings:
    """Ratings as of the end of quarter `latest`. `overlap` is (points for two pure shot creators, standard error)."""

    def __init__(self, results: QuarterlyResults, overlap=(0.0, 0.0), latest=None, weights=None, player_sds=PLAYER_SDS, duo_sds=DUO_SDS):
        """`weights`: one per quarter up to `latest`, instead of fading by `SEASONS_UNTIL_HALF`."""
        latest = len(results.sums) - 1 if latest is None else latest
        self.results, self.overlap, self.overlap_error, starts = results, *overlap, results.starts
        weights = fading(latest) if weights is None else weights
        used = results.sums[:latest + 1]
        matrix = sum(w * s[0] for w, s in zip(weights, used))
        points, meeting = (sum(w * s[k] for w, s in zip(weights, used)) for k in (1, 2))
        self.faded_possessions = sum(w * s[3] for w, s in zip(weights, used))
        self.start = playing_time_scale(self.faded_possessions.sum(axis=0))

        # Nobody who has not played yet, and no duo with too little time together.
        kinds = np.searchsorted(starts, np.arange(len(points)), side="right") - 1
        self.columns = np.flatnonzero(matrix.diagonal() > np.where(np.isin(kinds, (2, 3)), FEWEST_TOGETHER, 0))
        place = np.full(len(points), -1)
        place[self.columns] = np.arange(len(self.columns))
        self.place, size = place, len(self.columns) + 2                 # the last two: points per step of playing time
        kind = kinds[self.columns]
        on_start = np.zeros((len(self.columns), 2))
        for side in (OFFENSE, DEFENSE):
            on_start[kind == side, side] = self.start[self.columns[kind == side] - starts[side]]
        information = np.zeros((size, size), order="F")
        information[:-2, :-2] = matrix[self.columns][:, self.columns].toarray()
        information[:-2, -2:] = information[:-2, :-2] @ on_start
        information[-2:, :-2] = information[:-2, -2:].T
        information[-2:, -2:] = on_start.T @ information[:-2, -2:]
        self.information, self.kind = information, kind
        reduce = lambda x: np.r_[x[self.columns], on_start.T @ x[self.columns]]
        self.meeting = reduce(meeting)
        self.target = reduce(points) - self.overlap * self.meeting
        recent = sum(s[3] for s in used[-QUARTERS:])
        self.average = recent / recent.sum(axis=1, keepdims=True)
        self.solve(player_sds, duo_sds)

    def solve(self, player_sds=PLAYER_SDS, duo_sds=DUO_SDS):
        """Fit with these typical sizes of the differences between players and between duos."""
        self.duo_sds = duo_sds
        penalty = np.full(len(self.information), 1e-3)
        for group, sd in enumerate((*player_sds, *duo_sds)):
            penalty[:-2][self.kind == group] = POSSESSION_VARIANCE / sd ** 2
        matrix = self.information.copy(order="F")
        matrix[np.diag_indices(len(matrix))] += penalty
        self.factor = scipy.linalg.cholesky(matrix, lower=True, overwrite_a=True, check_finite=False)
        self.numbers = self._solve(self.target)
        self.per_point_of_overlap = -self._solve(self.meeting)          # how every number moves if the overlap is off by 1
        return self

    def _solve(self, target):
        return scipy.linalg.cho_solve((self.factor, True), target, check_finite=False)

    def _player(self, side, player):
        """What one player's rating on one side depends on, before the sign: a column per player asked for."""
        depends = np.zeros((len(self.numbers), len(player)))
        place = self.place[self.results.starts[side] + player]
        seen = np.flatnonzero(place >= 0)
        depends[place[seen], seen] = 1
        depends[len(self.numbers) - 2 + side] = self.start[player]
        average = np.zeros(len(self.numbers))
        places = self.place[self.results.starts[side]:self.results.starts[side] + self.results.players]
        average[places[places >= 0]] = self.average[side][places >= 0]
        average[len(self.numbers) - 2 + side] = self.average[side] @ self.start
        return depends - average[:, None]

    def _together(self, side, first, second):
        depends, codes = np.zeros((len(self.numbers), len(first))), self.results.duo_codes[side]
        place = np.minimum(np.searchsorted(codes, self.results.codes(first, second)), len(codes) - 1)
        found = np.flatnonzero(codes[place] == self.results.codes(first, second))
        column = self.place[self.results.starts[2 + side] + place[found]]
        depends[column[column >= 0], found[column >= 0]] = 1
        return depends

    def _error(self, depends, meeting=0.0):
        """Standard error of what these numbers add up to, including the doubt about the size of the overlap."""
        reach = scipy.linalg.solve_triangular(self.factor, depends, lower=True, check_finite=False)
        from_overlap = self.overlap_error * (meeting + depends.T @ self.per_point_of_overlap)
        return np.sqrt(POSSESSION_VARIANCE * np.einsum("ij,ij->j", reach, reach) + from_overlap ** 2)

    def players(self, chosen) -> pd.DataFrame:
        """One row per player, given as places in `player_ids`."""
        offense, defense = (sign * self._player(side, chosen) for side, sign in SIDES)
        table = pd.DataFrame({"player_id": self.results.player_ids[chosen], "offense": offense.T @ self.numbers, "defense": defense.T @ self.numbers})
        return table.assign(rating=table.offense + table.defense, rating_error=self._error(offense + defense))

    def duos(self, first, second, creation_a, creation_b, with_error=True) -> pd.DataFrame:
        """One row per duo. `first`, `second`: places in `player_ids`; `creation_*`: their shot-creator shares now."""
        meeting = (creation_a - self.results.average_creation) * (creation_b - self.results.average_creation)
        parts = {}
        for side, sign in SIDES:
            name = "offense" if side == OFFENSE else "defense"
            parts[f"{name}_a"], parts[f"{name}_b"] = sign * self._player(side, first), sign * self._player(side, second)
            parts[f"together_{name}"] = sign * self._together(side, first, second)
        value = {name: depends.T @ self.numbers for name, depends in parts.items()}
        table = pd.DataFrame({**value, "rating_a": value["offense_a"] + value["defense_a"], "rating_b": value["offense_b"] + value["defense_b"]})
        table["sum_of_two"] = table.rating_a + table.rating_b
        table["predicted_difference"] = self.overlap * meeting
        table["beyond_predicted"] = table.together_offense + table.together_defense
        table["difference"] = table.predicted_difference + table.beyond_predicted
        table["combined_rating"] = table.sum_of_two + table.difference
        if with_error:
            # Duos without a number of their own still differ from the prediction by the usual amount.
            unknown = sum(sd ** 2 * ~parts[f"together_{side}"].any(axis=0) for sd, side in zip(self.duo_sds, ("offense", "defense")))
            table["combined_rating_error"] = np.hypot(self._error(sum(parts.values()), meeting), np.sqrt(unknown))
            table["difference_error"] = np.hypot(self._error(parts["together_offense"] + parts["together_defense"], meeting), np.sqrt(unknown))
        return table

    def _by_column(self):
        """The numbers in the order of the results' columns, with the start from playing time inside the players'."""
        full, starts = np.zeros(len(self.place)), self.results.starts
        full[self.columns] = self.numbers[:-2]
        for side in (OFFENSE, DEFENSE):
            full[starts[side]:starts[side + 1]] += self.numbers[len(self.numbers) - 2 + side] * self.start
        return full

    def players_only(self, chosen):
        """What the ten players alone lead us to expect from some lineups, up to a constant."""
        end = self.results.starts[2]
        return self.results.design[chosen][:, :end] @ self._by_column()[:end]

    def left_over(self, chosen):
        """Points per 100 of some lineups, minus everything the model says about them and the average of their quarter."""
        results = self.results
        rest = results.points[chosen] - results.design[chosen] @ self._by_column() - self.overlap * results.meeting[chosen]
        return rest - np.average(rest, weights=results.possessions[chosen])


def shared_possessions(lineup_rows, possessions, values=None) -> pd.DataFrame:
    """Every pair of teammates: possessions together, and the average of `values`."""
    pairs = np.sort(np.stack([lineup_rows[:, FIRST_OF_PAIR].ravel(), lineup_rows[:, SECOND_OF_PAIR].ravel()]), axis=0)
    weight = np.repeat(possessions, 10)
    table = pd.DataFrame({"first": pairs[0], "second": pairs[1], "possessions": weight,
                          "average": weight * (0 if values is None else np.repeat(values, 10))}).groupby(["first", "second"]).sum()
    table["average"] /= table.possessions
    return table


# How much duos may differ beyond their roles, compared on games nobody had seen.
DUO_SIZES_COMPARED = {"as used": DUO_SDS, "duos hardly pulled": (10.0, 10.0), "no numbers for duos": (1e-3, 1e-3)}


def next_quarters(results: QuarterlyResults, creation_by_quarter, overlap, quarter, fewest=250) -> pd.DataFrame:
    """Rate every duo from the games before `quarter`, then see what it did in `quarter`.

    `seen` is the duo's result after subtracting what the model says about everybody else on the floor.
    `creation_by_quarter[quarter]`: shot-creator shares in the order of `player_ids`, missing where unknown.
    """
    model, chosen, tables = CurrentRatings(results, overlap, latest=quarter - 1), results.quarter == quarter, []
    creation, weight = creation_by_quarter[quarter], results.possessions[chosen]
    for name, sizes in DUO_SIZES_COMPARED.items():
        rest = model.solve(duo_sds=sizes).left_over(chosen)
        attack, defend = (shared_possessions(results.lineup_rows[side][chosen], weight, sign * rest) for side, sign in SIDES)
        both = attack.join(defend, lsuffix="_attacking", rsuffix="_defending", how="inner").reset_index()
        first, second = both["first"].values, both["second"].values
        both = both[(both.possessions_attacking >= fewest) & ~np.isnan(creation[first] + creation[second])
                    & (model.faded_possessions.sum(axis=0)[first] > 0) & (model.faded_possessions.sum(axis=0)[second] > 0)]
        first, second = both["first"].values, both["second"].values
        table = model.duos(first, second, creation[first], creation[second], with_error=name == "as used")
        tables.append(table.assign(
            sizes=name, quarter=quarter, first=first, second=second,
            improvement=-float(weight @ rest ** 2) / (2 * POSSESSION_VARIANCE),
            seen=table.combined_rating.values + both.average_attacking.values + both.average_defending.values,
            chance_error=np.sqrt(POSSESSION_VARIANCE * (1 / both.possessions_attacking + 1 / both.possessions_defending)).values))
    return pd.concat(tables, ignore_index=True)


def compare_with_seen(table: pd.DataFrame, teams) -> dict:
    """Do duos deliver what was estimated? Slope 1 = in full. Margins leave out one of `teams` at a time."""
    weight, x, y = 1 / table.chance_error ** 2, table.combined_rating, table.seen

    def slope(w):
        mean_x, mean_y = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()
        return (w * (x - mean_x) * (y - mean_y)).sum() / (w * (x - mean_x) ** 2).sum()

    left_out = np.array([slope(weight.where(teams != team, 0.0)) for team in pd.unique(teams)])
    result = {"duos": len(table), "share_of_a_gap_that_shows_up": float(slope(weight)),
              "standard_error": float(np.sqrt((len(left_out) - 1) / len(left_out) * ((left_out - left_out.mean()) ** 2).sum())),
              "typical_error": float(np.sqrt(np.average((y - x) ** 2, weights=weight)))}
    if table.combined_rating_error.notna().all():
        surprise = (y - x) / np.sqrt(table.chance_error ** 2 + table.combined_rating_error ** 2)
        result["share_inside_95_percent_margin"] = float((surprise.abs() < 1.96).mean())
    return result
