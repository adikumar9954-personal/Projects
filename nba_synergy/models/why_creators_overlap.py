"""
models/why_creators_overlap.py
==============================
Why do two shot creators add up to less than the sum of the two?

Found after the clean test, by looking. It counts as support only where both periods agree.
  * shots_by_kind_and_shooter   which shots go in less often, and who takes them?
  * same_shooter                the same player in the same season, with little or much
                                shot creation among his four teammates
"""

import numpy as np
import pandas as pd

from models.pair_synergy_model import DEFENSE_COLUMNS, OFFENSE_COLUMNS, SCORE_MARGIN_BINS, PairEquations
from models.role_overlap import GAME_GROUPS, RoleOverlap, estimates_with_covariance

CREATOR = 0                               # position of "Shot creator" among the roles
CREATION_BINS = [.5, 1, 1.5]              # shot-creator shares of the four teammates, added up
CREATION_LABELS = ["0 to 0.5", "0.5 to 1", "1 to 1.5", "1.5 or more"]
LINEUP_KEYS = ["season", "home", "margin_bin", "game_group", "offense_team", *OFFENSE_COLUMNS, *DEFENSE_COLUMNS]


def _creator_shares(player_seasons, shares):
    return pd.Series(shares[:, CREATOR], index=pd.MultiIndex.from_frame(player_seasons[["season", "player_id"]]))


def shots_by_kind_and_shooter(overlap: RoleOverlap, factor, possessions, shots, player_seasons, shares) -> pd.DataFrame:
    """Change per 100 possessions when two pure shot creators share the floor, against the sum of the two."""
    creation = _creator_shares(player_seasons, shares).reindex(
        pd.MultiIndex.from_arrays([shots.season, shots.shooter_id])).fillna(0).values
    above_expected = (shots.worth * shots.made - shots.league_value).values
    three, pullup = (shots.worth == 3).values, (shots["style"] == "pull-up or step-back").values
    rim = ~three & (shots.distance.values <= 4)

    def per_possession(values):
        return np.bincount(shots.possession.values, weights=values.astype(float), minlength=len(possessions))

    outcomes = {
        "points above expected, all shots": per_possession(above_expected),
        "points above expected, at the rim": per_possession(above_expected * rim),
        "points above expected, other twos": per_possession(above_expected * (~three & ~rim)),
        "points above expected, pull-up threes": per_possession(above_expected * (three & pullup)),
        "points above expected, other threes": per_possession(above_expected * (three & ~pullup)),
        "points above expected, shots by the creators": per_possession(above_expected * creation),
        "points above expected, shots by their teammates": per_possession(above_expected * (1 - creation)),
        "shots taken by the creators": per_possession(creation),
        "shots taken by their teammates": per_possession(1 - creation)}
    names = [f"outcome_{i}" for i in range(len(outcomes))]
    detailed = possessions.assign(game_group=possessions.gameId % GAME_GROUPS, margin_bin=np.digitize(possessions.margin, SCORE_MARGIN_BINS),
                                  **dict(zip(names, outcomes.values())))
    averages = detailed.groupby(LINEUP_KEYS, sort=False)[names].mean().reset_index()
    model = overlap.player_model
    assert (averages[LINEUP_KEYS].values == model.lineups[LINEUP_KEYS].values).all()
    rows = []
    for name, (label, values) in zip(names, outcomes.items()):
        other = model.with_outcome(averages[name].values * 100)
        equations = PairEquations(other, (factor, other.solved_target(factor)), overlap.controls, overlap.overlap)
        effects, covariance = estimates_with_covariance(equations, (100 * values.std()) ** 2)
        rows.append({"what": label, "usual": 100 * values.mean(), "change": effects[CREATOR],
                     "standard_error": covariance[CREATOR, CREATOR] ** .5})
    return pd.DataFrame(rows)


def _within_player(player, group, amount, exposure, player_count):
    """Change of amount/exposure by group against the first group, comparing each player only with himself.
    Returns (changes, covariance), allowing for a player's possessions being alike."""
    cells = pd.DataFrame({"player": player, "group": group, "amount": amount, "exposure": exposure}).groupby(["player", "group"]).sum()
    cells = cells[cells.exposure > 0].reset_index()
    weight, who = cells.exposure.values, cells.player.values
    total = np.maximum(np.bincount(who, weight, player_count), 1e-9)

    def within(values):
        return values - (np.bincount(who, weight * values, player_count) / total)[who]

    design = np.column_stack([within((cells.group == g).values.astype(float)) for g in range(1, len(CREATION_LABELS))])
    outcome = within(cells.amount.values / weight)
    inverse = np.linalg.inv(design.T @ (weight[:, None] * design))
    changes = inverse @ design.T @ (weight * outcome)
    scores = weight * (outcome - design @ changes)
    by_player = np.column_stack([np.bincount(who, scores * column, player_count) for column in design.T])
    return changes, inverse @ (by_player.T @ by_player) @ inverse


def same_shooter(possessions, shots, player_seasons, shares, known) -> list:
    """How a player's own shots change with the shot creation among his four teammates."""
    index = pd.MultiIndex.from_frame(player_seasons[["season", "player_id"]])
    on_floor = possessions[OFFENSE_COLUMNS].values
    rows = index.get_indexer(pd.MultiIndex.from_arrays([np.repeat(possessions.season.values, 5), on_floor.ravel()])).reshape(-1, 5)
    place = on_floor[shots.possession.values] == shots.shooter_id.values[:, None]
    found = place.any(axis=1)
    where = shots.possession.values[found], place[found].argmax(axis=1)
    taken, above_expected = np.zeros(rows.shape), np.zeros(rows.shape)
    np.add.at(taken, where, 1)
    np.add.at(above_expected, where, (shots.worth * shots.made - shots.league_value).values[found])
    creation = shares[rows, CREATOR]
    beside = np.digitize(creation.sum(axis=1, keepdims=True) - creation, CREATION_BINS)
    usable = np.repeat(known[rows].all(axis=1)[:, None], 5, axis=1)
    result = []
    for who, chosen in (("Shot creators (at least half)", usable & (creation >= .5)), ("Teammates (under a quarter shot creator)", usable & (creation < .25))):
        for what, amount, exposure in (("shots per 100 possessions", taken, np.ones(rows.shape)),
                                       ("points above expected per 100 shots", above_expected, taken)):
            changes, covariance = _within_player(rows[chosen], beside[chosen], amount[chosen], exposure[chosen], len(player_seasons))
            contrast = np.array([-1.0, 0, 1])          # from "0.5 to 1" to "1.5 or more"
            result.append({"who": who, "what": what, "usual": float(100 * amount[chosen].sum() / exposure[chosen].sum()),
                           "groups": CREATION_LABELS, "change": [0.0, *(100 * changes).tolist()],
                           "standard_error": [0.0, *(100 * np.sqrt(np.diag(covariance))).tolist()],
                           "one_to_two_creators": float(100 * contrast @ changes),
                           "one_to_two_creators_error": float(100 * np.sqrt(contrast @ covariance @ contrast))})
    return result
