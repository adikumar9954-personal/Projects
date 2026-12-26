"""
models/skills.py
================
Skill archetypes: a player can hold several at once.

Each skill is a composite of style rates (never on/off impact). A score is 0 up
to the 60th percentile of rotation players that season, 1 from the 90th, and
linear in between, so Wembanyama can be a full rim protector, a full post
scorer and a partial pull-up shooter in the same season.
"""

import numpy as np
import pandas as pd

from models.archetypes import MIN_POSS, FRINGE_POSS, RATES, _zscore

OFF_SKILLS = {
    "Pull-Up Shooter":     {"pull3": 1},
    "Spot-Up Shooter":     {"spot3": 1},
    "Midrange/Post Scorer": {"pull2": 1, "post": 1},
    "Driver":              {"drive": 1},
    "Playmaker":           {"ast": 1},
    "Rim Runner":          {"finish": 1},
    "Offensive Rebounder": {"oreb": 1},
}
DEF_SKILLS = {
    "Rim Protector":       {"blk": 1},
    "Ball Hawk":           {"stl": 1},
    "Defensive Rebounder": {"dreb": 1},
}
SKILLS = {**OFF_SKILLS, **DEF_SKILLS}


def score_skills(table: pd.DataFrame, lo=.60, hi=.90) -> pd.DataFrame:
    """Player-season x skill matrix in [0, 1], aligned with `table`."""
    t = table.copy()
    t["spot3"] = t.fg3a_rate - t.pull3
    out = pd.DataFrame(0.0, index=t.index, columns=list(SKILLS))
    for s in t.season.unique():
        m = t.season == s
        core = m & (t.poss >= MIN_POSS)
        for skill, parts in SKILLS.items():
            x = sum(w * (t.loc[m, f] - t.loc[core, f].mean()) / t.loc[core, f].std()
                    for f, w in parts.items())
            a, b = x[core[m]].quantile([lo, hi])
            out.loc[m, skill] = ((x - a) / (b - a)).clip(0, 1)
    out[(t.poss < FRINGE_POSS).values] = 0.0
    return out


def skill_pair_design(m, scores: np.ndarray, skills=(OFF_SKILLS, DEF_SKILLS)):
    """Returns (controls, pair terms, labels) for PlayerModel `m`.

    Pair term (a, b) sums a_i*b_j + b_i*a_j over every two *different*
    teammates. What one player gains from holding both skills himself goes in
    the controls, so versatility is not mistaken for synergy.
    """
    names = list(SKILLS)
    ctrl, pair, labels = [], [], []
    for side, group in enumerate(skills):
        ix = [names.index(g) for g in group]
        V = scores[m.row[side]][:, :, ix]                    # cells x 5 x skills
        tot = V.sum(1)
        ctrl.append(tot)
        for i in range(len(ix)):
            for j in range(i, len(ix)):
                own = (V[:, :, i] * V[:, :, j]).sum(1)
                ctrl.append(own[:, None])
                pair.append((tot[:, i] * tot[:, j] - own) / (2 if i == j else 1))
                labels.append((("off", "def")[side], names[ix[i]], names[ix[j]]))
    return np.column_stack(ctrl), np.column_stack(pair), labels


FAMILIES = {"On-ball": list(OFF_SKILLS)[0:1] + list(OFF_SKILLS)[2:5],
            "Spacing": ["Spot-Up Shooter"],
            "Interior": ["Rim Runner", "Offensive Rebounder"]}


def family_design(m, scores: pd.DataFrame):
    """Offensive skills collapsed to three families (mean of member skills):
    fewer, better-measured pair terms than the full skill grid."""
    F = np.column_stack([scores[v].mean(axis=1) for v in FAMILIES.values()])
    V, names = F[m.row[0]], list(FAMILIES)
    tot, ctrl, pair, labels = V.sum(1), [V.sum(1)], [], []
    for i in range(3):
        for j in range(i, 3):
            own = (V[:, :, i] * V[:, :, j]).sum(1)
            ctrl.append(own[:, None])
            pair.append((tot[:, i] * tot[:, j] - own) / (2 if i == j else 1))
            labels.append(("off", names[i], names[j]))
    return np.column_stack(ctrl), np.column_stack(pair), labels


def other_season_skills(table: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Each player's average skills over all seasons except the current one
    (NaN if there is none): labels that cannot reflect this year's lineups."""
    ok = (table.poss >= FRINGE_POSS).values
    keep = scores.mul(np.where(ok, 1.0, np.nan), axis=0)
    X = keep.assign(player_id=table.player_id.values)
    g = X.groupby("player_id")[list(scores)]
    total, n = g.transform("sum"), g.transform("count")
    rest = n.sub(ok.astype(int), axis=0)
    return (total - keep.fillna(0)) / rest.where(rest > 0)


def permute_skills(table, scores: np.ndarray, rng) -> np.ndarray:
    """Give every player another player's whole skill career."""
    ok = (table.poss >= FRINGE_POSS).values
    rows = np.where(ok)[0]
    pid, sea = table.player_id.values, table.season.values
    at = {(sea[i], pid[i]): i for i in rows}
    any_row = {}
    for i in rows:
        any_row.setdefault(pid[i], []).append(i)
    ids = np.unique(pid[rows])
    swap = dict(zip(ids, rng.permutation(ids)))
    out = np.zeros_like(scores)
    for i in rows:
        q = swap[pid[i]]
        out[i] = scores[at.get((sea[i], q), rng.choice(any_row[q]))]
    return out
