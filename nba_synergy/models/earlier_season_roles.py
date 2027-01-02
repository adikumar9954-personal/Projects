"""
models/earlier_season_roles.py
==============================
The four broad roles for seasons before 2020-21.

The roles come from ../nba_player_archetypes, whose data only starts in 2020-21. A smooth
regression learns, on 2020-21 to 2025-26, which role mix goes with which basic style
measures (data/basic_style_measures.py) and applies that to the earlier seasons.

It was chosen by one thing only: how well it recovers the real roles of players it was not
trained on. No scoring result is involved.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge

from data.basic_style_measures import basic_style_measures, season_basic_measures

ROLE_FILE = Path(__file__).resolve().parents[2] / "nba_player_archetypes" / "reports" / "player_broad_roles.csv"
COLLAPSED_ROLE_FILE = ROLE_FILE.with_name("player_broad_roles_guarding_collapsed.csv")     # see run_role_overlap.py collapsed
ROLES = ["Shot creator", "Spot-up shooter", "Perimeter defender", "Big man"]
SMOOTHNESS = dict(kernel="rbf", alpha=.1, gamma=.005)
PLAYER_GROUPS = 8


def load_roles(file=ROLE_FILE) -> pd.DataFrame:
    """Measured role mixes, indexed by (season, player_id)."""
    table = pd.read_csv(file)
    table = table[table.used_to_find_archetypes]
    return table.assign(season=table.season.str[:4].astype(int)).set_index(["season", "player_id"])[ROLES]


def style_measures(seasons) -> pd.DataFrame:
    return pd.concat({season: basic_style_measures(*season_basic_measures(season)) for season in seasons},
                     names=["season", "player_id"])


def nearest_mix(values: np.ndarray) -> np.ndarray:
    """The closest shares that are not negative and add up to 1."""
    falling = -np.sort(-values, axis=1)
    excess = (np.cumsum(falling, axis=1) - 1) / np.arange(1, values.shape[1] + 1)
    last = (falling > excess).sum(axis=1) - 1
    return np.maximum(values - excess[np.arange(len(values)), last][:, None], 0)


def _inputs(measures: pd.DataFrame) -> np.ndarray:
    return measures.drop(columns="measured").clip(-4, 4).values


def estimate_roles(measures: pd.DataFrame, known_measures: pd.DataFrame, known_roles: pd.DataFrame,
                   leave_player_out: bool) -> pd.DataFrame:
    """Role mix for every row of `measures`.

    With `leave_player_out`, nobody's estimate uses his own known roles. The earlier seasons use
    it too: many players appear in both periods, and his later role would leak into the estimate.
    """
    both = known_measures.join(known_roles, how="inner")
    inputs, targets = _inputs(both[known_measures.columns]), both[ROLES].values
    known_group = both.index.get_level_values("player_id").values % PLAYER_GROUPS
    group = measures.index.get_level_values("player_id").values % PLAYER_GROUPS
    estimates = np.zeros((len(measures), len(ROLES)))
    for held_out in range(PLAYER_GROUPS) if leave_player_out else [None]:
        train = np.ones(len(both), bool) if held_out is None else known_group != held_out
        predict = np.ones(len(measures), bool) if held_out is None else group == held_out
        model = KernelRidge(**SMOOTHNESS).fit(inputs[train], targets[train])
        estimates[predict] = nearest_mix(model.predict(_inputs(measures[predict])))
    return pd.DataFrame(estimates, index=measures.index, columns=ROLES)


def recovery(estimated: pd.DataFrame, real: pd.DataFrame) -> dict:
    """Share of the real differences between players that the estimates recover, per role."""
    both = estimated.join(real, how="inner", rsuffix=" real")
    result = {}
    for role in ROLES:
        error, spread = both[role] - both[role + " real"], both[role + " real"] - both[role + " real"].mean()
        result[role] = float(1 - (error ** 2).sum() / (spread ** 2).sum())
    moved = sum((both[role] - both[role + " real"]).abs() for role in ROLES) / 2
    return {**result, "average_share_of_the_mix_in_common": float(1 - moved.mean())}
