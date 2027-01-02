"""Minutes every two teammates shared the floor, from the game clock at each substitution. 2020-21 onwards.

Cached per season as data/cache/minutes_together_<season>.parquet (about 20 seconds per season the first time).
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import pandas as pd

from data.build_possessions import CACHE_DIR, _find_starters, load_play_by_play


def period_minutes(period) -> int:
    return 12 if period <= 4 else 5


def stints(game_events: pd.DataFrame):
    """(minutes, five players) for each stretch in which a team made no change. Nothing if a lineup cannot be rebuilt."""
    events = list(game_events.itertuples(index=False))
    on_floor = _find_starters(events)
    if len(on_floor) != 2 or any(len(players) != 5 for players in on_floor.values()):
        return
    periods, since = max(event.period for event in events), dict.fromkeys(on_floor, 0.0)
    before = lambda period: sum(period_minutes(p) for p in range(1, period))
    for event in events:
        if event.actionType != "substitution":
            continue
        minutes, seconds = event.clock[2:-1].split("M")
        now = before(event.period) + period_minutes(event.period) - int(minutes) - float(seconds) / 60
        players = on_floor[event.teamId]
        if now > since[event.teamId]:
            yield now - since[event.teamId], tuple(players)
            since[event.teamId] = now
        (players.add if event.subType == "in" else players.discard)(event.personId)
    for team, players in on_floor.items():
        yield before(periods + 1) - since[team], tuple(players)


def season_minutes(season: int) -> pd.DataFrame:
    """One row per two teammates: `first` < `second` (player ids) and `minutes`. A player with themself is their own time."""
    path = CACHE_DIR / f"minutes_together_{season}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    total = {}
    for _, game in load_play_by_play(season).groupby("gameId", sort=False):
        for minutes, players in stints(game):
            for pair in [*combinations(sorted(players), 2), *((player, player) for player in players)]:
                total[pair] = total.get(pair, 0.0) + minutes
    table = pd.DataFrame([(season, *pair, minutes) for pair, minutes in total.items()], columns=["season", "first", "second", "minutes"])
    table.to_parquet(path, index=False)
    return table


def minutes_together(seasons) -> pd.DataFrame:
    with ProcessPoolExecutor(max_workers=3) as pool:
        return pd.concat(pool.map(season_minutes, seasons), ignore_index=True)
