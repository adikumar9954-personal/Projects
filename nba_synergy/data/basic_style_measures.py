"""
data/basic_style_measures.py
============================
How each player plays, from things every season since 2014-15 records in the same way:
where shots are taken, who assisted them, free throws, turnovers, rebounds, steals,
blocks and fouls.

Labels such as "pull-up" or "driving" are avoided on purpose. Scorers used them for 4%
and 9% of shots in 2014-15 but 13% and 21% in 2023-24, so they mean different things.

There is no record of who guards whom before 2017-18. The opponents a player fouls,
steals from and blocks are used instead: guards mostly foul ball handlers, big men
mostly foul big men.
"""

import numpy as np
import pandas as pd

from data.download_play_by_play import CACHE_DIR

SHOTS = {"2pt", "3pt", "heave"}
MEASURED_POSSESSIONS = 807        # offensive + defensive; same bar as ../nba_player_archetypes
OFFENSIVE_COUNTS = ["shots_at_rim", "short_twos", "midrange_twos", "corner_threes", "nearer_threes", "deeper_threes", "dunks",
                    "hooks", "tips", "free_throws", "turnovers", "offensive_fouls", "fouls_drawn", "offensive_rebounds",
                    "assists_at_rim", "assists_on_other_twos", "assists_on_threes"]
DEFENSIVE_COUNTS = ["defensive_rebounds", "steals", "blocks", "blocks_at_rim", "fouls"]
SHARES = {"assisted_share_at_rim": ("assisted_at_rim", "makes_at_rim"),
          "assisted_share_of_other_twos": ("assisted_other_twos", "makes_other_twos"),
          "assisted_share_of_threes": ("assisted_threes", "makes_threes")}
# What the opponents he fouls, steals from and blocks are like.
OPPONENT_TRAITS = ["shots_at_rim", "midrange_twos", "deeper_threes", "corner_threes", "dunks", "hooks", "turnovers",
                   "offensive_rebounds", "assists_at_rim", "assists_on_threes", "defensive_rebounds", "blocks"]
PRIOR_POSSESSIONS, PRIOR_MAKES, PRIOR_CONTACTS = 100, 8, 15


def _count(player_ids) -> pd.Series:
    players = pd.Series(player_ids).dropna().astype("int64")
    return players[players > 0].value_counts()


def count_basic_measures(events: pd.DataFrame, possessions: pd.DataFrame, season: int):
    """(counts per player, defender-opponent contacts) for one season in the live-data layout."""
    shots = events[events.actionType.isin(SHOTS)]
    kind, label = shots.subType.fillna("").str.lower(), shots.descriptor.fillna("").str.lower()
    three, made = shots.actionType != "2pt", shots.shotResult == "Made"
    distance, assisted = shots.shotDistance.fillna(0), shots.assistPersonId.notna()
    at_rim, other_two = ~three & (distance <= 4), ~three & (distance > 4)
    corner = three & (shots.xLegacy.abs() >= 218) & (shots.yLegacy <= 92)
    fouls = events[(events.actionType == "foul") & (events.subType != "technical")]
    offensive_foul = fouls.subType == "offensive"
    rebounds = events[events.actionType == "rebound"]
    technical = events.descriptor.astype(str).str.contains("technical") | events.qualifiers.astype(str).str.contains("technical")
    blocked = shots.blockPersonId.notna()

    counts = pd.DataFrame({
        "shots_at_rim": _count(shots.personId[at_rim]), "short_twos": _count(shots.personId[other_two & (distance < 10)]),
        "midrange_twos": _count(shots.personId[~three & (distance >= 10)]), "corner_threes": _count(shots.personId[corner]),
        "nearer_threes": _count(shots.personId[three & ~corner & (distance < 26)]),
        "deeper_threes": _count(shots.personId[three & ~corner & (distance >= 26)]),
        "dunks": _count(shots.personId[kind == "dunk"]), "hooks": _count(shots.personId[kind == "hook"]),
        "tips": _count(shots.personId[label.str.contains("tip")]),
        "free_throws": _count(events.personId[(events.actionType == "freethrow") & ~technical]),
        "turnovers": _count(events.personId[events.actionType == "turnover"]),
        "offensive_fouls": _count(fouls.personId[offensive_foul]), "fouls_drawn": _count(fouls.foulDrawnPersonId[~offensive_foul]),
        "offensive_rebounds": _count(rebounds.personId[rebounds.subType == "offensive"]),
        "assists_at_rim": _count(shots.assistPersonId[at_rim & made]),
        "assists_on_other_twos": _count(shots.assistPersonId[other_two & made]),
        "assists_on_threes": _count(shots.assistPersonId[three & made]),
        "defensive_rebounds": _count(rebounds.personId[rebounds.subType == "defensive"]),
        "steals": _count(events.personId[events.actionType == "steal"]), "blocks": _count(shots.blockPersonId),
        "blocks_at_rim": _count(shots.blockPersonId[at_rim]), "fouls": _count(fouls.personId[~offensive_foul]),
        "makes_at_rim": _count(shots.personId[at_rim & made]), "assisted_at_rim": _count(shots.personId[at_rim & made & assisted]),
        "makes_other_twos": _count(shots.personId[other_two & made]),
        "assisted_other_twos": _count(shots.personId[other_two & made & assisted]),
        "makes_threes": _count(shots.personId[three & made]), "assisted_threes": _count(shots.personId[three & made & assisted]),
        "offensive_possessions": _count(possessions[[f"offense_player_{i}" for i in range(5)]].values.ravel()),
        "defensive_possessions": _count(possessions[[f"defense_player_{i}" for i in range(5)]].values.ravel()),
    }).fillna(0.0).rename_axis("player_id").reset_index()
    counts.insert(0, "season", season)

    turnovers = events[(events.actionType == "turnover")]
    contacts = pd.concat([
        pd.DataFrame({"player_id": fouls.personId[~offensive_foul], "opponent_id": fouls.foulDrawnPersonId[~offensive_foul]}),
        pd.DataFrame({"player_id": shots.blockPersonId[blocked], "opponent_id": shots.personId[blocked]}),
        pd.DataFrame({"player_id": turnovers.stealPersonId, "opponent_id": turnovers.personId})]).dropna().astype("int64")
    contacts = contacts[(contacts.player_id > 0) & (contacts.opponent_id > 0)].value_counts().rename("contacts").reset_index()
    contacts.insert(0, "season", season)
    return counts, contacts


def season_basic_measures(season: int):
    """`count_basic_measures` for one season, cached."""
    from data.build_possessions import FIRST_SEASON_OF_NEWER_FEED, build_season_possessions, load_older_play_by_play, load_play_by_play
    counts_path, contacts_path = (CACHE_DIR / f"basic_{name}_{season}.parquet" for name in ("counts", "contacts"))
    if not (counts_path.exists() and contacts_path.exists()):
        events = load_older_play_by_play(season) if season < FIRST_SEASON_OF_NEWER_FEED else load_play_by_play(season)
        counts, contacts = count_basic_measures(events, build_season_possessions(season)[0], season)
        counts.to_parquet(counts_path, index=False)
        contacts.to_parquet(contacts_path, index=False)
    return pd.read_parquet(counts_path), pd.read_parquet(contacts_path)


def basic_style_measures(counts: pd.DataFrame, contacts: pd.DataFrame) -> pd.DataFrame:
    """One season's measures: rates and shares, relative to that season's measured players.

    Small samples are pulled toward the league rate. Indexed by player_id, with the
    column `measured` for players with enough possessions.
    """
    counts = counts.set_index("player_id")
    rates = {}
    for names, possessions in ((OFFENSIVE_COUNTS, counts.offensive_possessions), (DEFENSIVE_COUNTS, counts.defensive_possessions)):
        for name in names:
            league_rate = counts[name].sum() / possessions.sum()
            rates[name] = np.sqrt((counts[name] + PRIOR_POSSESSIONS * league_rate) / (possessions + PRIOR_POSSESSIONS))
    for name, (part, whole) in SHARES.items():
        league_share = counts[part].sum() / counts[whole].sum()
        rates[name] = (counts[part] + PRIOR_MAKES * league_share) / (counts[whole] + PRIOR_MAKES)
    rates = pd.DataFrame(rates)
    measured = (counts.offensive_possessions + counts.defensive_possessions) >= MEASURED_POSSESSIONS
    standardised = (rates - rates[measured].mean()) / rates[measured].std()

    known = contacts[contacts.player_id.isin(counts.index) & contacts.opponent_id.isin(counts.index)]
    traits = standardised[OPPONENT_TRAITS].clip(-3, 3).reindex(known.opponent_id).values * known.contacts.values[:, None]
    totals = pd.DataFrame(traits, columns=OPPONENT_TRAITS).groupby(known.player_id.values).sum().reindex(counts.index).fillna(0.0)
    contact_count = known.groupby("player_id").contacts.sum().reindex(counts.index).fillna(0.0)
    usual = totals.sum() / contact_count.sum()
    opponents = (totals + PRIOR_CONTACTS * usual).div(contact_count + PRIOR_CONTACTS, axis=0).add_prefix("opponents_")
    opponents = (opponents - opponents[measured].mean()) / opponents[measured].std()
    return pd.concat([standardised, opponents], axis=1).assign(measured=measured)
