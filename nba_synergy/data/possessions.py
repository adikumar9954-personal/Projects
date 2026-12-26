"""
data/possessions.py
===================
Turns play-by-play into one row per possession, with the five offensive and
five defensive players, plus per-player counting stats for the archetypes.

  * Starters are the players whose first substitution is "out" (or who act
    without ever being substituted). The feed logs between-period subs too,
    so lineups can be carried through the whole game.
  * A possession is a run of offensive events by one team within a period.
  * Its lineup is the one on the floor at the last live-ball event, so subs
    made between free throws do not steal credit for the points.
  * Technical free throws are ignored.
  * `margin` is the offense's lead when the possession starts.
"""

import numpy as np
import pandas as pd

from data.ingest import CACHE_DIR, load_pbp

SHOTS = {"2pt", "3pt", "heave"}


def _starters(rows) -> dict:
    """team -> set of starters, from first-sub direction."""
    first, acted = {}, {}
    for r in rows:
        if r.personId <= 0 or r.teamId != r.teamId:
            continue
        key = (r.teamId, r.personId)
        if r.actionType == "substitution":
            first.setdefault(key, r.subType)
        # Bench players can be charged technicals or ejected without playing.
        elif not (r.subType == "technical" or r.actionType == "ejection"):
            acted[key] = True
    out = {}
    for key, sub in first.items():
        if sub == "out":
            out.setdefault(key[0], set()).add(key[1])
    for key in acted:
        if key not in first:
            out.setdefault(key[0], set()).add(key[1])
    return out


def _is_technical(r) -> bool:
    return "technical" in str(r.descriptor) or "technical" in str(r.qualifiers)


def _parse_game(g: pd.DataFrame, season: int):
    rows = list(g.itertuples(index=False))
    floor = _starters(rows)
    if len(floor) != 2 or any(len(s) != 5 for s in floor.values()):
        return None
    teams = list(floor)

    # Home team: whichever team's scoring moves scoreHome.
    home, prev = None, 0
    for r in rows:
        if r.actionType in SHOTS | {"freethrow"} and r.shotResult == "Made":
            home = r.teamId if r.scoreHome > prev else next(t for t in teams if t != r.teamId)
            break

    poss, cur, bad = [], None, 0
    lead = now = 0                       # home margin before / after this event
    for r in rows:
        a = r.actionType
        lead, now = now, r.scoreHome - r.scoreAway
        if a == "substitution":
            s = floor[r.teamId]
            (s.add if r.subType == "in" else s.discard)(r.personId)
            continue
        if a in SHOTS or a == "turnover" or (a == "rebound" and r.subType == "offensive") \
                or (a == "freethrow" and not _is_technical(r)):
            off = r.teamId
            if off not in floor:
                continue
            if cur is None or cur["off"] != off or cur["period"] != r.period:
                if cur is not None:
                    poss.append(cur)
                cur = dict(off=off, period=r.period, pts=0, fga=0, fg3a=0, fg3m=0,
                           rim=0, tov=0, oreb=0, miss=0, fta=0, lineup=None,
                           margin=lead if off == home else -lead)
            if a != "freethrow" or cur["lineup"] is None:
                deff = next(t for t in teams if t != off)
                cur["lineup"] = (tuple(sorted(floor[off])), tuple(sorted(floor[deff])))
            made = r.shotResult == "Made"
            if a in SHOTS:
                three = a != "2pt"
                cur["fga"] += 1
                cur["fg3a"] += three
                cur["fg3m"] += three and made
                cur["rim"] += (not three) and r.shotDistance <= 4
                cur["pts"] += (3 if three else 2) * made
                cur["miss"] += not made
            elif a == "freethrow":
                cur["pts"] += made
                cur["fta"] += 1
            elif a == "turnover":
                cur["tov"] += 1
            else:
                cur["oreb"] += 1
    if cur is not None:
        poss.append(cur)

    out = []
    for p in poss:
        o, d = p.pop("lineup")
        if len(o) != 5 or len(d) != 5:
            bad += 1
            continue
        p.update(home=int(p["off"] == home), **{f"o{i}": x for i, x in enumerate(o)},
                 **{f"d{i}": x for i, x in enumerate(d)})
        out.append(p)
    df = pd.DataFrame(out)
    df.insert(0, "gameId", rows[0].gameId)
    df.insert(0, "season", season)
    df.attrs["bad"] = bad
    return df


def _player_counts(d: pd.DataFrame) -> pd.DataFrame:
    """Counting stats per player from the event rows."""
    shot = d.actionType.isin(SHOTS)
    s = d[shot].copy()
    desc = s.descriptor.fillna("").str.lower()
    sub = s.subType.fillna("").str.lower()
    three = s.actionType != "2pt"
    made = s.shotResult == "Made"
    rim = ~three & (s.shotDistance <= 4)
    pullup = desc.str.contains("pullup|step back")
    lob = desc.str.contains("alley-oop|cutting|putback|tip") | ((sub == "dunk") & ~desc.str.contains("driving|running"))
    feats = {
        "fga": shot[shot].astype(int), "fg3a": three, "fg3m": three & made, "fgm": made,
        "rim": rim, "rimm": rim & made,
        "mid": ~three & (s.shotDistance >= 10),
        "corner3": three & (s.xLegacy.abs() >= 218) & (s.yLegacy <= 92),
        "pull3": three & pullup, "pull2": ~three & pullup,
        "drive": desc.str.contains("driving"),
        "finish": lob,                                     # rolls, cuts, lobs, putbacks
        "post": (sub == "hook") | desc.str.contains("turnaround|fadeaway|hook"),
        "astd": made & s.assistPersonId.notna(),
    }
    c = pd.DataFrame({k: v.astype(int).values for k, v in feats.items()})
    c["personId"] = s.personId.values
    c = c.groupby("personId").sum()

    def count(mask, col="personId"):
        x = d.loc[mask, col].dropna().astype("int64")
        return x[x > 0].value_counts()

    ft = d.actionType == "freethrow"
    c = c.join(pd.DataFrame({
        "fta": count(ft), "ftm": count(ft & (d.shotResult == "Made")),
        "tov": count(d.actionType == "turnover"),
        "oreb": count((d.actionType == "rebound") & (d.subType == "offensive")),
        "dreb": count((d.actionType == "rebound") & (d.subType == "defensive")),
        "stl": count(d.actionType == "steal"), "blk": count(d.actionType == "block"),
        "ast": count(shot & d.assistPersonId.notna(), "assistPersonId"),
        "ast3": count(shot & (d.actionType != "2pt") & d.assistPersonId.notna(), "assistPersonId"),
    }), how="outer").fillna(0)
    named = d[(d.personId > 0) & d.playerNameI.notna()]
    c["name"] = named.groupby("personId").playerNameI.agg(lambda x: x.mode().iloc[0])
    c["team"] = named.groupby("personId").teamTricode.agg(lambda x: x.mode().iloc[0])
    return c.rename_axis("player_id").reset_index()


def build_season(season: int):
    """Returns (possessions, player_counts), cached as parquet."""
    p_path = CACHE_DIR / f"possessions_{season}.parquet"
    c_path = CACHE_DIR / f"players_{season}.parquet"
    if p_path.exists() and c_path.exists():
        return pd.read_parquet(p_path), pd.read_parquet(c_path)
    d = load_pbp(season)
    games, dropped, bad = [], 0, 0
    for _, g in d.groupby("gameId", sort=False):
        out = _parse_game(g, season)
        if out is None:
            dropped += 1
            continue
        bad += out.attrs["bad"]
        out.attrs = {}
        games.append(out)
    poss = pd.concat(games, ignore_index=True)
    counts = _player_counts(d)
    counts.insert(0, "season", season)
    print(f"  [{season}] {len(games)} games ({dropped} dropped), {len(poss):,} possessions "
          f"({bad} without a clean ten), {poss.pts.mean()*100:.1f} pts/100, "
          f"{len(poss)/len(games)/2:.1f} poss/team/game")
    poss.to_parquet(p_path, index=False)
    counts.to_parquet(c_path, index=False)
    return poss, counts


def load_all(seasons):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(build_season, seasons))
    return (pd.concat([r[0] for r in res], ignore_index=True),
            pd.concat([r[1] for r in res], ignore_index=True))
