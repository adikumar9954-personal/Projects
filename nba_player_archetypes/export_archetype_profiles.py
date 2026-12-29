"""What each of the nine archetypes is, and what separates it from the others.

    python export_archetype_profiles.py       about 90 seconds, 5 when repeated; needs a finished run.py

Changes nothing about the archetypes. Writes reports/archetype_profiles.json, which
output/archetype_profiles_report.py turns into a page. Five things are measured:
  - how far apart the archetypes are, in the same distance that found them;
  - which kinds of behaviour that distance is made of (the parts add up to it exactly);
  - the order in which archetypes split apart when the method is asked for 2, 3, ... 9 of them;
  - whether each comes back when 30% of the players are left out and the distance is relearned, 24 times;
  - plain rates per 100 possessions for the 40 clearest player-seasons of each. These include nothing about
    how good anybody is, and are only for reading: the archetypes come from the distance.
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from joblib import Parallel, delayed

from config import REPORTS_DIRECTORY, Settings
from models.archetypal_analysis import DistanceSpace, fit_archetypes, match_archetypes, solve_blends
from models.archetype_count import FittedPlayers, blends_from_distances
from models.learned_distance import candidate_projections, squared_distances
from models.player_profiles import feature_names
from output.write_reports import season_label
from run import PROJECT_DIRECTORY, SavedStages

CLEAREST = 40                      # player-seasons with the largest share of an archetype
REGULAR_POSSESSIONS = 2500         # offensive plus defensive; for named examples only
BEHAVIOURS = {"rebounds": "Rebounding", "steals": "Steals and blocks", "blocks": "Steals and blocks", "turns_over": "Turnovers",
              "draws_foul": "Fouls", "commits_foul": "Fouls", "violates": "Fouls"}


def behaviour(feature):
    """The plain group a measure belongs to."""
    if feature.startswith("guard"):
        return "Whom they guard"
    if feature.startswith("share of own"):
        return "Assisted or self-made"
    if feature.startswith("share of teammates'"):
        return "Passing"
    role = feature.split(": ")[1].split(" | ")[0]
    if role != "shoots":
        return BEHAVIOURS[role]
    if "3pt" in feature:
        return "Threes"
    return "Rim and paint shots" if "Layup" in feature or "DUNK" in feature else "Mid-range and hook shots"


def distance_by_behaviour(difference, projection, groups):
    """Share of the squared distance that each group of measures accounts for. Adds up to 1."""
    parts = difference * (projection @ (projection.T @ difference))
    return (pd.Series(parts).groupby(groups).sum() / parts.sum()).sort_values(ascending=False)


def splitting_order(corners, fits):
    """For each number of archetypes: which of the nine fall together. `fits`: {number: fit}."""
    return {count: solve_blends(corners, fit.archetype_coordinates).argmax(1) for count, fit in fits.items()}


def splits(memberships):
    """[(number of groups, whole, part, other part)]; fails unless every step cuts one group in two."""
    steps, before = [], {frozenset(range(len(next(iter(memberships.values())))))}
    for count in sorted(memberships):
        now = {frozenset(np.flatnonzero(memberships[count] == group).tolist()) for group in np.unique(memberships[count])}
        (whole,), parts = before - now, sorted(now - before, key=min)
        if len(parts) != 2 or parts[0] | parts[1] != whole:
            raise ValueError(f"asking for {count} archetypes does not simply split one of the previous ones")
        steps.append((count, whole, *parts))
        before = now
    return steps


def plain_counts(sources, players):
    """Countable things per player-season; divided by possessions later."""
    unit = pd.Series(np.arange(len(players)), index=pd.MultiIndex.from_frame(players[["season", "player_id"]]))
    events = sources.events
    shots = events[events.actionType.isin(["2pt", "3pt"])]
    label, three, rim = shots.descriptor.fillna("").astype(str), shots.actionType == "3pt", shots.shotDistance <= 4
    made = shots.shotResult == "Made"

    def count(table, column):
        keys = pd.MultiIndex.from_arrays([table.season, table[column]])
        rows = unit.reindex(keys).dropna().astype(int).values
        return np.bincount(rows, minlength=len(players)).astype(float)

    rebounds = events[events.actionType == "rebound"]
    return pd.DataFrame({
        "shots": count(shots, "personId"), "rim": count(shots[~three & rim], "personId"), "other_twos": count(shots[~three & ~rim], "personId"),
        "threes": count(shots[three], "personId"), "moving_threes": count(shots[three & label.str.contains("pullup|step back")], "personId"),
        "made": count(shots[made], "personId"), "assisted": count(shots[made & (shots.assistPersonId > 0)], "personId"),
        "assists": count(shots[made], "assistPersonId"), "turnovers": count(events[events.actionType == "turnover"], "personId"),
        "fouls_drawn": count(events[(events.actionType == "foul") & events.descriptor.astype(str).str.contains("shooting")], "foulDrawnPersonId"),
        "offensive_rebounds": count(rebounds[rebounds.subType == "offensive"], "personId"),
        "defensive_rebounds": count(rebounds[rebounds.subType == "defensive"], "personId"),
        "steals": count(events, "stealPersonId"), "blocks": count(events, "blockPersonId")})


def plain_rates(counts, offense, defense):
    """Rates of a group of player-seasons taken together."""
    total, per_100, on_defense = counts.sum(), 100 / offense.sum(), 100 / defense.sum()
    return {"Shots": total.shots * per_100, "Shots at the rim": total.rim * per_100, "Other two-point shots": total.other_twos * per_100,
            "Threes": total.threes * per_100, "Threes off the dribble": total.moving_threes / total.threes,
            "Own baskets that were assisted": total.assisted / total.made, "Assists": total.assists * per_100,
            "Turnovers": total.turnovers * per_100, "Shooting fouls drawn": total.fouls_drawn * per_100,
            "Offensive rebounds": total.offensive_rebounds * per_100, "Defensive rebounds": total.defensive_rebounds * on_defense,
            "Steals": total.steals * on_defense, "Blocks": total.blocks * on_defense}


def opponents_guarded(sources, players, blends, chosen):
    """Time spent guarding each archetype, relative to how much of it was on the floor. `chosen`: groups of rows."""
    unit = pd.Series(np.arange(len(players)), index=pd.MultiIndex.from_frame(players[["season", "player_id"]]))

    def mix(table, weight):
        rows = [unit.reindex(pd.MultiIndex.from_arrays([table.season, table[c]])).fillna(-1).astype(int).values
                for c in ("defender_id", "offensive_player_id")]
        known = (rows[0] >= 0) & (rows[1] >= 0)
        defender, attacker, amount = rows[0][known], rows[1][known], table[weight].values[known].astype(float)
        sums = np.stack([np.bincount(defender, amount * blends[attacker, a], minlength=len(players)) for a in range(blends.shape[1])], axis=1)
        totals = np.array([sums[rows].sum(0) for rows in chosen])
        return totals / totals.sum(1, keepdims=True)

    return mix(sources.matchups, "partial_possessions") / mix(sources.shared_floor, "shared_possessions")


def match_when_players_are_redrawn(fitted, blends, settings, resample):
    """How alike each archetype comes back (correlation of shares) when 30% of players are left out and the
    distance is relearned. The same draws as in models/archetype_count.py, which only keeps the worst."""
    random = np.random.default_rng([settings.random_seed, 77, resample])
    players = np.unique(fitted.player_ids)
    kept_players = random.choice(players, int(settings.resample_player_share * len(players)), replace=False)
    kept = np.isin(fitted.player_ids, kept_players)
    learning = np.isin(fitted.player_ids, kept_players[:len(kept_players) // 2]) & fitted.halves_reliable
    projection = candidate_projections(fitted.odd[learning], fitted.even[learning], settings.noise_shrinkages)[fitted.distance_name]
    full = fitted.full @ projection
    space = DistanceSpace(squared_distances(full[kept]))
    fit, _ = fit_archetypes(space, blends.shape[1], settings.random_starts_in_resamples, settings.random_seed + resample)
    return match_archetypes(blends, blends_from_distances(space, full[kept], fit.archetype_coordinates, full))[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-directory", default=PROJECT_DIRECTORY / "intermediate")
    saved = SavedStages(parser.parse_args().work_directory)
    tables, space, final, counts = saved.load("tables"), saved.load("space"), saved.load("final"), saved.load("count")
    sources = saved.load("sources")
    published = pd.read_csv(REPORTS_DIRECTORY / "player_archetype_blends.csv")
    names = list(published.columns[4:13])
    blends, fitted, fit = published[names].values, space.fitted, final["fit"]
    order = [int(np.argmax([np.corrcoef(own, column)[0, 1] for own in fit.blends.T])) for column in blends[fitted].T]
    assert sorted(order) == list(range(len(names))) and np.abs(fit.blends[:, order] - blends[fitted]).max() < 1e-3

    corners, points = fit.archetype_coordinates[order], final["distance_space"].coordinates
    typical = float(np.median(pdist(points)))
    between = cdist(corners, corners) / typical
    groups = np.array([behaviour(name) for name in feature_names(tables)])
    features = space.full_features[fitted]
    corner_features = fit.archetype_recipes[order] @ features
    assert np.allclose(cdist(corner_features @ space.projection, corner_features @ space.projection) / typical, between)

    random = np.random.default_rng(0)
    first, second = random.integers(0, len(features), (2, 20000))
    difference = features[first] - features[second]
    parts = pd.Series((difference * (difference @ space.projection @ space.projection.T)).sum(0)).groupby(groups).sum()

    players = tables.player_seasons[["season", "player_id", "possessions"]].assign(name=published.full_name.values)
    assert (published.player_id.values == players.player_id.values).all()
    label = lambda row: f"{players.name.iloc[row]} ({season_label(players.season.iloc[row])})"
    rows = np.flatnonzero(fitted)
    clearest = [rows[np.argsort(-blends[rows, a])[:CLEAREST]] for a in range(len(names))]
    floor = tables.player_games.merge(sources.possessions[["game_id", "player_id"]], on=["game_id", "player_id"]).groupby("unit")
    offense, defense = floor.offensive_possessions.sum().values.astype(float), floor.defensive_possessions.sum().values.astype(float)
    plain = plain_counts(sources, players)
    guarded = opponents_guarded(sources, players, blends, clearest)

    def in_between(a, b, count=3):
        regular = np.flatnonzero(fitted & (players.possessions.values >= REGULAR_POSSESSIONS))
        lower = np.minimum(blends[regular, a], blends[regular, b])
        found, seen = [], set()
        for row in regular[np.argsort(-lower)]:
            if min(blends[row, a], blends[row, b]) < .25 or len(found) == count:
                break
            if players.player_id.iloc[row] not in seen:
                seen.add(players.player_id.iloc[row])
                found.append({"player": label(row), "shares": [blends[row, a], blends[row, b]]})
        return found

    regular = fitted & (players.possessions.values >= REGULAR_POSSESSIONS)
    archetypes = []
    for a, name in enumerate(names):
        share = blends[fitted, a]
        examples, seen = [], set()
        for row in np.flatnonzero(regular)[np.argsort(-blends[regular, a])]:
            if players.player_id.iloc[row] not in seen:
                seen.add(players.player_id.iloc[row])
                examples.append({"player": label(row), "share": blends[row, a]})
            if len(examples) == 8:
                break
        archetypes.append({
            "name": name, "average_share": share.mean(), "players_mostly_this": int((share > .5).sum()),
            "share_among_clearest": blends[clearest[a], a].mean(), "different_players_among_clearest": int(players.player_id.iloc[clearest[a]].nunique()),
            "examples": examples, "rates": plain_rates(plain.iloc[clearest[a]], offense[clearest[a]], defense[clearest[a]]),
            "guards": dict(zip(names, guarded[a]))})
    pairs = [{"a": a, "b": b, "distance": between[a, b], "in_between": in_between(a, b),
              "made_of": distance_by_behaviour(corner_features[a] - corner_features[b], space.projection, groups).to_dict()}
             for a in range(len(names)) for b in range(a + 1, len(names))]
    steps = [{"number": count, "whole": sorted(whole), "parts": [sorted(one), sorted(other)],
              "made_of": distance_by_behaviour(corner_features[sorted(one)].mean(0) - corner_features[sorted(other)].mean(0),
                                               space.projection, groups).to_dict()}
             for count, whole, one, other in splits(splitting_order(corners, {k: counts["references"][k][0] for k in range(2, len(names) + 1)}))]
    settings = Settings()
    if not (saved.directory / "profile_redraws.pickle").exists():
        saved.save("profile_redraws", np.array(Parallel(settings.parallel_workers)(delayed(match_when_players_are_redrawn)(
            FittedPlayers.from_space(space, tables), blends[fitted], settings, draw) for draw in range(settings.player_resamples))))
    redraws = saved.load("profile_redraws")
    assert abs(redraws.min(1).mean() - counts["curve"].worst_archetype_stability[len(names)]) < .02     # the same redraws
    mostly = [players.iloc[np.flatnonzero(fitted & (blends[:, a] > .5))] for a in range(len(names))]
    checks = json.loads((REPORTS_DIRECTORY / "validation_checks.json").read_text(encoding="utf-8"))
    assert checks["archetype_order"] == names
    reliable = space.halves_reliable
    everyone = np.arange(len(players))
    result = {
        "archetypes": archetypes, "pairs": pairs, "splits": steps, "league_rates": plain_rates(plain, offense, defense),
        "match_when_redrawn": {name: {"average": redraws[:, a].mean(), "share_at_least_0.9": (redraws[:, a] >= .9).mean(), "lowest": redraws[:, a].min()}
                               for a, name in enumerate(names)},
        "different_players_mostly_this": {name: int(table.player_id.nunique()) for name, table in zip(names, mostly)},
        "player_seasons": int(fitted.sum()), "clearest": CLEAREST, "measures": len(groups),
        "typical_distance_made_of": (parts / parts.sum()).sort_values(ascending=False).to_dict(),
        "same_player_odd_and_even_games": float(np.median(np.linalg.norm(space.odd[reliable] - space.even[reliable], axis=1)) / typical),
        "described_by_the_nine": float(fit.explained_share), "mostly_one": float((blends[fitted].max(1) > .5).mean()),
        "archetypes_with_a_tenth_or_more": float((blends[fitted] >= .1).sum(1).mean()),
        "next_season_correlation": dict(zip(names, checks["blend_agreement"]["consecutive_seasons"]["correlation_by_archetype"])),
        "blend_kept_next_season": checks["blend_agreement"]["consecutive_seasons"]["average_blend_overlap"],
        "changes_tested": [{"change": v["variant"], "match": dict(zip(names, v["matched_blend_correlations"]))} for v in checks["sensitivity"]],
        "stability_by_number": {str(k): float(v) for k, v in counts["curve"].worst_archetype_stability.items() if k <= 10}}
    text = json.dumps(result, indent=1, ensure_ascii=False, default=float)
    (REPORTS_DIRECTORY / "archetype_profiles.json").write_text(text, encoding="utf-8")
    print(f"{len(everyone)} player-seasons, {len(pairs)} pairs of archetypes written")


if __name__ == "__main__":
    main()
