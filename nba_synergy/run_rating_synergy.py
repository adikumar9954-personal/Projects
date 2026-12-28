"""Does a teammate's shooting or defending rating change which archetypes fit together?

Usage: python run_rating_synergy.py      (several minutes)
Needs nba_player_archetypes/reports/. Rules for what counts as a finding are in
models/rating_synergy_checks.py.
"""
import json
import os
import sys
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

PROJECT_FOLDER = Path(__file__).parent
sys.path.insert(0, str(PROJECT_FOLDER))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

from data.build_possessions import load_all_seasons
from models import rating_synergy_checks as checks
from models.archetype_blend_pairs import BlendSynergy, load_blends
from models.pair_synergy_model import PlayerEffectsModel, group_possessions
from models.player_archetypes import assign_archetypes, build_player_seasons
from models.rating_pairs import (PATTERNS, RATINGS, ArchetypePart, RatingSynergy, combination_effects, load_results,
                                 ratings_before_season, typical_step)

SEASONS = range(2020, 2026)          # 2020-21 .. 2025-26
RATED_SEASONS = range(2021, 2026)    # a rating needs an earlier season
REPORTS_FOLDER = PROJECT_FOLDER / "reports"


def by_name(values):
    return {f"{side}: {kind}": values[side, kind] for side, kind in PATTERNS}


def earlier_findings(player_model, factorised_players, blends, measured, synergy):
    """The published archetype findings, before and after ratings enter the model."""
    published = pd.read_csv(REPORTS_FOLDER / "archetype_pair_effects.csv")
    with_ratings = checks.archetype_effects_with_ratings(player_model, factorised_players, blends, measured, synergy)
    table = published.assign(with_ratings=with_ratings.effect, with_ratings_error=with_ratings.standard_error)[published.is_finding]
    return table[["archetype_a", "archetype_b", "effect", "standard_error", "with_ratings", "with_ratings_error"]].to_dict("records")


def main():
    print("--1. Possessions, blends and three-year ratings --", flush=True)
    possessions, player_counts = load_all_seasons(SEASONS)
    player_seasons = assign_archetypes(build_player_seasons(possessions, player_counts))
    blends, measured = load_blends(player_seasons)
    results, half_believed_at = load_results()
    ratings, known = ratings_before_season(player_seasons, results, half_believed_at)
    step = typical_step(ratings, known, player_seasons.possessions.values)
    player_model = PlayerEffectsModel(group_possessions(possessions), player_seasons)
    factorised_players = player_model.factorise()

    print("--2. Effects --", flush=True)
    archetypes = BlendSynergy(player_model, blends, measured)
    synergy = RatingSynergy(player_model, blends, ratings / step, known)
    archetype_part = ArchetypePart(player_model, factorised_players, archetypes)
    equations = archetype_part.add(synergy.controls, synergy.terms)
    evidence = checks.evidence(synergy, equations)
    sizes = {pattern: max(evidence[pattern][0], checks.SMALLEST_TESTED_EFFECT_SIZE[pattern[1]]) for pattern in PATTERNS}
    effects = combination_effects(synergy, equations)

    print("--3. Is it real? --", flush=True)
    by_season_slopes, slopes = checks.unseen_season_slopes(archetypes, blends.values, results, half_believed_at, step, sizes, RATED_SEASONS)
    improvements = checks.fit_improvements(synergy, equations, sizes)
    shuffled = checks.shuffled_improvements(archetype_part, player_seasons, blends.values, ratings / step, known, sizes)
    verdicts = checks.judge_patterns(improvements, shuffled, slopes)
    judged = checks.judge_combinations(effects, checks.effects_by_season(archetypes, synergy, RATED_SEASONS), verdicts)
    # Shrunken effects are the best guess for prediction; plain ones are for testing.
    shrunken = combination_effects(synergy, equations, sizes)
    judged["best_guess"], judged["best_guess_uncertainty"] = shrunken.effect, shrunken.standard_error
    judged["first"] = [blends.columns[value] if isinstance(value, (int, np.integer)) else value for value in judged["first"]]

    print("--4. Simulations and earlier findings --", flush=True)
    chance, simulations = checks.simulated_checks(archetypes, synergy, factorised_players, equations, sizes)
    everyone = known[player_model.lineup_rows].all(axis=2)
    weights = player_model.possessions * player_model.lineups.season.isin(RATED_SEASONS).values
    summary = {
        "possessions": len(possessions), "possessions_in_rated_seasons": int(weights.sum()), "archetypes": list(blends), "ratings": RATINGS,
        "typical_step_in_makes_per_100_attempts": dict(zip(RATINGS, 100 * step)),
        "share_of_possessions_with_ratings": {
            "all ten players": float(weights[everyone.all(axis=0)].sum() / weights.sum()),
            "all five on offense": float(weights[everyone[0]].sum() / weights.sum())},
        "typical_effect_size_favoured": by_name({pattern: evidence[pattern][0] for pattern in PATTERNS}),
        "largest_typical_effect_size_not_ruled_out": by_name({pattern: evidence[pattern][2] for pattern in PATTERNS}),
        "typical_effect_size_tested": by_name(sizes),
        "evidence_beyond_archetype_pairs": by_name({pattern: evidence[pattern][1] for pattern in PATTERNS}),
        "whole_patterns": by_name(verdicts), "unseen_seasons": by_season_slopes.to_dict("records"),
        "findings": int(judged.is_finding.sum()),
        "simulations": {**simulations, "fit_improvement_without_any_effect_average": by_name(chance.mean())},
        "earlier_archetype_findings": earlier_findings(player_model, factorised_players, blends, measured, synergy)}
    judged.rename(columns={"first": "player", "second": "teammate_rating"}).round(4).to_csv(REPORTS_FOLDER / "rating_pair_effects.csv", index=False)
    (REPORTS_FOLDER / "rating_synergy_checks.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
