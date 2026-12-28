"""Which of the unsupervised archetypes work well or badly together?

Usage: python run_archetype_synergy.py      (several minutes)
Needs nba_player_archetypes/reports/. Rules for what counts as a finding are in
models/archetype_synergy_checks.py.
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
from models import archetype_synergy_checks as checks
from models.archetype_blend_pairs import (ARCHETYPE_REPORTS, SIDES, BlendSynergy, add_duo_uncertainty, effect_matrix,
                                          load_blends, predict_duos)
from models.duo_overlap import MINIMUM_DUO_POSSESSIONS
from models.pair_synergy_model import PairEquations, PlayerEffectsModel, group_possessions
from models.player_archetypes import assign_archetypes, build_player_seasons
from models.player_skills import score_skills, skill_group_pair_terms, skill_pair_terms
from run import list_duos

SEASONS = range(2020, 2026)          # 2020-21 .. 2025-26
REPORTS_FOLDER = PROJECT_FOLDER / "reports"
RUNNER_UP_COUNTS = (7, 10)
SMALLEST_TESTED_EFFECT_SIZE = .5     # used when the data favour no synergy at all, so the tests still run


def peak(evidence):
    """(typical effect size the data favour, evidence for it over 'no synergy')."""
    row = evidence.loc[evidence.log_likelihood.idxmax()]
    return float(row.effect_size), float(row.log_likelihood)


def compare_with_skills(player_model, factorised_players, synergy, skill_scores):
    """Evidence for each description of players alone, and on top of the other one."""
    skill_controls, skill_terms, labels = skill_pair_terms(player_model, skill_scores.values)
    skill_terms = skill_terms[:, [side == "offense" for side, _, _ in labels]]
    archetype_terms = synergy.terms[:, synergy.columns["offense"]]
    both_controls = np.column_stack([synergy.controls, skill_controls])

    def evidence(controls, terms):
        return float(PairEquations(player_model, factorised_players, controls, terms)
                     .evidence_by_effect_size(checks.EFFECT_SIZES).log_likelihood.max())

    return {"archetype_pairs_alone": evidence(synergy.controls, archetype_terms),
            "skill_pairs_alone": evidence(skill_controls, skill_terms),
            "archetype_pairs_after_skill_pairs": evidence(np.column_stack([both_controls, skill_terms]), archetype_terms),
            "skill_pairs_after_archetype_pairs": evidence(np.column_stack([both_controls, archetype_terms]), skill_terms)}


def on_ball_overlap_seen_by_archetypes(player_model, factorised_players, synergy, pair_effect_sd, skill_scores):
    """The archetype pattern's own estimate of the earlier on-ball overlap: regress
    its predicted synergy per lineup on the amount of on-ball overlap."""
    equations = synergy.equations(factorised_players).keep_pairs(synergy.columns["offense"])
    learned = equations.shrunken_estimates(pair_effect_sd)[0][equations.control_count:]
    predicted = synergy.terms[:, synergy.columns["offense"]] @ learned
    controls, terms, _ = skill_group_pair_terms(player_model, skill_scores)
    design = np.column_stack([controls, terms, np.ones(len(predicted))]) * np.sqrt(player_model.possessions)[:, None]
    solution = np.linalg.lstsq(design, predicted * np.sqrt(player_model.possessions), rcond=None)[0]
    return float(solution[controls.shape[1]]), predicted


def runner_up_results(player_model, factorised_players, player_seasons, predicted, count):
    """Evidence with another number of archetypes, and how alike its lineup predictions are."""
    blends, measured = load_blends(player_seasons, ARCHETYPE_REPORTS / f"player_blends_with_{count}_archetypes.csv")
    synergy = BlendSynergy(player_model, blends, measured)
    equations = synergy.equations(factorised_players).keep_pairs(synergy.columns["offense"])
    size, evidence = peak(equations.evidence_by_effect_size(checks.EFFECT_SIZES))
    learned = equations.shrunken_estimates(size)[0][equations.control_count:]
    other = synergy.terms[:, synergy.columns["offense"]] @ learned
    weights = player_model.possessions
    covariance = np.cov(predicted, other, aweights=weights)
    return {"number_of_archetypes": count, "evidence_offense": evidence,
            "correlation_of_lineup_predictions": float(covariance[0, 1] / np.sqrt(covariance[0, 0] * covariance[1, 1]))}


def duo_predictions(player_model, player_seasons, skill_scores, blends, measured, matrix, covariance):
    """Every duo with enough shared possessions, worst predicted overlap first."""
    duos = list_duos(player_model, skill_scores).drop(columns=["on_ball_score_a", "on_ball_score_b"])
    duos = duos[duos.shared_offensive_possessions >= MINIMUM_DUO_POSSESSIONS].reset_index(drop=True)
    row_of = pd.MultiIndex.from_arrays([player_seasons.season, player_seasons.player_id])
    seasons = duos.season.str[:4].astype(int)
    first, second = (row_of.get_indexer(pd.MultiIndex.from_arrays([seasons, duos[column]]))
                     for column in ("player_a_id", "player_b_id"))
    duos = duos.assign(predicted_points_per_100=predict_duos(blends.values[first], blends.values[second], matrix))
    duos = add_duo_uncertainty(duos, blends.values[first], blends.values[second], covariance)
    return duos[measured[first] & measured[second]].sort_values("predicted_points_per_100", ignore_index=True)


def main():
    print("--1. Possessions, players and blends --", flush=True)
    possessions, player_counts = load_all_seasons(SEASONS)
    possessions["season_half"] = possessions.gameId % 2
    player_seasons = assign_archetypes(build_player_seasons(possessions, player_counts))
    skill_scores = score_skills(player_seasons)
    blends, measured = load_blends(player_seasons)
    names = list(blends)
    player_model = PlayerEffectsModel(group_possessions(possessions, ("season_half", "offense_team")), player_seasons)
    factorised_players = player_model.factorise()

    print("--2. Pair effects --", flush=True)
    synergy = BlendSynergy(player_model, blends, measured)
    equations = synergy.equations(factorised_players)
    sizes, evidence = {}, {}
    for side, table in checks.evidence_by_side(synergy, equations).items():
        favoured, evidence[side] = peak(table)
        sizes[side] = max(favoured, SMALLEST_TESTED_EFFECT_SIZE)
    print("typical effect size", sizes, "evidence", evidence, flush=True)
    effects = synergy.effects(equations)

    print("--3. Is it real? --", flush=True)
    improvements = checks.fit_improvements(synergy, equations, sizes)
    unseen = checks.unseen_season_slopes(synergy, sizes, SEASONS)
    shuffled = checks.shuffled_improvements(player_model, factorised_players, player_seasons, blends, measured, sizes)
    verdicts = checks.judge_sides(improvements, shuffled, unseen)
    print(json.dumps(verdicts, indent=1), flush=True)
    by_season = checks.effects_by_season(synergy, SEASONS)
    other_effects, other_share = checks.effects_with_other_season_blends(
        player_model, player_seasons, blends, measured, synergy.average_amounts)
    judged = checks.judge_combinations(effects, by_season, other_effects, verdicts)
    # Shrunken effects are the best guess for prediction; plain ones are for testing.
    shrunken = pd.concat([synergy.effects(equations, sizes[side]).query("side == @side") for side in SIDES], ignore_index=True)
    judged["best_guess"], judged["best_guess_uncertainty"] = shrunken.effect, shrunken.standard_error
    judged["average_amount_on_floor"] = np.concatenate(synergy.average_amounts)
    judged.insert(1, "archetype_a", [names[index] for index in judged["first"]])
    judged.insert(2, "archetype_b", [names[index] for index in judged["second"]])

    print("--4. Comparisons and simulations --", flush=True)
    simulated, simulation_summary = checks.simulated_checks(synergy, factorised_players, sizes)
    skills = compare_with_skills(player_model, factorised_players, synergy, skill_scores)
    overlap, predicted = on_ball_overlap_seen_by_archetypes(
        player_model, factorised_players, synergy, sizes["offense"], skill_scores)
    runner_ups = [runner_up_results(player_model, factorised_players, player_seasons, predicted, count)
                  for count in RUNNER_UP_COUNTS]

    summary = {
        "possessions": len(possessions), "archetypes": names,
        "share_of_possessions_with_every_blend_measured": float(
            player_model.possessions[measured[player_model.lineup_rows].all(axis=(0, 2))].sum() / player_model.possessions.sum()),
        "typical_effect_size": sizes, "evidence_over_no_synergy": evidence, "whole_pattern": verdicts,
        "unseen_seasons": {side: unseen[side][0].to_dict("records") for side in SIDES},
        "findings": int(judged.is_finding.sum()),
        "share_of_possessions_with_other_season_blends": other_share,
        "simulations": {**simulation_summary, "fit_improvement_without_synergy_average": simulated.mean().to_dict(),
                        "fit_improvement_without_synergy_highest": simulated.max().to_dict()},
        "compared_with_hand_picked_skills": skills,
        "on_ball_overlap_implied_by_archetypes": overlap,
        "other_numbers_of_archetypes": runner_ups}
    REPORTS_FOLDER.mkdir(exist_ok=True)
    (REPORTS_FOLDER / "archetype_synergy_checks.json").write_text(json.dumps(summary, indent=1))
    judged.drop(columns=["first", "second"]).round(4).to_csv(REPORTS_FOLDER / "archetype_pair_effects.csv", index=False)
    matrix = effect_matrix(judged, "offense", len(names), "best_guess")
    covariance = synergy.offense_covariance(equations, sizes["offense"])
    pd.DataFrame(covariance).round(6).to_csv(REPORTS_FOLDER / "archetype_pair_error_covariance.csv", index=False)
    duo_predictions(player_model, player_seasons, skill_scores, blends, measured, matrix, covariance).round(3).to_csv(
        REPORTS_FOLDER / "archetype_duo_predictions.csv", index=False)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
