"""Two-player synergy pipeline. Usage: python run.py   (about 2 minutes)"""
import json
import sys
from pathlib import Path

PROJECT_FOLDER = Path(__file__).parent
sys.path.insert(0, str(PROJECT_FOLDER))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

from data.build_possessions import load_all_seasons
from models.duo_fit import agreement_between_halves, average_by_duo, unexplained_points
from models.pair_synergy_model import (POSSESSION_VARIANCE, PairEquations, PlayerEffectsModel,
                                       archetype_pair_terms, group_possessions, test_on_unseen_seasons)
from models.player_archetypes import (ARCHETYPE_COUNT, MINIMUM_POSSESSIONS, assign_archetypes,
                                      build_player_seasons)
from models.player_skills import (score_skills, shuffle_skills_between_players, skill_group_pair_terms,
                                  skill_pair_terms, skills_from_other_seasons)
from output.html_report import write_report

SEASONS = range(2020, 2026)          # 2020-21 .. 2025-26
PAIR_EFFECT_SD = .4                  # typical skill-pair effect (peak of evidence_by_effect_size)
SHUFFLE_COUNT = 40
MINIMUM_DUO_POSSESSIONS = 500
REPORTS_FOLDER = PROJECT_FOLDER / "reports"


def season_label(season):
    return f"{season}-{(season + 1) % 100:02d}"


def score_duos(player_model, skill_scores, labels, controls, pair_terms, equations):
    """Offensive fit of every duo: from the skill pattern, plus their own leftover."""
    coefficients, _ = equations.shrunken_estimates(PAIR_EFFECT_SD)
    pair_effects = coefficients[equations.control_count:]
    terms = np.column_stack([controls, pair_terms])
    leftovers = []
    for half in (0, 1):
        in_half = player_model.lineups.season_half.values == half
        leftovers.append(average_by_duo(
            player_model, unexplained_points(player_model, terms, coefficients, in_half), in_half))
    half_correlation, true_duo_sd = agreement_between_halves(*leftovers, minimum_possessions=800)

    all_lineups = np.ones(len(player_model.possessions), bool)
    duos = average_by_duo(
        player_model, unexplained_points(player_model, terms, coefficients, all_lineups), all_lineups).reset_index()

    # Team comes from the possessions themselves, so mid-season trades are right.
    player_seasons = player_model.player_seasons
    offense_team = player_model.lineups.offense_team.values
    team_codes = (pd.Series(player_seasons.team.values[player_model.lineup_rows[0][:, 0]])
                  .groupby(offense_team).agg(lambda codes: codes.mode().iloc[0]))
    share_with_team = pd.DataFrame({
        team: average_by_duo(player_model, (offense_team == team).astype(float), all_lineups).average
        for team in team_codes.index})
    main_team = share_with_team.idxmax(axis=1).values

    first, second = duos.first_row, duos.second_row
    fit_from_skills = np.zeros(len(duos))
    for (side, skill_a, skill_b), effect in zip(labels, pair_effects):
        if side == "offense":
            scores_a, scores_b = skill_scores[skill_a].values, skill_scores[skill_b].values
            product = scores_a[first] * scores_b[second]
            if skill_a != skill_b:
                product = product + scores_a[second] * scores_b[first]
            fit_from_skills += effect * product
    season = player_seasons.season.values[first]
    season_average = (pd.Series(fit_from_skills * duos.possessions).groupby(season).sum()
                      / duos.possessions.groupby(season).sum())
    trust = duos.possessions * true_duo_sd ** 2 / (duos.possessions * true_duo_sd ** 2 + POSSESSION_VARIANCE)

    duo_table = pd.DataFrame({
        "season": [season_label(s) for s in season],
        "team": team_codes.reindex(main_team).values,
        "player_a": player_seasons.name.values[first], "player_b": player_seasons.name.values[second],
        "player_a_id": player_seasons.player_id.values[first],
        "player_b_id": player_seasons.player_id.values[second],
        "shared_offensive_possessions": duos.possessions.astype(int),
        "fit_from_skills": fit_from_skills - season_average.reindex(season).values,
        "fit_beyond_skills": duos.average * trust,
    })
    duo_table["total_fit"] = duo_table.fit_from_skills + duo_table.fit_beyond_skills
    duo_table = duo_table[duo_table.shared_offensive_possessions >= MINIMUM_DUO_POSSESSIONS]
    return duo_table.sort_values("total_fit", ascending=False), half_correlation


def main():
    print("--1. Possessions and player skills --")
    possessions, player_counts = load_all_seasons(SEASONS)
    possessions["season_half"] = possessions.gameId % 2      # odd and even games
    player_seasons = assign_archetypes(build_player_seasons(possessions, player_counts))
    skill_scores = score_skills(player_seasons)

    print("--2. Player effects --")
    player_model = PlayerEffectsModel(
        group_possessions(possessions, ("season_half", "offense_team")), player_seasons)
    factorised_players = player_model.factorise()

    print("--3. Skill pair effects --")
    controls, pair_terms, labels = skill_pair_terms(player_model, skill_scores.values)
    equations = PairEquations(player_model, factorised_players, controls, pair_terms)
    coefficients, uncertainty = equations.shrunken_estimates(PAIR_EFFECT_SD)
    skill_pairs = pd.DataFrame(labels, columns=["side", "skill_a", "skill_b"])
    better_direction = np.where(skill_pairs.side == "offense", 1, -1)     # positive = good for the duo's team
    skill_pairs["effect"] = better_direction * coefficients[equations.control_count:]
    skill_pairs["uncertainty"] = uncertainty
    offense_pairs = np.where(skill_pairs.side == "offense")[0]
    defense_pairs = np.where(skill_pairs.side == "defense")[0]

    group_controls, group_terms, group_labels = skill_group_pair_terms(player_model, skill_scores)
    skill_group_pairs = pd.DataFrame(group_labels, columns=["group_a", "group_b"])
    skill_group_pairs["effect"], skill_group_pairs["standard_error"] = PairEquations(
        player_model, factorised_players, group_controls, group_terms).plain_estimates()
    print(skill_group_pairs.round(2).to_string(index=False))

    print("--4. Is it real? --")
    offense_equations = equations.keep_pairs(offense_pairs)
    archetype_controls, archetype_terms = archetype_pair_terms(player_model, ARCHETYPE_COUNT)
    archetype_equations = PairEquations(player_model, factorised_players, archetype_controls, archetype_terms)
    offense_archetype_pairs = np.arange(archetype_terms.shape[1] // 2)

    rng, shuffled_improvements = np.random.default_rng(0), []
    for _ in range(SHUFFLE_COUNT):
        shuffled_controls, shuffled_terms, _ = skill_pair_terms(
            player_model, shuffle_skills_between_players(player_seasons, skill_scores.values, rng))
        shuffled_improvements.append(PairEquations(
            player_model, factorised_players, shuffled_controls, shuffled_terms[:, offense_pairs]
        ).fit_improvement(PAIR_EFFECT_SD))

    other_season_scores = skills_from_other_seasons(player_seasons, skill_scores)
    has_other_season = other_season_scores.notna().all(axis=1).values
    lineup_known = has_other_season[player_model.lineup_rows[0]].all(axis=1)
    other_controls, other_terms, _ = skill_group_pair_terms(player_model, other_season_scores.fillna(0))
    other_effects, other_errors = PairEquations(
        player_model, player_model.factorise(lineup_known), other_controls, other_terms, lineup_known
    ).plain_estimates()

    unseen_seasons, unseen_slope, unseen_error = test_on_unseen_seasons(
        player_model, controls, pair_terms, PAIR_EFFECT_SD, SEASONS)

    overlap_by_season = []
    for season in SEASONS:
        in_season = player_model.lineups.season.values == season
        effects, errors = PairEquations(player_model, player_model.factorise(in_season),
                                        group_controls, group_terms, in_season).plain_estimates()
        overlap_by_season.append((season_label(season), effects[0], errors[0]))
    overlap_by_season = pd.DataFrame(overlap_by_season, columns=["season", "effect", "standard_error"])

    print("--5. Duos --")
    duo_table, half_correlation = score_duos(player_model, skill_scores, labels, controls, pair_terms, equations)

    checks = {
        "possessions": len(possessions),
        "games": int(possessions.gameId.nunique()),
        "evidence_offensive_skill_pairs": offense_equations.strongest_evidence(),
        "evidence_defensive_skill_pairs": equations.keep_pairs(defense_pairs).strongest_evidence(),
        "evidence_single_archetype_pairs": archetype_equations.keep_pairs(offense_archetype_pairs).strongest_evidence(),
        "fit_improvement_real_skills": offense_equations.fit_improvement(PAIR_EFFECT_SD),
        "fit_improvement_shuffled_average": float(np.mean(shuffled_improvements)),
        "fit_improvement_shuffled_highest": float(np.max(shuffled_improvements)),
        "shuffle_count": SHUFFLE_COUNT,
        "on_ball_overlap_using_other_seasons": float(other_effects[0]),
        "on_ball_overlap_using_other_seasons_error": float(other_errors[0]),
        "share_of_possessions_with_other_seasons": float(
            player_model.possessions[lineup_known].sum() / player_model.possessions.sum()),
        "unseen_season_slope": float(unseen_slope),
        "unseen_season_slope_error": float(unseen_error),
        "duo_leftover_correlation_between_halves": float(half_correlation),
    }

    REPORTS_FOLDER.mkdir(exist_ok=True)
    player_table = pd.concat([player_seasons[["season", "player_id", "name", "team", "possessions", "archetype"]],
                              skill_scores], axis=1)
    player_table = player_table[player_table.possessions >= MINIMUM_POSSESSIONS]
    player_table.round(3).to_csv(REPORTS_FOLDER / "player_skill_scores.csv", index=False)
    skill_pairs.round(3).to_csv(REPORTS_FOLDER / "skill_pair_effects.csv", index=False)
    duo_table.round(3).to_csv(REPORTS_FOLDER / "duo_fit_scores.csv", index=False)
    (REPORTS_FOLDER / "validation_checks.json").write_text(json.dumps(
        {**checks, "unseen_seasons": unseen_seasons.round(3).to_dict("records")}, indent=1))
    write_report(REPORTS_FOLDER / "two_player_synergy_report.html",
                 skill_pairs, skill_group_pairs, overlap_by_season, duo_table, checks)
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
