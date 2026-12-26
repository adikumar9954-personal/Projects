"""
models/player_skills.py
=======================
Skill archetypes: a player can hold several at once.

Each skill is built from style rates (never on/off impact). A score is 0 up to
the 60th percentile of rotation players that season, 1 from the 90th, and
linear in between, so Wembanyama can be a full rim protector, a full rim
runner and a partial pull-up shooter in the same season.
"""

import numpy as np
import pandas as pd

from models.player_archetypes import MINIMUM_POSSESSIONS, ROTATION_POSSESSIONS

# skill name -> style rates that define it (equal-weighted z-scores)
OFFENSIVE_SKILLS = {
    "Pull-Up Shooter":      ["pullup_threes"],
    "Spot-Up Shooter":      ["spot_up_threes"],
    "Midrange/Post Scorer": ["pullup_twos", "post_up_shots"],
    "Driver":               ["drives"],
    "Playmaker":            ["assists"],
    "Rim Runner":           ["cuts_lobs_putbacks"],
    "Offensive Rebounder":  ["offensive_rebounds"],
}
DEFENSIVE_SKILLS = {
    "Rim Protector":        ["blocks"],
    "Steals Specialist":    ["steals"],
    "Defensive Rebounder":  ["defensive_rebounds"],
}
ALL_SKILLS = {**OFFENSIVE_SKILLS, **DEFENSIVE_SKILLS}

# Offensive skills collapsed into three groups for better-measured estimates.
OFFENSIVE_SKILL_GROUPS = {
    "On-ball creation":     ["Pull-Up Shooter", "Midrange/Post Scorer", "Driver", "Playmaker"],
    "Spot-up shooting":     ["Spot-Up Shooter"],
    "Inside finishing and rebounding": ["Rim Runner", "Offensive Rebounder"],
}


def score_skills(player_seasons: pd.DataFrame, zero_percentile=.60, full_percentile=.90) -> pd.DataFrame:
    """Player-season x skill matrix in [0, 1], aligned with `player_seasons`."""
    rates = player_seasons.copy()
    rates["spot_up_threes"] = rates.three_point_attempts - rates.pullup_threes
    scores = pd.DataFrame(0.0, index=rates.index, columns=list(ALL_SKILLS))
    for season in rates.season.unique():
        in_season = rates.season == season
        is_rotation = in_season & (rates.possessions >= ROTATION_POSSESSIONS)
        for skill, style_rates in ALL_SKILLS.items():
            composite = sum((rates.loc[in_season, rate] - rates.loc[is_rotation, rate].mean())
                            / rates.loc[is_rotation, rate].std() for rate in style_rates)
            zero_at, full_at = composite[is_rotation[in_season]].quantile([zero_percentile, full_percentile])
            scores.loc[in_season, skill] = ((composite - zero_at) / (full_at - zero_at)).clip(0, 1)
    scores[(rates.possessions < MINIMUM_POSSESSIONS).values] = 0.0
    return scores


def _teammate_products(lineup_scores: np.ndarray):
    """lineup_scores: lineups x 5 players x traits.

    Returns (single-player controls, teammate pair terms, trait index pairs).
    Pair term (a, b) sums a_i*b_j + b_i*a_j over every two *different*
    teammates. What one player gains from holding both traits himself goes in
    the controls, so versatility is not mistaken for synergy.
    """
    lineup_totals = lineup_scores.sum(axis=1)
    controls, pair_terms, trait_pairs = [lineup_totals], [], []
    for a in range(lineup_scores.shape[2]):
        for b in range(a, lineup_scores.shape[2]):
            same_player = (lineup_scores[:, :, a] * lineup_scores[:, :, b]).sum(axis=1)
            controls.append(same_player[:, None])
            pair_terms.append((lineup_totals[:, a] * lineup_totals[:, b] - same_player) / (2 if a == b else 1))
            trait_pairs.append((a, b))
    return np.column_stack(controls), np.column_stack(pair_terms), trait_pairs


def skill_pair_terms(player_model, skill_scores: np.ndarray):
    """Returns (controls, pair terms, [(side, skill_a, skill_b), ...])."""
    skill_names = list(ALL_SKILLS)
    controls, pair_terms, labels = [], [], []
    for side, (side_name, skills) in enumerate([("offense", OFFENSIVE_SKILLS), ("defense", DEFENSIVE_SKILLS)]):
        columns = [skill_names.index(skill) for skill in skills]
        lineup_scores = skill_scores[player_model.lineup_rows[side]][:, :, columns]
        side_controls, side_pairs, trait_pairs = _teammate_products(lineup_scores)
        controls.append(side_controls)
        pair_terms.append(side_pairs)
        labels += [(side_name, list(skills)[a], list(skills)[b]) for a, b in trait_pairs]
    return np.column_stack(controls), np.column_stack(pair_terms), labels


def skill_group_pair_terms(player_model, skill_scores: pd.DataFrame):
    """Same as skill_pair_terms for the three offensive skill groups."""
    group_scores = np.column_stack([skill_scores[skills].mean(axis=1) for skills in OFFENSIVE_SKILL_GROUPS.values()])
    controls, pair_terms, trait_pairs = _teammate_products(group_scores[player_model.lineup_rows[0]])
    names = list(OFFENSIVE_SKILL_GROUPS)
    return controls, pair_terms, [(names[a], names[b]) for a, b in trait_pairs]


def skills_from_other_seasons(player_seasons: pd.DataFrame, skill_scores: pd.DataFrame) -> pd.DataFrame:
    """Each player's average skills over all seasons except the current one
    (NaN if there is none): scores that cannot reflect this year's lineups."""
    has_minutes = (player_seasons.possessions >= MINIMUM_POSSESSIONS).values
    usable_scores = skill_scores.mul(np.where(has_minutes, 1.0, np.nan), axis=0)
    by_player = usable_scores.assign(player_id=player_seasons.player_id.values).groupby("player_id")[list(skill_scores)]
    career_total, career_seasons = by_player.transform("sum"), by_player.transform("count")
    other_seasons = career_seasons.sub(has_minutes.astype(int), axis=0)
    return (career_total - usable_scores.fillna(0)) / other_seasons.where(other_seasons > 0)


def shuffle_skills_between_players(player_seasons, skill_scores: np.ndarray, rng) -> np.ndarray:
    """Give every player another player's whole skill career."""
    has_minutes = (player_seasons.possessions >= MINIMUM_POSSESSIONS).values
    usable_rows = np.where(has_minutes)[0]
    player_ids, seasons = player_seasons.player_id.values, player_seasons.season.values
    row_of = {(seasons[row], player_ids[row]): row for row in usable_rows}
    rows_of_player = {}
    for row in usable_rows:
        rows_of_player.setdefault(player_ids[row], []).append(row)
    unique_players = np.unique(player_ids[usable_rows])
    donor_of = dict(zip(unique_players, rng.permutation(unique_players)))
    shuffled = np.zeros_like(skill_scores)
    for row in usable_rows:
        donor = donor_of[player_ids[row]]
        shuffled[row] = skill_scores[row_of.get((seasons[row], donor), rng.choice(rows_of_player[donor]))]
    return shuffled
