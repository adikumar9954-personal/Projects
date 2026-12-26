"""Test the skill pattern on 2026-27, which run.py never sees.

Usage: python check_current_season.py   (rerun any time to add new games)
Writes reports/current_season_check.json and reports/current_season_predicted_overlap.csv
"""
import json
import sys
from pathlib import Path

PROJECT_FOLDER = Path(__file__).parent
sys.path.insert(0, str(PROJECT_FOLDER))
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd
from nba_api.stats.static import players as player_directory

from data.build_possessions import load_all_seasons
from data.download_current_season import download_lineup_results, read_lineup_results
from models.current_season_check import (approximate_defender_shares, check_new_season, list_current_duos,
                                         skills_before)
from models.duo_overlap import add_predicted_overlap
from models.pair_synergy_model import PlayerEffectsModel, group_possessions
from models.player_archetypes import assign_archetypes, build_player_seasons
from models.player_skills import score_skills

EARLIER_SEASONS = range(2020, 2026)
CURRENT_SEASON = 2026
REPORTS_FOLDER = PROJECT_FOLDER / "reports"


def main():
    offline = "--offline" in sys.argv          # use only games already downloaded
    rows = (read_lineup_results if offline else download_lineup_results)(CURRENT_SEASON)
    possessions, player_counts = load_all_seasons(EARLIER_SEASONS)
    player_seasons = assign_archetypes(build_player_seasons(possessions, player_counts))
    skill_scores = score_skills(player_seasons)
    earlier_model = PlayerEffectsModel(group_possessions(possessions), player_seasons)
    result = check_new_season(earlier_model, player_seasons, skill_scores, rows, approximate_defender_shares(rows))
    result["games_downloaded"] = int(rows.game_id.nunique())
    print(json.dumps(result, indent=1))
    (REPORTS_FOLDER / "current_season_check.json").write_text(json.dumps(result, indent=1))

    # Skills come from other seasons here, so use the overlap measured that way.
    checks = json.loads((REPORTS_FOLDER / "validation_checks.json").read_text())
    duos = add_predicted_overlap(list_current_duos(skills_before(player_seasons, skill_scores), rows),
                                 checks["on_ball_overlap_using_other_seasons"])
    names = {player["id"]: player["full_name"] for player in player_directory.get_players()}
    duos.insert(0, "season", "2026-27")
    duos.insert(2, "player_a", duos.player_a_id.map(names))
    duos.insert(3, "player_b", duos.player_b_id.map(names))
    duos.round(3).to_csv(REPORTS_FOLDER / "current_season_predicted_overlap.csv", index=False)
    print(duos.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
