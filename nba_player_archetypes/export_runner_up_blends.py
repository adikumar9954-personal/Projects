"""Write player blends for the runner-up numbers of archetypes (seven and ten).

    python export_runner_up_blends.py       a few seconds; needs a finished run.py

They let later work check whether its conclusions depend on having nine archetypes.
Same layout as reports/player_archetype_blends.csv, fitted player-seasons only.
Each archetype is labelled by its purest player, since only the chosen nine are named.
"""
import argparse

import numpy as np
import pandas as pd

from config import REPORTS_DIRECTORY
from data.load_sources import load_player_names
from output.write_reports import season_label
from run import PROJECT_DIRECTORY, SavedStages

RUNNER_UP_COUNTS = (7, 10)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-directory", default=PROJECT_DIRECTORY / "intermediate")
    saved = SavedStages(parser.parse_args().work_directory)
    tables, space, references = saved.load("tables"), saved.load("space"), saved.load("count")["references"]
    players = tables.player_seasons[space.fitted]
    names = players.player_id.map(load_player_names()).values
    for count in RUNNER_UP_COUNTS:
        blends = references[count][0].blends
        table = pd.DataFrame({"season": players.season.map(season_label).values, "player_id": players.player_id.values,
                              "full_name": names, "offensive_plus_defensive_possessions": players.possessions.astype(int).values})
        for index in np.argsort(-blends.mean(0)):
            table[f"Plays like {names[blends[:, index].argmax()]}"] = blends[:, index].round(4)
        table["used_to_find_archetypes"] = True
        assert table.shape[1] == count + 5, "two archetypes share a purest player"
        table.to_csv(REPORTS_DIRECTORY / f"player_blends_with_{count}_archetypes.csv", index=False)
        print(count, list(table.columns[4:-1]))


if __name__ == "__main__":
    main()
