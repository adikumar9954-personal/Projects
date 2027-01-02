"""How far back should a rating look? Compares windows by how well they predict the next quarter of a season.

    python check_rating_window.py            about 6 minutes; writes reports/rating_window_check.json

Every season from 2014-15 on is cut into four quarters. For each of the last 28 quarters, players are rated from earlier
games only, and the ratings predict the points per 100 of every lineup in that quarter whose ten players all played in
the quarter before. Each window gets the pull toward the starting point that suits it, chosen on the other quarters.
"""
import run_role_overlap as roles                 # sets the number of threads before numpy loads

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from data.build_possessions import load_all_seasons
from models.current_ratings import QUARTERS, CurrentRatings, QuarterlyResults, add_quarters, fading
from models.pair_synergy_model import POSSESSION_VARIANCE

FIRST_TESTED = 20                                # five seasons to look back on
STRENGTHS = [(offense, defense) for offense in (1.4, 1.7, 2.0, 2.4) for defense in (1.4, 1.75, 2.2, 2.6)]


def only_last(quarters):
    return lambda latest: (np.arange(latest, -1, -1) < quarters).astype(float)


WINDOWS = {f"last {q / QUARTERS:g} seasons": only_last(q) for q in (1, 2, 4, 8, 12, 20)}
WINDOWS["this season so far"] = lambda latest: (np.arange(latest + 1) // QUARTERS == latest // QUARTERS).astype(float)
# Five seasons back at most, so that every window can use the same games.
WINDOWS.update({f"counts half after {h:g} seasons": lambda latest, h=h: fading(latest, h) * only_last(20)(latest) for h in (.75, 1, 1.25, 1.5, 2, 2.5)})


def improvement(results, window, quarter):
    """Log-likelihood gained over knowing nothing about the players, for every strength of the pull."""
    chosen = np.flatnonzero(results.quarter == quarter)
    played_before = results.sums[quarter - 1][3].sum(axis=0) >= 100
    chosen = chosen[played_before[results.lineup_rows[:, chosen]].all(axis=(0, 2))]
    weight = np.sqrt(results.possessions[chosen])[:, None]
    context = results.design[chosen][:, results.starts[4] + len(results.sums):].toarray() * weight
    remove_context = lambda x: x - context @ np.linalg.lstsq(context, x, rcond=None)[0]
    seen = remove_context(results.points[chosen] * weight[:, 0])
    model, gains = CurrentRatings(results, latest=quarter - 1, weights=WINDOWS[window](quarter - 1)), []
    for strengths in STRENGTHS:
        expected = remove_context(model.solve(strengths).players_only(chosen) * weight[:, 0])
        gains.append((2 * expected @ seen - expected @ expected) / (2 * POSSESSION_VARIANCE))
    return gains


def compare_windows(results):
    quarters = range(FIRST_TESTED, len(results.sums))
    jobs = [(window, quarter) for window in WINDOWS for quarter in quarters]
    gains = np.array(Parallel(roles.WORKERS, max_nbytes="1M")(delayed(improvement)(results, *job) for job in jobs)).reshape(len(WINDOWS), len(quarters), -1)
    chosen = (gains.sum(axis=1, keepdims=True) - gains).argmax(axis=2)
    gains = np.take_along_axis(gains, chosen[..., None], axis=2)[..., 0]
    behind = gains - gains[gains.sum(axis=1).argmax()]
    return [{"window": window, "improvement": float(gains[i].sum()), "behind_the_best": float(behind[i].sum()),
             "standard_error": float(behind[i].std(ddof=1) * len(quarters) ** .5),
             "strengths": STRENGTHS[np.bincount(chosen[i]).argmax()]} for i, window in enumerate(WINDOWS)]


def share_that_is_signal(possessions):
    """Rate everybody from odd and from even games; what both agree on is signal. Regular players only, and only what
    their own results say, without the start from playing time that both halves share."""
    place = possessions.gameId.rank(method="dense").astype(int)
    halves, found = [QuarterlyResults(possessions[place % 2 == half]) for half in (0, 1)], []
    for quarters in (1, 2, 4, 8, 12, 20):
        rows = []
        for latest in range(quarters - 1, len(halves[0].sums), max(quarters, 2)):
            own = []
            for half in halves:
                model = CurrentRatings(half, latest=latest, weights=only_last(quarters)(latest), player_sds=(1.7, 1.75))
                numbers = np.append(model.numbers[:-2], 0.0)[np.where(model.place >= 0, model.place, -1)]
                own.append(pd.DataFrame({"own": numbers[:half.players] - numbers[half.players:2 * half.players],
                                         "played": model.faded_possessions.sum(axis=0)}, index=half.player_ids))
            both = own[0].join(own[1], lsuffix="_a", rsuffix="_b", how="inner")
            rows.append(both[both.played_a + both.played_b >= 1500 * quarters])
        rows = pd.concat(rows)
        agreement = float(rows.own_a.corr(rows.own_b))
        found.append({"seasons": quarters / QUARTERS, "players": len(rows), "typical_possessions": float((rows.played_a + rows.played_b).median()),
                      "share": 2 * agreement / (1 + agreement)})
    return found


def main():
    possessions = add_quarters(load_all_seasons(range(2014, 2026))[0])
    results = QuarterlyResults(possessions)
    roles.write(roles.REPORTS_FOLDER / "rating_window_check.json", {
        "windows": compare_windows(results), "share_that_is_signal": share_that_is_signal(possessions)})


if __name__ == "__main__":
    main()
