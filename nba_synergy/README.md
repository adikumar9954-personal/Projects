# NBA Two-Player Synergy

Do certain *types* of players make each other better or worse, beyond how good
they are individually? Built on 1.43 million possessions, 2020-21 to 2025-26.

There are two versions, plus a test of whether shooting and defending ratings add anything. The **archetype version** uses the nine unsupervised archetypes
from `../nba_player_archetypes`; the **skill version** uses ten hand-picked skills.

**Start here:** `reports/archetype_synergy_report.html` (archetypes), then
`reports/rating_synergy_report.html` (ratings) and `reports/two_player_synergy_report.html` (skills)

## Findings: archetypes

Points per 100 possessions for two pure examples, best guess (raw estimate and standard error).
Real players are blends, so real duos see a fraction of this.

| Combination | Effect |
|---|---|
| Two pull-up shooting lead guards | -2.4 (-4.6 +/- 1.4) |
| Pull-up shooting lead guard + mid-range shot creator | -2.3 (-2.9 +/- 0.9) |
| Two spot-up three-point shooters | -2.1 (-3.0 +/- 0.9) |
| Three-point shooting big man + hook- and jump-shooting big man (rare) | -1.8 (-6.3 +/- 2.2) |
| Corner shooter who defends scorers + pull-up shooting lead guard | +1.3 (+1.8 +/- 0.7) |
| Spot-up three-point shooter + pull-up shooting lead guard | +1.4 (+1.7 +/- 0.7) |
| Spot-up three-point shooter + hook- and jump-shooting big man | +1.8 (+3.3 +/- 1.0) |

- These seven of 45 passed rules fixed beforehand (`models/archetype_synergy_checks.py`). At this
  strictness about one in ten could still be luck.
- **The offensive pattern is real:** slope 1.17 +/- 0.16 on unseen seasons, better than all 200 reshuffles.
- **2026-27 agrees but does not prove it:** frozen predictions have slope 1.06 +/- 0.76 (465 games).
- **No defensive synergy found.** The archetypes say whom a player guards, not how well.
- **Not independent of the skill version.** Same seasons, largely the same pattern: with either in the
  model the other adds almost nothing. The hand-picked skills fit somewhat better (evidence 25 vs 15).
- **Effects are relative.** Blends add up to 100%, so only "better or worse than these two archetypes'
  usual combinations" can be measured, not whether an archetype pairs well with everyone.
- With seven or ten archetypes the lineup predictions correlate 0.92 with these.

## Findings: does a better teammate change the fit?

**Not shown.** Nine archetypes x five results ratings (three-year rolling averages from `../nba_player_archetypes`),
56 combinations, on top of player values and archetype pairs. None of the four patterns passed rules fixed
beforehand (`models/rating_synergy_checks.py`), so there are no findings and no new duo list.

| Pattern | Slope on unseen seasons | Shuffles beaten | Largest typical effect still possible |
|---|---|---|---|
| Archetype + teammate's shooting rating | 0.04 +/- 0.36 | 61% | 0.20 |
| Shooting rating + teammate's shooting rating | 0.88 +/- 0.64 | 87% | 0.09 |
| Archetype + teammate's defending rating | 0.67 +/- 0.67 | 76% | 0.35 |
| Defending rating + teammate's defending rating | -2.52 +/- 4.17 | 28% | 0.40 |

Points per 100 possessions for a teammate one typical step better (threes: 2.2 makes per 100 attempts).

- Good shooters still matter; their own value is counted. What is missing is a reliable sign that they help
  some archetypes more than others.
- **Ratings are taken as of the season before,** because this season's makes are part of this season's points.
  2020-21 therefore has none, and the test covers the other five seasons.
- **An earlier version had a defensive near miss** (slope 0.77 +/- 0.41, 97% of shuffles beaten, ratings pooled
  from all other seasons). It did not hold up with three-year ratings.
- The seven archetype findings keep their direction with ratings in the model; all stay clearly nonzero.

## Findings: hand-picked skills

1. **On-ball skills overlap.** Two teammates who both pull up, post/midrange,
   drive and playmake score less together than their individual impact implies:
   about -5 pts/100 for the most ball-dominant pairs (Doncic + Irving,
   Lillard + McCollum). It is negative in all six full seasons separately.
   **2026-27 has not confirmed it yet**: the first 452 games give +1.6 +/- 8.7
   (95%), too imprecise to confirm or rule out the earlier pattern.
2. **Everything else is small.** Spot-up shooting + inside finishing and similar pairings are
   within about 1 pt/100 of zero and not distinguishable from it.
3. **No defensive synergy detected** using blocks, steals and rebounds. Those are
   crude defensive skills, so this is "not found", not "does not exist".
4. **Several skills per player beats one archetype per player** (log-likelihood
   25.1 vs 15.6 over no synergy).
5. **Single-duo results are mostly noise.** A duo's leftover beyond the skill
   pattern correlates only 0.19 between odd and even games.

Duo tables report predicted overlap only. Positive "fits" were all small and mostly
low-minute duos, so they are not listed. Overlap is not quality either: a pair of
stars can overlap and still be excellent.

## Result files (`reports/`)

| File | Contents |
|---|---|
| `two_player_synergy_report.html` | Readable report with a searchable duo table |
| `skill_pair_effects.csv` | Effect of each skill-with-skill pairing |
| `duo_predicted_overlap.csv` | Predicted on-ball overlap, every duo with 500+ shared offensive possessions |
| `player_skill_scores.csv` | Each player's ten skill scores by season |
| `archetype_synergy_report.html` | Readable archetype report with a duo lookup |
| `archetype_pair_effects.csv` | All 45 combinations, offense and defense, with every test |
| `archetype_duo_predictions.csv` | Prediction and uncertainty for every duo with 500+ shared offensive possessions |
| `archetype_duo_predictions_current_season.csv` | The same for 2026-27, from blends in earlier seasons |
| `archetype_synergy_checks.json` | Whole-pattern tests, simulations and comparisons |
| `archetype_synergy_current_season.json` | Frozen predictions tested on 2026-27 |
| `archetype_pair_error_covariance.csv` | Lets duo uncertainty be computed without rerunning |
| `rating_synergy_report.html` | Readable report on the ratings test |
| `rating_pair_effects.csv` | All 56 combinations with every test |
| `rating_synergy_checks.json`, `rating_synergy_current_season.json` | Whole-pattern tests, simulations, and 2026-27 |
| `validation_checks.json` | Results of the checks described below |
| `current_season_check.json` | The overlap test on 2026-27 games so far |
| `current_season_predicted_overlap.csv` | The same for 2026-27, from skills shown in earlier seasons |

## Method

| Step | File |
|---|---|
| Download play-by-play | `data/download_play_by_play.py` |
| Rebuild all ten players for every possession | `data/build_possessions.py` |
| Skill scores: each player 0-1 on ten skills, several at once | `models/player_skills.py` |
| One-label archetypes (k-means), kept for comparison | `models/player_archetypes.py` |
| Player effects + pair terms, and the tests | `models/pair_synergy_model.py` |
| Named duos | `models/duo_overlap.py` |
| Archetype blends as pair terms, centred effects | `models/archetype_blend_pairs.py` |
| What counts as a finding | `models/archetype_synergy_checks.py` |
| Ratings as pair terms, and what counts as a finding | `models/rating_pairs.py`, `models/rating_synergy_checks.py` |
| Lineup-based inputs for `../nba_player_archetypes` | `data/export_archetype_inputs.py` |
| 2026-27 lineup results and test | `data/download_current_season.py`, `models/current_season_check.py` |

Points per possession = season x home x score margin + 5 offensive players +
5 defensive players + skill pairs. Skills use playing style only, never on/off
results. `reports/validation_checks.json` holds the checks: held-out seasons, skills
reshuffled between players, and skills taken only from a player's other seasons.

## Difference from `nba_valuation`

`compatibility` there is `pair_net_rating - (rapm_A + rapm_B)`. The pair's net
rating also contains the other three teammates, so the score largely measures who
else was on the floor: rebuilt on this data it correlates 0.49 with those
teammates' quality. Here all ten players are controlled for.

## Limits

- Skills come from the box score and shot types: no height, screens, or tracking.
- Observational: coaches choose who plays together.
- Regular season only.
- 2026-27 comes from pbpstats.com, which does not say which defenders a lineup
  faced. They are estimated from playing time (checked on 2024-25 and 2025-26:
  moves the overlap by at most 0.3). Lineups with rookies are left out.

## Run

```bash
pip install -r requirements.txt
python run.py              # about 2 minutes, needs ~4 GB RAM
python run_archetype_synergy.py                      # about 8 minutes, needs ~8 GB RAM
python check_archetype_synergy_current_season.py     # tests 2026-27; --offline skips new games
python output/archetype_synergy_report.py            # builds the archetype report
python run_rating_synergy.py                         # about 7 minutes, needs ~12 GB RAM
python check_rating_synergy_current_season.py        # tests 2026-27; --offline skips new games
python output/rating_synergy_report.py               # builds the ratings report
python -m pytest tests
python check_current_season.py   # adds new 2026-27 games; slow server, first run ~45 min
```
