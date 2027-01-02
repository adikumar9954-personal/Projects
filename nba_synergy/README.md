# NBA Two-Player Synergy

Are two players worth more or less together than the sum of the two? Built on 2.83 million possessions,
2014-15 to 2025-26.

**Start here:** `reports/full_findings_report.html` brings together everything found here and in
`../nba_player_archetypes`, with the methods, assumptions, corrections and limits. Rebuild it with
`python output/full_findings_report.py` after any result changes.

**To take one duo apart step by step:** `reports/role_overlap_report.html`

**To look up players and duos:** `reports/players_and_duos_report.html` lists every player's archetype percentages by season,
with a page per archetype, and the main duos.

## Findings

- **Two shot creators overlap.** Two pure ones cost about 5 points per 100 possessions (-4.7 +/- 1.4, 95%)
  compared with pairing them with other roles; 4.4 to 5.9 depending on how single players are rated. Real players are
  mixes, so the most overlapping duos lose about 1.7.
- **It passed a clean test.** The size was learned on 2020-21 to 2025-26. Predictions and rules were committed
  (`ab3165c`) before any result of 2014-15 to 2019-20 was computed.
- **Nothing else held up.** Two spot-up shooters looked like an overlap in recent seasons but not in the test.
- **Why:** shots go in less often than the two players' values add up to, mainly their teammates' shots. The creators
  themselves take fewer shots at the same accuracy.
- **Whole duos:** both players' own ratings + overlap + what the two did beyond that. These are current ratings, not
  season ratings. Rated before a quarter of a season, 85% (+/- 6, standard error) of the gap between two duos showed up in
  that quarter. A typical 95% margin is +/-5 points.

Points per 100 possessions for two players who are 100% the same role, with standard errors:

| Two of the same role | Learned, 2020-26 | Tested, 2014-20 | Result |
|---|---|---|---|
| Shot creator | -5.6 +/- 0.9 | -6.6 +/- 1.4 | Confirmed |
| Spot-up shooter | -2.3 +/- 1.0 | +0.1 +/- 1.1 | Not confirmed |
| Perimeter defender | -0.3 +/- 1.1 | -1.1 +/- 1.5 | No prediction made |
| Big man | -2.0 +/- 1.4 | -0.6 +/- 1.4 | No prediction made |

### Corrected after the test

The table above is the test as it was run. Its model started every player at league average, but players with little
playing time are clearly worse. Starting them from their playing time (log possessions, one slope for offense and one for
defense) predicts unseen games better in both periods and makes the overlap smaller. It stays negative in all twelve
seasons. This is a repair, not a second confirmation. Two pure shot creators, with standard errors:

| How single players are rated | 2020-26 | 2014-20 | Both |
|---|---|---|---|
| Starting from playing time (used for everything after the test) | -4.2 +/- 0.9 | -5.0 +/- 1.4 | -4.4 +/- 0.8 |
| Starting from playing time in other seasons | -5.4 +/- 0.9 | -6.5 +/- 1.4 | -5.7 +/- 0.8 |
| Starting from league average, as tested | -5.6 +/- 0.9 | -6.6 +/- 1.4 | -5.9 +/- 0.8 |
| Hardly pulled toward any start | -5.7 +/- 1.0 | -4.7 +/- 1.6 | -5.4 +/- 0.9 |

Playing time is partly a result of playing well, so the first row may correct too much. The -4.7 used for duo totals comes
from the same model with only the shot-creator overlap in it.

### With overlapping defensive measures collapsed

Whom a player guards is described by 19 overlapping measures. `run_role_overlap.py collapsed` repeats everything with roles that
collapse them into three (`../nba_player_archetypes/export_roles_with_guarding_collapsed.py`). Two pure shot creators cost
-4.0 +/- 1.3 (95%) instead of -4.7 +/- 1.4, negative in all twelve seasons. The difference is scale: creator shares spread out more,
so a pure creator is less extreme. Two players each one typical step above usual cost 0.28 against 0.27 points on recent seasons and
0.21 against 0.22 on older ones. Two spot-up shooters still show nothing clear (-0.5 +/- 1.3). Both periods had been seen before,
so this is a check and not a new test. The published roles and ratings are unchanged.

### Why there are no season ratings

A season is only how the calendar is cut. `check_rating_window.py` rates players from earlier games and predicts the next
quarter of a season, 28 times (2019-20 to 2025-26). Log-likelihood gained over knowing nothing about the players:

| Rated from | Gained | Behind the best, +/- standard error |
|---|---|---|
| This season so far | 699 | -254 +/- 37 |
| Last season's worth of games | 796 | -157 +/- 22 |
| Last three seasons | 877 | -77 +/- 13 |
| **Everything, counting half after 1.5 seasons** | **954** | best |

Counting half after 1.25 to 2 seasons does about equally well. No window makes ratings settle: 64% of a one-season rating is
signal and 72% of a three-season one, but older games describe an older player. A duo's own effect needs about 33,000
shared possessions to be half signal, so it is always pulled close to the prediction. The model is
`models/current_ratings.py`. How players and duos typically differ was chosen by predicting unseen quarters too.

### Does it matter how well they shoot?

**Not beyond what each player is worth alone.** Good shooters are valuable, but there is no sign they fit a shot creator
better than they fit anyone. Four questions, with rules and 2020-26 results committed (`fb34031`) before 2014-20 was
opened. None stood out on 2020-26, so there was nothing to confirm. Ratings are three-year averages of the seasons
*before*. Points per 100 possessions for one typical step in the rating, 95% ranges:

| Question | 2020-26 | 2014-20 | Both |
|---|---|---|---|
| Better three-point shooter beside a pure creator | +0.03 +/- 0.39 | -0.15 +/- 0.64 | 0.00 +/- 0.33 |
| Better finisher at the rim beside a pure creator | -0.28 +/- 0.24 | -0.18 +/- 0.34 | -0.23 +/- 0.20 |
| Two good three-point shooters | 0.00 +/- 0.09 | -0.04 +/- 0.13 | -0.02 +/- 0.07 |
| Better three-point shooting in one of two pure creators | -0.47 +/- 0.79 | +1.14 +/- 1.32 | -0.03 +/- 0.68 |

The finisher row leans slightly negative in both periods, but does not survive asking four questions at once, and is small.
Starting players from their playing time changes no conclusion (`run_ratings_beside_roles.py revise`).
Only accuracy is tested. How often somebody shoots threes is part of the roles. Files:
`models/ratings_beside_roles.py`, `run_ratings_beside_roles.py learn|test`, `reports/ratings_beside_roles_*.json`.

## How it works

1. **Rebuild every possession** with its ten players (`data/build_possessions.py`, `data/older_play_by_play.py`).
2. **Give every player a mix of four roles** from `../nba_player_archetypes`, based on playing style only. For 2014-20 the
   mix is estimated from counts recorded the same way in every season (`models/earlier_season_roles.py`).
3. **Work out what each player adds**, allowing for the other nine, home court, score and season. Small samples are
   pulled toward what is usual for that much playing time (`models/pair_synergy_model.py`, `models/role_overlap.py`).
4. **Ask what is left when two players share a role:** share in one player x share in the other
   (`models/role_overlap.py`).
5. **Test it on seasons nobody had looked at** (`models/role_overlap_test.py`), rule out other explanations
   (`models/role_overlap_checks.py`), look for the reason (`models/why_creators_overlap.py`) and add up whole duos
   (`models/current_ratings.py`).

| File in `reports/` | Contents |
|---|---|
| `full_findings_report.html` | everything on one page |
| `role_overlap_report.html` | the synergy finding, with the steps for any duo |
| `role_overlap_predictions.json`, `role_overlap_clean_test.json` | what was predicted, and what was found |
| `role_overlap_revised.json` | the overlaps again with a better starting point for every player |
| `role_overlap_guarding_collapsed.json` | the overlaps again with overlapping defensive measures collapsed |
| `role_overlap_checks.json`, `role_overlap_reasons.json` | other explanations; which shots and whose |
| `players_and_duos_report.html` | sortable lists: every player's archetype percentages, and the main duos |
| `duo_ratings.csv`, `duo_ratings_checks.json` | 2,675 duos with 100+ minutes together in 2025-26: minutes, both ratings, the combined rating with its margin, the difference and the predicted difference; how well they hold up. Both reports start from the 789 with 750+ minutes since 2020-21 |
| `player_ratings.csv` | the current rating of everybody who played in 2025-26 |
| `rating_window_check.json` | how far back a rating should look |

## Earlier versions

Kept for reference, no longer the headline. They asked too many questions of the same six seasons. **Where they
disagree with the findings above, trust the findings above:** in particular, the overlap of two spot-up shooters did
not pass the clean test. Reports: `archetype_synergy_report.html`, `rating_synergy_report.html`,
`two_player_synergy_report.html`.

### Earlier: 45 archetype combinations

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

### Earlier: does a better teammate change the fit?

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

### Earlier: hand-picked skills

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

### Earlier: method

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
python run_role_overlap.py learn    # about 2 minutes; each step needs ~6 GB RAM
python run_role_overlap.py test     # about 1 minute
python run_role_overlap.py revise   # about 3 minutes
python run_role_overlap.py why      # half a minute
python run_role_overlap.py duos     # about 2 minutes; needs role_overlap_revised.json
python output/role_overlap_report.py
python output/players_and_duos_report.py
python check_rating_window.py        # about 6 minutes; only to check how far back to look

# earlier versions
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
