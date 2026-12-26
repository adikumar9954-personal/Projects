# NBA Two-Player Synergy

Do certain *types* of players make each other better or worse, beyond how good
they are individually? Built on 1.43 million possessions, 2020-21 to 2025-26.

**Start here:** `reports/two_player_synergy_report.html`

## Findings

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
python -m pytest tests
python check_current_season.py   # adds new 2026-27 games; slow server, first run ~45 min
```
