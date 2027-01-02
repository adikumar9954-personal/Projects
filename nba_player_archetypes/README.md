# NBA player archetypes

Finds what kinds of NBA players exist, without being told, and describes every player-season
from 2020-21 to 2025-26 as a blend of those kinds. It compares playing style only, as rates and
shares: starting status and season totals are kept out. Open `reports/player_archetypes_report.html` first.
For these findings together with the synergy results, open `../nba_synergy/reports/full_findings_report.html`.

## Findings

- **Nine archetypes.** They hold up when the distance is relearned from other players (worst match
  0.97 in six tries), when a season is left out (0.985), and when cell sizes and thresholds change (0.97).
- **Nine is still a judgement call.** The rule picks it in 52% of bootstrap reruns, seven and ten in
  about 24% each; the bar for a clear winner was 80%.
- **Style is very identifiable.** For players not used in learning, odd-numbered games match the same
  player's even-numbered games 93% of the time, against 0.3% by chance and 7% on shuffled data.
- **Players form a continuum with recognisable corners, not separate groups.** 48% have no archetype
  above 50%, and a smooth cloud without corners is described almost as well (77% against 78%).
- **Starting barely matters now.** A player's starts and bench games share 78% of the blend, against
  83% for a random split of the same games (1,000 player-seasons).

| Archetype | Typical players |
|---|---|
| Spot-up three-point shooter | Doug McDermott, Joe Harris, Sam Hauser |
| Corner shooter who defends scorers | Isaac Okoro, Derrick Jones Jr., Herbert Jones |
| Guard who defends playmakers | Eric Bledsoe, Dennis Schröder, Davion Mitchell |
| Lob-dunking big man | Daniel Gafford, Rudy Gobert, Walker Kessler |
| Pull-up shooting lead guard | Donovan Mitchell, Damian Lillard, Tyrese Maxey |
| Mid-range shot creator | Brandon Ingram, Kevin Durant, Kawhi Leonard |
| Three-point shooting big man | Brook Lopez, Myles Turner, Mike Muscala |
| Driving forward who draws fouls | Zion Williamson, Jaime Jaquez Jr., Pascal Siakam |
| Hook- and jump-shooting big man | Nikola Jokić, Alperen Sengun, Nikola Vučević |

## What separates the nine

`python export_archetype_profiles.py`, `python check_guarding_overlap.py` (about 4 minutes), then `python
output/archetype_profiles_report.py`. **To read about the archetypes
themselves, open `reports/archetype_profiles_report.html`.**

- **Shots and whom players guard make up most of the distance.** Defense gets 48% as used, but it is described by 19
  measures that largely repeat each other. Collapsed into three, it gets 13%; correcting for overlap in every measure
  gives 26% to 30%.
- **The nine do not depend on that.** With the 19 collapsed, every archetype comes back (matches 0.89 to 0.99) and players
  keep 86% of their mix, although the largest archetype changes for 16% of player-seasons. The first four groups are the
  same either way; the order of the later splits is not.
- **As used, they form a family tree.** Asked for 2, 3, ... 9 archetypes, the method cuts exactly one group in two each time: big
  men from everyone else, then shot creators, then spot-up shooters from perimeter defenders, and so on.
- **Closest:** the two perimeter defenders (0.77 of a typical distance). **Furthest:** guard who defends playmakers and
  lob-dunking big man (2.22).
- **Not all nine are equally firm.** The driving forward who draws fouls is an ingredient more than a type: only 3
  players are ever mostly that, chiefly Zion Williamson. Without defensive data the lines between the spot-up shooter,
  corner shooter and guard who defends playmakers move (0.72 to 0.78).

## Four broad roles

Nine archetypes describe a player well but give 45 kinds of duo, too many for questions about pairs. `python
export_broad_roles.py` runs the same method on the same distances with fewer archetypes. Nothing is grouped by hand, and
the nine archetypes are unchanged.

**The number follows a rule that looks only at style:** the most roles that all come back at least 0.95 alike when the
players and the distance are redrawn. Four do (worst match 0.997); five fall to 0.75.

| Role | Average share of a player | Mostly made of | Typical players |
|---|---|---|---|
| Shot creator | 22% | Pull-up shooting lead guard, mid-range shot creator | Donovan Mitchell, Jalen Brunson, Jamal Murray |
| Spot-up shooter | 26% | Spot-up three-point shooter | Sam Hauser, Joe Harris, Max Strus |
| Perimeter defender | 26% | Guard who defends playmakers, corner shooter who defends scorers | Isaac Okoro, Alex Caruso, Cason Wallace |
| Big man | 26% | All three kinds of big man | Daniel Gafford, Onyeka Okongwu, Mark Williams |

- Players are still blends: Giannis Antetokounmpo is 51% big man and 49% shot creator in 2023-24. 75% of players have one
  role above half.
- About 5% of a player's mix typically moves when his games are redrawn.
- **The price is detail:** four roles describe less than nine and cannot tell a lob-dunking big man from a shooting one.

## Results ratings beside the blend

The archetype says what a player did in a season. `reports/player_results_ratings.csv` says how well they do it, in
makes per 100 attempts above an average player on the same shots (season, shot type, distance; on defence, the
shooters' own usual percentage). Plus is always good. Archetypes never see these ratings.

**Ratings are three-year rolling averages:** the season named and the two before it, every attempt counting
equally. Blends stay by season. The data starts in 2020-21, so the first two seasons cover fewer years
(`seasons_covered`).

Each is then pulled toward average by how much of it is luck, learned from how well odd games agree with even games.
"Explained" is the share of next season's differences accounted for; below 0 is worse than calling everyone average.

| Rating | Half believed at | Explained, raw 3 years | Explained, 1-year rating | Explained, 3-year rating | Carries over: same team | Changed team |
|---|---|---|---|---|---|---|
| Free throws | 29 attempts | 45% | 57% | 62% | 0.95 +/- 0.02 | 0.95 +/- 0.04 |
| Finishing at the rim | 108 attempts | 0% | 28% | 32% | 0.94 +/- 0.04 | 0.69 +/- 0.06 |
| Other two-point shooting | 114 attempts | -10% | 24% | 30% | 0.93 +/- 0.04 | 0.86 +/- 0.06 |
| Three-point shooting | 213 attempts | -34% | 13% | 17% | 0.80 +/- 0.05 | 0.91 +/- 0.07 |
| Defending two-point shots | 333 attempts | -9% | 23% | 26% | 0.94 +/- 0.04 | 0.79 +/- 0.08 |

- **Rim finishing partly belongs to the team:** it carries over less when a player moves.
- **Many players still cannot be told apart from average:** with enough attempts, 20% to 42% of ratings are clearly
  different.
- **The blend already explains part of them:** 16% to 54%, least at the rim.
- The 95% ranges hold 94% to 96% of even-game and 92% to 93% of next-season results, and
  90% to 93% after a player's results changed most: three years react slowly to real change.
- With makes shuffled, ratings collapse to 0.2 points or less.
- **Left out:** defending threes. It explains 0.7% of next season.
- How closely a shot was guarded is not known, and there is deliberately no overall score.

## Version with makes and misses

`python run.py --include-results` repeats everything with results added: every shot and free throw split
into made and missed, own shots blocked, rebounds of one's own miss, and how opponents shoot when guarded,
relative to those shooters' usual. Reports are in `reports/style_and_results/`.

- **It finds the same nine archetypes** (blend correlations 0.94 to 1.00 with the style-only ones), so they
  keep their names. The blend changes by 9% on average. The rule picks nine in 77% of reruns.
- **Accuracy hardly affects who is close to whom.** Players differ far more, and more repeatably, in which
  shots they take. Only free-throw accuracy clearly beats a control with shuffled makes.
- **Example:** among players at least half "spot-up three-point shooter", the best and worst quarters shot
  44% and 33% on threes in odd games but 40% and 37% in even games, and get nearly the same blend.
- **Guarding results mostly follow the player.** Opponents' two-point accuracy correlates 0.49 from one
  season to the next for players who stayed and 0.42 for players who changed teams. Opponents' threes are
  nearly all luck.
- **Stable, with one weak spot.** Relearning the distance gives a worst match of 0.98 in six tries, and the
  other changes tested stay at 0.98 or above. Without any defensive assignments it falls to 0.32 (0.68 for style only).
- It uses 2,407 player-seasons rather than 2,683, because reliable profiles need 1,508 possessions, not 807.
- **Recommendation:** keep the style-only nine. To tell good from poor players of one kind, rate results
  separately beside the blend.

## Method

1. **Events become words** (`data/event_vocabulary.py`). Raw fields are crossed mechanically; combinations
   rarer than 400 a season fall back to their parent. With assisted shares and guarding features this
   gives 308 measures, all rates or shares.
2. **Defence** uses whom a player guards, relative to the opponents on the floor at the same time.
3. **Seasons** are centred separately.
4. **The distance is learned** (`models/learned_distance.py`) from odd/even-game differences on half the
   players, chosen among 15 candidates on a quarter, and confirmed on the last quarter.
5. **Kernel archetypal analysis** (`models/archetypal_analysis.py`) receives only the distance matrix.
   It is fitted on player-seasons with at least 807 offensive plus defensive possessions, the point where
   season reliability reaches 0.80. Everyone else is placed afterwards from their distances.
6. **The number of archetypes** follows the rule in `config.py`, using 24 resamples of players.
7. **Names** were written last, from the evidence, and feed nothing.

## What changed

The first version found eight archetypes that partly reflected who starts and how much. Changes made
because of that, before the new archetypes were seen:

- Jump balls are left out. Opening tip-offs mark the starting big man, and removing them reorganised the eight.
- The number of opponents guarded and the specialisation of assignments are left out; both depend on minutes.
- Defenders are compared with the opponents on the floor, not with everyone the other team used, because
  starters mostly face starters.
- The pull toward the league average is a quarter of what it was. It made low-minute players look alike.
- Each resample now relearns the distance, so the rule for the number of archetypes sees that instability.

Similarity in playing time between neighbours fell from 0.74 to 0.62, and self-identification from 97% to 93%.

## Where the data differed from expectations

- In the matchup files `person_id` is the **offensive** player and `matchups_person_id` the
  **defender**. Attempts and blocks from play-by-play confirm it in every season.
- `switches_on` and `matchup_potential_assists` are zero in all six seasons. Switching therefore cannot
  be measured. Passing volume is instead the share of teammates' made shots a player assisted,
  with teammates' makes on the floor estimated from his share of possessions.

## Keeping results out

Left out entirely: shot results, points, percentages, the defensive-goaltending tag, free throws and
free-throw counts, being blocked, and rebounds of one's own miss. A shot word is merged into its parent
when its make rate differs by more than 10 points from what shot type and distance predict. Merged
words include cutting, tip and finger-roll layups and bank shots; some may be merged because those
shots are easier or harder, not because the label leaks. Keeping them all changes almost nothing (blend
correlation above 0.99). The full list is in `reports/validation_checks.json`.

A small link remains. Changes in a player's own shooting luck can be predicted from changes in his
profile with correlation 0.04, and teammates' luck with 0.09.

## Limits

- Removing all defensive assignments lowers the worst match to 0.68 and the average to 0.84.
- Similar players still have similar playing time (correlation 0.62), partly real and partly possible bias.
  Cutting heavy-minute players to about 1,200 possessions keeps 83% of the blend and adds about 5 points
  of "spot-up three-point shooter".
- Teammates are neighbours 1.38 times as often as chance in home games and 0.99 times in road games,
  a small scorekeeper effect that is not corrected.
- Passes that led to misses, screens, off-ball movement and defensive schemes are not in the data.
- Left and right sides of the court are mirrored, so handedness is ignored.
- `data/cache/` is not in the repository. Copy the `cdnnba_*` and `matchups_*` archives for 2020 to 2025
  from github.com/shufinskiy/nba_data (`datasets/`), then run
  `python ../nba_synergy/data/export_archetype_inputs.py` for possessions, starters and shared floor time.

## Run

    pip install -r requirements.txt
    python run.py                      # about 50 minutes on 4 cores
    python run.py --include-results    # with makes and misses; needs the run above first
    python run.py --stages reports     # rewrite reports from saved stages
    python export_broad_roles.py       # the four broad roles, from saved stages
    python -m pytest

Stages are saved in `intermediate/` (safe to delete; change it with `--work-directory`). Event
definitions and every setting are in `config.py`.

| File in `reports/` | Contents |
|---|---|
| `player_archetype_blends.csv` | one row per player-season; `blend_uncertainty` is the share of the blend that typically changes when games are redrawn |
| `archetype_descriptions.csv` | evidence and closest players |
| `player_broad_roles.csv`, `broad_role_descriptions.csv` | the four broad roles, in the same layout |
| `player_broad_roles_guarding_collapsed.csv` | the four roles with the 19 guarding measures collapsed into three (`export_roles_with_guarding_collapsed.py`); only a check |
| `nearest_players.csv` | ten closest other players, each at his closest season |
| `player_results_ratings.csv` | five three-year ratings per player-season, each with its likely range and attempts |
| `player_results_by_season.csv` | single-season attempts and makes above expected behind the ratings |
| `results_ratings_checks.json` | tests of the ratings |
| `validation_checks.json` | every test |
| `player_archetypes_report.html` | the readable report |
