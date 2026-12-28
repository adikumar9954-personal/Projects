# NBA player archetypes

> **Being recalculated.** The code now ignores starting status and uses rates only: no jump balls, no
> counts of opponents guarded, defenders compared with the opponents on the floor, and a lighter pull
> toward the average. The findings below and everything in `reports/` still describe the earlier version.

Finds what kinds of NBA players exist, without being told, and describes every player-season
from 2020-21 to 2025-26 as a blend of those kinds. Open `reports/player_archetypes_report.html` first.

## Findings

- **Playing style is very identifiable.** For players not used in learning, odd-numbered games
  match the same player's even-numbered games 97% of the time, against 0.3% by chance and 10%
  on shuffled data.
- **Players form a continuum with recognisable corners, not separate groups.** 43% have no archetype
  above 50%, and a smooth cloud without corners is described almost as well (69% against 71%).
- **The rule picks eight archetypes, but not clearly.** It picks eight in 72% of bootstrap reruns and
  nine in 28%; the bar for a clear winner was 80%.
- **Eight is more fragile than the rule could see.** Relearning the distance from other random halves of
  the players reorganised the eight in 1 of 6 tries (worst matched correlation 0.14). Nine held in
  all six (worst 0.97). Nine adds slashing forwards such as Tari Eason and Jaime Jaquez Jr.

| Archetype | Typical players |
|---|---|
| Corner shooter who defends scorers | Herbert Jones, Jaden McDaniels, Isaac Okoro |
| Spot-up three-point shooter | Duncan Robinson, Sam Hauser, Joe Harris |
| Pull-up shooting lead guard | Donovan Mitchell, Damian Lillard, Tyrese Maxey |
| Guard who defends playmakers | Davion Mitchell, Tre Jones, Jose Alvarado |
| Mid-range shot creator | Brandon Ingram, Kevin Durant, Kawhi Leonard |
| Offensive-rebounding big man (least dependable) | Alex Len, Day'Ron Sharpe, Andre Drummond |
| Lob-dunking big man | Rudy Gobert, Daniel Gafford, Walker Kessler |
| Hook- and jump-shooting big man | Nikola Vučević, Jonas Valančiūnas, Karl-Anthony Towns |

## Method

1. **Events become words** (`data/event_vocabulary.py`). Raw fields are crossed mechanically; combinations
   rarer than 400 a season fall back to their parent. This gives 286 words, plus assisted shares and
   guarding features: 312 measures.
2. **Defence** uses whom a player guards, relative to everyone his team had to guard in that game.
3. **Seasons** are centred separately.
4. **The distance is learned** (`models/learned_distance.py`) from odd/even-game differences on half the
   players, chosen among 15 candidates on a quarter, and confirmed on the last quarter.
5. **Kernel archetypal analysis** (`models/archetypal_analysis.py`) receives only the distance matrix.
   It is fitted on player-seasons above 1,044 offensive plus defensive possessions, the point where
   season reliability reaches 0.80. Everyone else is placed afterwards from their distances.
6. **The number of archetypes** follows the rule in `config.py`, using 24 resamples of players.
7. **Names** were written last, from the evidence, and feed nothing.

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
correlation 0.999). The full list is in `reports/validation_checks.json`.

A small link remains. Changes in a player's own shooting luck can be predicted from changes in his
profile with correlation 0.06, and his teammates' luck with 0.12.

## Limits

- Removing opening tip-offs reorganises the eight (worst matched correlation 0.02). Tip-offs mostly
  mark which big man starts, yet carry about 7% of the distance between players. Nine archetypes do not
  fix this (worst 0.17).
- Whom a player guards carries about a third of the distance, so it shapes the archetypes heavily.
- Removing all defensive assignments lowers the worst match to 0.70.
- Similar players have similar playing time (correlation 0.74), partly real and partly possible bias.
  Cutting heavy-minute players to about 1,200 possessions keeps 84% of the blend.
- Teammates are neighbours 1.48 times as often as chance in home games and 1.07 times in road games,
  a small scorekeeper effect that is not corrected.
- Passes that led to misses, screens, off-ball movement and defensive schemes are not in the data.
- Left and right sides of the court are mirrored, so handedness is ignored.
- Possessions are offensive plus defensive throughout.

## Changes after first results

No feature, distance, threshold or number was changed after players were seen. Added afterwards:
the variants without tip-offs or guarding features, the relearned-distance check, the small-sample and
playing-time checks, and the adjustment for shot type and distance in the shooting-luck test.

## Run

    pip install -r requirements.txt
    python run.py                      # about 50 minutes on 4 cores
    python run.py --stages reports     # rewrite reports from saved stages
    python -m pytest

Stages are saved in `intermediate/` (safe to delete; change it with `--work-directory`). Event
definitions and every setting are in `config.py`.

| File in `reports/` | Contents |
|---|---|
| `player_archetype_blends.csv` | one row per player-season; `blend_uncertainty` is the share of the blend that typically changes when games are redrawn |
| `archetype_descriptions.csv` | evidence and closest players |
| `nearest_players.csv` | ten closest other players, each at his closest season |
| `validation_checks.json` | every test |
| `player_archetypes_report.html` | the readable report |
