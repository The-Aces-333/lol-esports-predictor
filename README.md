# Worlds 2026 Predictor (League of Legends)

Forecast of the League of Legends World Championship 2026 main event, updated as the Swiss Stage is played. A player-level Elo model with a strength offset per region and a margin-of-victory signal, trained on every pro game since 2014, feeds a Monte Carlo simulation of the Swiss Stage and the Bo5 knockouts.

The main output is a visual report, `output/index.html`: title odds with team logos, the Swiss Stage matchups and record distribution, region strength with its uncertainty, every team's line-up with player ratings, and how the model scores. It is a single self-contained file that is regenerated on every run.

![Probability of reaching each stage](output/progression_heatmap.png)

## How it works

1. **Data.** Oracle's Elixir match data, 2014 to 22 October 2026: about 103,000 games from every tracked league and international event. Each team gets a home region per year, which is the league it played most outside international events. Renamed leagues are merged into one region, for example NA LCS, LCS and LTA North.
2. **Ratings.** Every player has an Elo rating. A team's strength is the mean rating of the five players it fielded last, plus its region's offset.
   - A transfer or a substitute changes the team's strength on the day it happens. A player new to the data starts at the region mean.
   - Domestic games move only the ten player ratings.
   - Inter-region games also move the two region offsets, which is how the model learns that the LCK is stronger than the LCS.
   - **Margin of victory:** the update target blends the result with the gold lead at 15 minutes: `0.5 * result + 0.5 * sigmoid(gold_lead_15 / 1000)`. A stomp moves ratings more than a comeback, like goal difference in football.
   - **Individual credit:** on top of the shared team update, each player moves by `4 × (z − team mean of z)`, where z is their gold lead at 15 minutes over their lane opponent, scaled by role. Winning your lane while your team loses still earns you something. The team's mean rating moves exactly as before; only the split between teammates changes.
   - A blue-side bonus is included.
   - Every prediction is made before the game's result is known.
3. **Meta fit.** For every game, the model measures how well each line-up's champion pools fit the current meta. The meta is each champion's presence (picked or banned) in all pro games of the last 60 days. A player's pool is the champions of their last 30 games. The difference between the two line-ups enters the prediction next to the Elo difference, with a weight fitted on validation. Today the Swiss teams range from 25.8% (AL) to 29.8% (BLG) mean presence, worth about 9 rating points between the extremes.
4. **Tuning.** A grid search picks the player K, region K, yearly shrinkage, margin-of-victory weight and scale, and the individual-credit weight. The target is the mean log loss on 2018–2023 international and top-league domestic games. The calibration of the rating scale and the meta-fit weight are then fitted together, by logistic regression, on validation international games. The chosen settings are stored in `config.py`; `--tune` reruns the search.
5. **Region uncertainty.** A region offset is an estimate, and it moves a lot from one event to the next: about 64 rating points between consecutive Worlds and MSIs from 2016 to 2023. Each simulation run draws one error per region from that spread and applies it to all of the region's teams. Single-match probabilities shown are averaged over the same uncertainty.
6. **Series.** The single-game probability is taken on a neutral side, and games are assumed independent. That gives Bo1, Bo3 and Bo5 win probabilities.
7. **Simulation.** 20,000 runs of the main event:
   - **Swiss Stage:** the official Round 1 draw, then same-record pairings with no rematches. Matches that decide advancement or elimination are Bo3. Three wins advance and three losses eliminate.
   - **Knockouts:** each 3-0 team goes to its own half and faces a 3-2 team. The other quarterfinals are drawn while avoiding same-region pairs. Every knockout series is Bo5.

## During the tournament

Each run starts from the Swiss results known so far and simulates only what is left. Ratings are also updated with the Worlds games already played.

Swiss results come from two sources:

- **Oracle's Elixir data.** Download the newest 2026 CSV and the finished series are picked up on their own. Unfinished Bo3s are left out.
- **`tournaments/<name>/swiss_results.csv`**, filled in by hand: one `team_a,team_b,winner` row per series, using the short names. Use it when the data has not caught up yet. A row with an empty winner is a pairing that has been drawn but not played; the simulation keeps it instead of drawing at random. Only enter draws for the round being played. A row here overrides the data for the same pair.

Every result is checked before it is used: both teams must have the same record, there can be no rematch, and Round 1 must follow the draw. An illegal result stops the run with a message.

Once the quarterfinals are drawn, write them in `tournaments/<name>/playoff_results.csv`; until then the simulation draws them. Oracle's Elixir results are detected
automatically once the Swiss Stage is complete, just like Swiss results. The CSV links each
semifinal to its two quarterfinals and the final to its two semifinals. Its `winner` column is
optional and overrides Oracle's data if needed; otherwise, an unfinished series is predicted.
The report shows all three rounds, matchup probabilities when both teams are known, and actual
winners as data arrives.

To reproduce the pre-tournament forecast, ignoring later games and the hand-written file:

```bash
.venv/Scripts/python -m lol_predictor --as-of 2026-10-23
```

The knockout draw is always simulated, even once the Swiss Stage is over.

## Evaluation

Test set: every game from January 2024 to the eve of the Swiss Stage, never used for tuning. "International" means inter-region games at Worlds, MSI, First Stand and EWC.

Each step of the model was kept only if it improved the validation score. The table shows the test scores of every step, each with its own validation calibration:

| Model | International log loss | International accuracy | Domestic log loss | Domestic accuracy |
|---|---|---|---|---|
| Coin flip | 0.6931 | 44.7% | 0.6931 | 46.5% |
| Blue-side rate | 0.6875 | 55.3% | 0.6911 | 53.5% |
| Team Elo, no region offsets | 0.6795 | 56.0% | 0.6277 | 65.3% |
| Team Elo + region offsets | 0.6419 | 64.4% | 0.6279 | 65.3% |
| + margin of victory | 0.6387 | 64.6% | 0.6278 | 64.8% |
| + player ratings | 0.6338 | 64.4% | 0.6250 | 64.9% |
| + individual credit (lane gold at 15) | 0.6317 | 64.6% | 0.6270 | 64.7% |
| + meta fit (champion pools) | 0.6310 | 65.4% | 0.6272 | 64.9% |
| **+ region uncertainty (forecast model)** | **0.6295** | **65.4%** | **0.6272** | **64.9%** |

There are 618 international and 7,250 domestic test games. The full table, with Brier scores, is in `output/metrics.md`.

- **Region offsets** are what make the model work across regions. Without them Elo barely beats the blue-side rate on international games.
- **Margin of victory and player ratings** each add a small, consistent gain. Player ratings help most on domestic games, where line-up changes happen.
- **Individual credit** was picked because it improved validation on both international and domestic games. On test it helps international games and costs a little on domestic ones. It also makes player ratings mean something: the rating gap between two lane opponents predicts who wins the lane far better (rank correlation 0.18 against 0.15 on validation).
- **Meta fit** on its own predicts results (correlation 0.11), but Elo already captures most of it: a team that plays the meta wins games and its rating rises. Added to Elo, it gives a small gain on validation and on international test games.
- **Region uncertainty** lowers the confidence of inter-region predictions. That improved the test score and pulled Gen.G's title odds from about 50% to about 37%.

Tried and dropped, because they did not beat the simpler model on validation:
- giving recent games more weight: a decay of ratings with a half-life of 1 or 3 years, extra weight on playoff games, and a second fast Elo that only remembers the last 2–6 months. All of them predicted games slightly worse. Elo's own update already weights recent results; `half_life` stays in `config.py` for anyone who wants ratings to forget faster;
- a logistic stacking layer combining team and player Elo;
- LightGBM on rating differences;
- recent form, measured as the mean gold lead at 15 minutes over the last 10 games.

<img src="output/calibration.png" width="380" alt="Calibration on international test games">

The model is reasonably calibrated on international test games. The heaviest underdogs, those given under 30%, still win a little more often than predicted, so the most lopsided matchups remain slightly overconfident.

## Backtest on past Worlds

`python -m lol_predictor.backtest` freezes the model the day before each Worlds from 2019 to 2026 and scores every game and series of that Worlds: 883 games and 539 series. Calibration and the meta-fit weight are refitted each time with earlier games only. The Elo settings come from `config.py`, so 2019–2023 are not fully out of sample; 2024 to 2026 are.

- Accuracy: **63.4% of games and 68.3% of series**, predicting a whole tournament from the day before it starts.
- Log loss: 0.632 per game and 0.601 per series.
- Recalibrating on only the last one or two years before each Worlds did worse than calibrating since 2018.

| Worlds | Games | Accuracy | Log loss | Series | Accuracy | Log loss |
|---|---|---|---|---|---|---|
| 2019 | 120 | 70.0% | 0.590 | 87 | 71.3% | 0.544 |
| 2020 | 114 | 69.3% | 0.618 | 83 | 66.3% | 0.620 |
| 2021 | 121 | 62.0% | 0.668 | 87 | 66.7% | 0.629 |
| 2022 | 127 | 69.3% | 0.584 | 92 | 72.8% | 0.557 |
| 2023 | 113 | 54.9% | 0.702 | 53 | 60.4% | 0.707 |
| 2024 | 106 | 53.8% | 0.653 | 50 | 62.0% | 0.584 |
| 2025 | 84 | 69.0% | 0.599 | 41 | 80.5% | 0.526 |
| 2026 | 98 | 58.2% | 0.639 | 46 | 65.2% | 0.671 |

**Do underdogs win more than the model says?** A little. Grouping every prediction from the underdog's side:

| Underdog's predicted chance | Games | Predicted | Won | Series | Predicted | Won |
|---|---|---|---|---|---|---|
| 0–20% | 151 | 14.5% | 14.6% | 128 | 11.6% | 18.0% |
| 20–35% | 339 | 28.4% | 35.1% | 200 | 27.6% | 30.0% |
| 35–50% | 393 | 42.9% | 46.3% | 211 | 42.2% | 41.7% |

The gap is not stable from year to year. The factor that would have been ideal for each Worlds swings from 0.44 (2023, many upsets) to 1.49 (2019, favourites even stronger than predicted). A single correction fitted on the other years and applied to each left-out Worlds helped in 2021, 2023, 2024 and 2026 and hurt in 2019, 2020, 2022 and 2025. With 2025 it made the average slightly worse; with 2026 added it makes it slightly better (0.6315 to 0.6305 per game, 0.6046 to 0.6021 per series). The forecast still uses uncorrected probabilities: the gain is small and flips with one more year. The analysis is in `output/backtest_temper.csv`.

## Worlds 2026: how the forecast did

BLG won. Before the Swiss Stage the model gave them **20%**, third behind Gen.G (37%) and Hanwha Life (21%), about what bookmakers gave them.

- **Round 1 (Bo1) against the bookmakers:** the same 5 of 8 right and the same log loss (0.706 model, 0.707 bookmakers, margin removed). Both missed MKOI over BLG, KC over AL and CFO over TL.
- **Where the market was closer:** LYON. Starting 2-0, the model gave them 46% to leave the Swiss and another model 78%; they reached the quarterfinals. T1 too: the market rated them far above the model (about 20% against 7% for the title) and they reached the semifinals.
- **Where the model was closer:** Anyone's Legend. The market gave them about 10% for the title, the model 1.4%; they went 0-3.
- **As a whole tournament,** 2026 was a below-average year for the model: 58% of games and 65% of series, with more upsets than usual (ideal factor 0.70).

Things changed during the tournament: player ratings now shrink 25% a year towards their league mean (`revert` in `config.py`), after TheShy, Rookie and 369 were rated on their old peaks; and a line-up override in `tournaments/worlds_2026/tournament.json` handled 369 subbing for ZUIAN.

## Run it

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # macOS/Linux: .venv/bin/pip
.venv/Scripts/python -m lol_predictor              # ~15 s; --sims, --seed, --refresh, --tune, --as-of
.venv/Scripts/python -m pytest
```

Team logos are downloaded from Leaguepedia on the first run into `assets/logos/`. They are the teams' trademarks and are kept out of git; without them the report shows team initials. For the same reason `output/index.html`, which embeds them, is not committed: run the predictor to generate it.

The data is not in the repository. Download the yearly CSVs from [Oracle's Elixir](https://oracleselixir.com/tools/downloads) into `lol_predictor/data/`. Download suffixes such as `(3)` in a filename are supported. The first run builds a cache, which is rebuilt automatically when a CSV is newer than the cache.

Outputs go to `output/`:

| File | Contents |
|---|---|
| `index.html` | the visual report (data and logos inlined) |
| `probabilities.csv` | per team: advance, semifinal, final, champion, and the chance of each Swiss record |
| `standings.csv` | current Swiss record of each team |
| `ratings.csv` | line-up rating, region offset, total strength and meta fit |
| `players.csv` | each team's last line-up with player ratings |
| `round1.csv` | Round 1 win probabilities |
| `metrics.md` / `metrics.json` | evaluation table and chosen parameters |
| `progression_heatmap.png` / `calibration.png` | charts |

## Next tournament

Everything specific to one event lives in `tournaments/<name>/`. To forecast another one with the same format (16-team Swiss Stage, then an 8-team Bo5 bracket):

1. Copy `tournaments/_template/` to a new folder, for example `tournaments/worlds_2027/`.
2. Fill in `tournament.json`:
   - `name` for titles, `league` with the event's Oracle's Elixir league code (`WLDs` for Worlds) and `start` with the first day of the Swiss Stage.
   - The 16 `teams`: short name, full name, region, Oracle's Elixir team id (`teamid` column of the CSV) and Leaguepedia logo file (`<Team>logo square.png`).
   - The `round1` pairings once they are drawn.
   - `lineup_overrides` only if a team plays someone the data has not seen with them yet, e.g. `{"TES": {"top": ["369", -20]}}`, where the number rates the newcomer relative to the player he replaces.
3. Download the latest Oracle's Elixir CSV into `lol_predictor/data/` and run:

```bash
.venv/Scripts/python -m lol_predictor --tournament worlds_2027
```

To make it the default, change `ACTIVE_TOURNAMENT` in `config.py`. Add the year to `YEARS` in `backtest.py` once the event is over. Events with another format (MSI's double elimination, First Stand's groups) need their own simulation and are not supported yet: the tournament file says `"format": "swiss16_ko8"` and any other value stops the run.

## Project structure

```
lol_predictor/
  config.py     loads the tournament; region aliases, split dates, model settings
  data.py       Oracle's Elixir CSVs to one row per game (line-ups, gold at 15), home regions
  results.py    Swiss series played so far (data + swiss_results.csv), checks, standings
  knockouts.py  knockout bracket from playoff_results.csv, with checks
  ratings.py    team or player Elo with region offsets and margin of victory
  meta.py       meta fit of each line-up's champion pools, game by game
  backtest.py   past Worlds scored with the model frozen the day before each one
  model.py      grid search, calibration, region drift, series probabilities
  evaluate.py   log loss, Brier, accuracy
  simulate.py   Swiss Stage and knockout Monte Carlo
  report.py     heatmap, calibration plot, CSVs, metrics table
  web.py        builds output/index.html from web_template.html
  logos.py      downloads team logos from Leaguepedia into assets/logos/
  pipeline.py   end-to-end run
tests/          leakage, region offsets, player Elo, margin of victory, series maths, Swiss
tournaments/
  worlds_2026/  tournament.json (teams, draw, line-up changes), swiss_results.csv, playoff_results.csv
  _template/    empty copy to start the next tournament
```

## Limitations

- Champions enter only through meta fit. Drafts, counter-picks and how well a player plays each champion are not modelled.
- A player's rating carries over when they move region, but it was earned relative to their old region.
- Player ratings sum a whole career. Individual credit is measured by gold at 15 minutes, which rewards strong laners more than players whose value shows later in the game. Read them as each player's contribution to the team model, not as a ranking of the best players.
- A few players appear under two ids in the data, which splits their history.
- One offset per region: a league's weaker international representatives pull down its strong ones, and the other way round.
- Games within a series are treated as independent, and side selection is ignored in series.
- The knockout draw follows the main rules of recent Worlds, not Riot's exact procedure.
- The test period was looked at while the model was being built. Every setting was chosen on validation, but the test scores were visible while choosing which ideas to try, so they may be slightly optimistic.

## Data

League of Legends esports match data by Tim Sevenhuysen, [Oracle's Elixir](https://oracleselixir.com), snapshot from 22 October 2026. Swiss Stage teams and the Round 1 draw come from public reports of the draw ([Insider Gaming](https://insider-gaming.com/worlds-2026-swiss-stage-draw-confirmed/)).
