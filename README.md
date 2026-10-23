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
- **`swiss_results.csv`**, filled in by hand: one `team_a,team_b,winner` row per series, using the short names. Use it when the data has not caught up yet. A row with an empty winner is a pairing that has been drawn but not played; the simulation keeps it instead of drawing at random. Only enter draws for the round being played. A row here overrides the data for the same pair.

Every result is checked before it is used: both teams must have the same record, there can be no rematch, and Round 1 must follow the draw. An illegal result stops the run with a message.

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

`python -m lol_predictor.backtest` freezes the model the day before each Worlds from 2019 to 2025 and scores every game and series of that Worlds: 785 games and 493 series. Calibration and the meta-fit weight are refitted each time with earlier games only. The Elo settings come from `config.py`, so 2019–2023 are not fully out of sample; 2024 and 2025 are.

- Accuracy: **64.7% of games and 68.4% of series**, predicting a whole tournament from the day before it starts.
- Log loss: 0.631 per game and 0.595 per series.
- Recalibrating on only the last one or two years before each Worlds did worse than calibrating since 2018.

**Do underdogs win more than the model says?** A little. Grouping every prediction from the underdog's side:

| Underdog's predicted chance | Games | Predicted | Won | Series | Predicted | Won |
|---|---|---|---|---|---|---|
| 0–20% | 124 | 14.2% | 15.3% | 111 | 12.0% | 12.6% |
| 20–35% | 306 | 28.4% | 34.0% | 187 | 27.7% | 30.5% |
| 35–50% | 355 | 42.5% | 43.4% | 195 | 41.9% | 43.6% |

The gap is not stable from year to year, though. The factor that would have been ideal for each Worlds swings from 0.41 (2023, many upsets) to 1.53 (2019, favourites even stronger than predicted). A single correction fitted on the other years and applied to each left-out Worlds made the scores slightly worse on average: 0.6312 to 0.6320 per game and 0.5974 to 0.5996 per series. It helped in 2021, 2023 and 2024 and hurt in 2019, 2020, 2022 and 2025. The forecast therefore keeps the uncorrected probabilities. The analysis is in `output/backtest_temper.csv`.

## Run it

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # macOS/Linux: .venv/bin/pip
.venv/Scripts/python -m lol_predictor              # ~15 s; --sims, --seed, --refresh, --tune, --as-of
.venv/Scripts/python -m pytest
```

Team logos are downloaded from Leaguepedia on the first run into `assets/logos/`. They are the teams' trademarks and are kept out of git; without them the report shows team initials. For the same reason `output/index.html`, which embeds them, is not committed: run the predictor to generate it.

The data is not in the repository. Download the yearly CSVs from [Oracle's Elixir](https://oracleselixir.com/tools/downloads) into `lol_predictor/data/`. The first run builds a cache (`games_v3.pkl`), which is rebuilt automatically when a CSV is newer than the cache.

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

## Project structure

```
lol_predictor/
  config.py     Swiss teams and Round 1 draw, region aliases, split dates, model settings
  data.py       Oracle's Elixir CSVs to one row per game (line-ups, gold at 15), home regions
  results.py    Swiss series played so far (data + swiss_results.csv), checks, standings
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
swiss_results.csv  hand-entered Swiss results and draws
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
