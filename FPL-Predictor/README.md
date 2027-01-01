# FPL predictor

Forecasts Fantasy Premier League points for every player over the next six gameweeks, then uses
the forecasts to rate a squad, plan transfers and build Wildcard or Free Hit teams.

## Run it

Python 3.12 or 3.13, from the repository root:

```bash
python -m pip install -r FPL-Predictor/requirements.txt
python FPL-Predictor/predict.py                     # download data and forecast (about a minute)
python -m streamlit run FPL-Predictor/app.py
```

## Automatic updates

`.github/workflows/fpl-forecasts.yml` checks for new source data every hour and runs `predict.py`
when there is some, usually two or three times a day. It also remeasures accuracy when a gameweek finishes. Results go to
the `fpl-data` branch, which holds one commit that is replaced each time, so `main` stays clean.

The app checks for newer forecasts when it opens or is used, at most every 15 minutes. To update
at any other time, run the workflow from the Actions tab, or run `predict.py` on your computer.
A fork needs its own address in `FORECAST_URL` in `config.py`.

| Command | Purpose |
| --- | --- |
| `python backtest.py --season 2026` | Measure accuracy on past gameweeks (about 3 minutes); fills the Accuracy tab |
| `python simulate_season.py --season 2026` | Play a season with the model making every decision |
| `python -m unittest discover -s FPL-Predictor` | Tests; no downloads needed |

## How it works

1. **`data.py`** downloads player history and pre-deadline injury news.
2. **`team_model.py`** estimates goals for each club in each fixture: a time-weighted Poisson
   regression on 70% xG and 30% goals, with extra terms for home advantage and promoted clubs.
3. **`features.py`** builds what was known about each player before each deadline.
4. **`player_model.py`** predicts minutes with gradient boosting, shares out the club's goals and
   assists by xG and xA, and adds clean sheets, saves, defensive contributions, bonus and cards.
5. **`optimizer.py`** picks squads and transfers with integer programming: budget, positions,
   three per club, banked transfers and the four-point hit.
6. **`fpl_api.py`** imports a squad from an FPL team ID.

The club model is separate from `PL-Predictor`. On 330 matches from 2025/26 the two were equally
accurate (clean-sheet log loss 0.528 here, 0.527 there; Bet365 0.521), but this one also covers the
opening weeks and fixtures any distance ahead.

## Accuracy

One gameweek ahead, each forecast using only earlier data. Error covers players averaging 30+
minutes over their last three gameweeks.

| | Error (RMSE) | Rank correlation | Points per top-20 pick |
| --- | ---: | ---: | ---: |
| **2026/27, GW2-16** (not used for development) | | | |
| This model | **2.89** | **0.42** | **4.86** |
| FPL's own forecast | 3.27 | 0.33 | 4.02 |
| Average of last five | 3.21 | 0.25 | 3.98 |
| **2025/26, GW2-38** (used for development) | | | |
| This model | **2.91** | **0.42** | **4.74** |
| FPL's own forecast | 3.29 | 0.31 | 4.21 |
| Average of last five | 3.28 | 0.20 | 3.89 |

Playing whole seasons automatically, with no chips:

| | 2025/26 | 2026/27 to GW16 |
| --- | ---: | ---: |
| This model | 2,000 | 869 |
| Average manager (may use chips) | 1,895 | 858 |
| Same optimiser on last-five averages | 1,737 | 755 |

One season is a small sample, and a single gameweek is mostly luck.

## Limitations

- News between the last data update and the deadline is missed. Check line-ups yourself.
- Penalty takers are not modelled separately; penalties count through past xG.
- Cup and European rotation is not modelled.
- Later weeks are less reliable: rank correlation falls from 0.42 to about 0.27 six weeks ahead.
- FPL publishes squads only as of the last deadline, so edit in any transfers made since.
- Chip values are shown, but the planner does not schedule chips.

## New season

Update `SEASON`, `PAST_SEASONS`, `CORE_SEASONS` and any changed scoring rules in `config.py`.
Forecasts begin after gameweek 1.

## Data

[vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) for past
seasons and [olbauday/FPL-Core-Insights](https://github.com/olbauday/FPL-Core-Insights) for the
current one. Downloads and forecasts are not committed. Not affiliated with the Premier League.
