"""Walk-forward backtest: every forecast uses only earlier gameweeks."""
import argparse
import json

import numpy as np
import pandas as pd

import data
from config import HORIZON, OUTPUT_DIR, SEASON
from features import build_training_table
from player_model import PlayerModel
from team_model import walk_forward

REFIT_EVERY = 4
HORIZONS = tuple(range(1, HORIZON + 1))


def add_team_goals(table, team_forecasts):
    """Attach pre-gameweek expected goals for and against to each player row."""
    key = ["horizon", "season", "gw", "team", "opponent"]
    goals = team_forecasts.set_index(key)["expected_goals"]
    own = pd.MultiIndex.from_frame(table[key])
    other = pd.MultiIndex.from_frame(table[["horizon", "season", "gw", "opponent", "team"]])
    return table.assign(team_goals=goals.reindex(own).to_numpy(),
                        opponent_goals=goals.reindex(other).to_numpy())


def prepare():
    history = data.history()
    table, tracker = build_training_table(history, HORIZONS)
    # Club forecasts use the same information cut-off as the player features.
    forecasts = walk_forward(data.fixtures().dropna(subset=["home_goals"]),
                             data.team_xg(history), int(table["season"].min()), horizons=HORIZONS)
    table = add_team_goals(table, forecasts).dropna(subset=["team_goals", "opponent_goals"])
    return history, table, tracker


def run(table, seasons, refit_every=REFIT_EVERY, horizon=1, **settings):
    targets = table[(table["horizon"] == horizon) & table["season"].isin(seasons)]
    if targets.empty:
        raise ValueError("No gameweeks to test for that season.")
    model, out = None, []
    for n, (week, rows) in enumerate(targets.groupby("asof")):
        if n % refit_every == 0:
            model = PlayerModel(**settings).fit(table[table["target_week"] < week])
        out.append(pd.concat([rows, model.predict(rows)], axis=1))
    return pd.concat(out)


def by_gameweek(forecasts):
    """Add up both matches of a double gameweek."""
    total = {c: "sum" for c in ["xp", "total_points", "minutes"]}
    first = {c: "first" for c in ["pos", "team", "price", "last5_points", "fpl_forecast",
                                  "web_name", "min_last3", "chance"]}
    week = forecasts.groupby(["season", "gw", "code"]).agg({**total, **first}).reset_index()
    doubles = forecasts.groupby(["season", "gw", "code"]).size().to_numpy()
    week["last5_points"] *= doubles
    return week


def score(week, columns=("xp", "last5_points", "fpl_forecast")):
    """Compare methods on identical rows."""
    week = week.dropna(subset=["fpl_forecast"])
    regular = week[week["min_last3"].fillna(0) >= 30]
    result = {}
    for name in columns:
        ranks = regular.groupby(["season", "gw"])[[name, "total_points"]].apply(
            lambda g: g.corr(method="spearman").iloc[0, 1])
        top = week.sort_values(name, ascending=False).groupby(["season", "gw"]).head(20)
        error = regular[name] - regular["total_points"]
        result[name] = {
            "rmse_all": float(np.sqrt(((week[name] - week["total_points"]) ** 2).mean())),
            "rmse_regulars": float(np.sqrt((error ** 2).mean())),
            "mae_regulars": float(error.abs().mean()),
            "rank_correlation": float(ranks.mean()),
            "top20_average_points": float(top["total_points"].mean()),
            "average_forecast": float(regular[name].mean()),
            "average_actual": float(regular["total_points"].mean()),
        }
    return pd.DataFrame(result).T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=SEASON)
    season = parser.parse_args().season
    _, table, _ = prepare()
    week = by_gameweek(run(table, [season]))
    result = score(week)
    print(result.round(3).to_string())
    OUTPUT_DIR.mkdir(exist_ok=True)
    week.to_csv(OUTPUT_DIR / f"backtest_{season}.csv", index=False)
    (OUTPUT_DIR / f"backtest_{season}.json").write_text(
        json.dumps(result.round(4).to_dict(orient="index"), indent=2))


if __name__ == "__main__":
    main()
