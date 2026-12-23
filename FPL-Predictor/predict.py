"""Forecast every player for the next gameweeks and save the results."""
import argparse
import json

import pandas as pd

import data
from backtest import HORIZONS, add_team_goals
from config import HORIZON, OUTPUT_DIR, SEASON, season_name
from features import build_training_table
from player_model import COMPONENTS, PlayerModel
from team_model import TeamModel, promoted_clubs, results_long, walk_forward
from updates import checksum

PREDICTIONS = OUTPUT_DIR / "predictions.csv"
META = OUTPUT_DIR / "predictions.json"


class NothingToForecast(ValueError):
    """Before gameweek 1 has finished, or after the season."""


def upcoming_rows(schedule, next_gw):
    """One row per current player per fixture for the forecast window."""
    snap = data.core_snapshot(SEASON, next_gw - 1)
    news = data.pre_deadline_news(SEASON, next_gw)
    info = pd.read_csv(data._core_path(SEASON, "players.csv")).set_index("player_id")
    players = news.rename(columns={"ep_next": "fpl_forecast"}).drop(columns=["season", "gw"])
    players["web_name"] = players["player_id"].map(snap.set_index("player_id")["web_name"])
    players["code"] = players["player_id"].map(info["player_code"])
    players["team"] = players["player_id"].map(info["team_code"])
    players["pos"] = players["player_id"].map(info["position"]).map(data.POSITION_IDS)
    players = players.dropna(subset=["code", "team", "pos"]).astype(
        {"code": int, "team": int, "pos": int})
    players = players[players["status"] != "u"]         # left the club

    games = schedule[(schedule["season"] == SEASON) & (schedule["gw"] >= next_gw)
                     & (schedule["gw"] < next_gw + HORIZON)]
    long = pd.concat([
        games.rename(columns={"home": "team", "away": "opponent"}).assign(was_home=True),
        games.rename(columns={"away": "team", "home": "opponent"}).assign(was_home=False)])
    long = long[["season", "gw", "kickoff", "team", "opponent", "was_home"]]
    rows = players.merge(long, on="team", how="left")
    rows = rows.dropna(subset=["gw"]).astype({"gw": int, "opponent": int})
    rows["season"], rows["matches"] = SEASON, 1
    rows["horizon"] = rows["gw"] - next_gw + 1
    return rows


def forecast():
    history, schedule = data.history(), data.fixtures()
    done = data.finished_gameweeks()
    if not done:
        raise NothingToForecast("Forecasts start once gameweek 1 of the season has finished.")
    next_gw = max(done) + 1
    if next_gw > 38:
        raise NothingToForecast("The season has finished: update SEASON in config.py.")
    xg = data.team_xg(history)

    table, tracker = build_training_table(history, HORIZONS)
    played = schedule.dropna(subset=["home_goals"])
    clubs = walk_forward(played, xg, int(table["season"].min()), horizons=HORIZONS)
    table = add_team_goals(table, clubs).dropna(subset=["team_goals", "opponent_goals"])
    model = PlayerModel().fit(table)

    rows = upcoming_rows(schedule, next_gw)
    long = results_long(schedule, xg)
    cutoff = rows["kickoff"].min()
    team = TeamModel().fit(long, promoted_clubs(schedule), cutoff)
    future = long[(long["season"] == SEASON) & (long["gw"] >= next_gw)
                  & (long["gw"] < next_gw + HORIZON)].copy()
    future["horizon"] = future["gw"] - next_gw + 1
    future["expected_goals"] = team.predict(future)
    rows = add_team_goals(tracker.features(rows), future)
    result = pd.concat([rows, model.predict(rows)], axis=1)

    names = data.team_names()
    result["club"] = result["team"].map(names)
    result["fixture"] = result["opponent"].map(names) + result["was_home"].map(
        {True: " (H)", False: " (A)"})
    keep = ["player_id", "code", "web_name", "pos", "team", "club", "price", "status", "chance",
            "news", "selected_by_percent", "gw", "kickoff", "fixture", "team_goals",
            "opponent_goals", "p_play", "p_60", "x_minutes", "x_goals", "x_assists",
            "p_clean_sheet", "p_defcon", *COMPONENTS, "xp", "fpl_forecast"]
    summary = pd.read_csv(data._core_path(SEASON, "gameweek_summaries.csv")).set_index("id")
    meta = {"season": season_name(SEASON), "next_gw": next_gw, "data_through_gw": max(done),
            "deadline": summary["deadline_time"][next_gw],
            "generated": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
    return result[keep].sort_values(["gw", "xp"], ascending=[True, False]), meta


def wide(predictions):
    """One row per player with an expected-points column per gameweek (blank = 0)."""
    points = predictions.pivot_table(index="code", columns="gw", values="xp", aggfunc="sum",
                                     fill_value=0.0)
    weeks = [f"GW{g}" for g in points.columns]
    points.columns = weeks
    info = predictions.drop_duplicates("code").set_index("code")[
        ["player_id", "web_name", "pos", "team", "club", "price", "status", "chance", "news",
         "selected_by_percent"]]
    return info.join(points).reset_index(), weeks


def check(predictions):
    """Stop bad source data from replacing a good forecast."""
    first = predictions[predictions["gw"] == predictions["gw"].min()]
    minutes = first.groupby(["team", "fixture"])["x_minutes"].sum()
    if predictions["xp"].isna().any() or first["code"].nunique() < 300:
        raise RuntimeError("Forecasts are missing players or points: the source data looks wrong.")
    if not minutes.between(500, 1300).all():
        raise RuntimeError("Predicted minutes are implausible: the source data looks wrong.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="use already downloaded data")
    if not parser.parse_args().offline:
        print("Downloading the latest data...")
        data.download()
    print("Training and forecasting (about a minute)...")
    try:
        result, meta = forecast()
    except NothingToForecast as exc:
        print(exc)
        return
    check(result)
    OUTPUT_DIR.mkdir(exist_ok=True)
    result.to_csv(PREDICTIONS, index=False, float_format="%.4f")
    meta["sha256"] = checksum(PREDICTIONS.read_bytes())
    META.write_text(json.dumps(meta, indent=2))
    table, weeks = wide(result)
    print(f"\n{meta['season']} GW{meta['next_gw']}, deadline {meta['deadline']}")
    print(table.nlargest(15, weeks[0])[["web_name", "club", "price", *weeks]].round(2)
          .to_string(index=False))


if __name__ == "__main__":
    main()
