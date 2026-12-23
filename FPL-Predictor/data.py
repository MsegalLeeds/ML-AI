"""Download public FPL data and turn it into two tidy tables.

history(): one row per player per fixture (current season: per gameweek)
fixtures(): one row per match, played or not

Sources
  vaastav/Fantasy-Premier-League   finished seasons
  olbauday/FPL-Core-Insights       current season and pre-deadline injury news
"""
import argparse
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from config import CORE_SEASONS, PAST_SEASONS, RAW_DIR, SEASON, season_name

VAASTAV = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
CORE = "https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main/data"
POSITION_IDS = {"GK": 1, "GKP": 1, "Goalkeeper": 1, "DEF": 2, "Defender": 2,
                "MID": 3, "Midfielder": 3, "FWD": 4, "Forward": 4}
STATS = ["minutes", "starts", "goals_scored", "assists", "clean_sheets", "goals_conceded",
         "saves", "yellow_cards", "bonus", "bps", "expected_goals", "expected_assists",
         "defensive_contribution", "total_points"]


# ---------------------------------------------------------------- download

def _fetch(url, path, force):
    if path.exists() and not force:
        return True
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return True


def _core_path(season, *parts):
    return RAW_DIR.joinpath("core", season_name(season, short=False), *parts)


def _summaries(season):
    return pd.read_csv(_core_path(season, "gameweek_summaries.csv"))


def finished_gameweeks(season=SEASON):
    table = _summaries(season)
    return sorted(table.loc[table["finished"].astype(bool), "id"].astype(int))


def download(force_current=True):
    """Fetch everything. Finished seasons are only downloaded once."""
    jobs = []
    for season in PAST_SEASONS:
        name = season_name(season)
        for file in ["gws/merged_gw.csv", "players_raw.csv", "fixtures.csv", "teams.csv"]:
            jobs.append((f"{VAASTAV}/{name}/{file}", RAW_DIR / "vaastav" / name / file, False))
    for season in CORE_SEASONS:
        name = season_name(season, short=False)
        current = season == SEASON
        for file in ["gameweek_summaries.csv", "players.csv", "teams.csv", "team_history.csv"]:
            ok = _fetch(f"{CORE}/{name}/{file}", _core_path(season, file), current and force_current)
            if not ok:
                raise FileNotFoundError(f"{name}/{file} is missing from FPL-Core-Insights.")
        done = set(finished_gameweeks(season))
        for gw in range(1, 39):
            folder = f"{CORE}/{name}/{urllib.parse.quote('By Gameweek')}/GW{gw}"
            if current:
                jobs.append((f"{folder}/fixtures.csv", _core_path(season, f"GW{gw}", "fixtures.csv"),
                             force_current))
            if gw in done:
                # The latest snapshot keeps changing until the next deadline.
                latest = current and gw == max(done) and force_current
                jobs.append((f"{folder}/player_gameweek_stats.csv",
                             _core_path(season, f"GW{gw}", "player_gameweek_stats.csv"), latest))
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda job: _fetch(*job), jobs))
    missing = [job[0] for job, ok in zip(jobs, results) if not ok]
    if missing:
        raise FileNotFoundError("Missing source files:\n" + "\n".join(missing))


# ---------------------------------------------------------------- load

def _vaastav_season(season):
    folder = RAW_DIR / "vaastav" / season_name(season)
    rows = pd.read_csv(folder / "gws" / "merged_gw.csv")
    players = pd.read_csv(folder / "players_raw.csv").set_index("id")
    teams = pd.read_csv(folder / "teams.csv").set_index("id")["code"]
    games = pd.read_csv(folder / "fixtures.csv").set_index("id")

    rows["pos"] = rows["position"].map(POSITION_IDS)
    rows = rows[rows["pos"].notna()].copy()          # drops 2024/25 assistant managers
    home, away = (rows["fixture"].map(games[c]).map(teams) for c in ("team_h", "team_a"))
    rows["was_home"] = rows["was_home"].astype(bool)
    rows["team"] = np.where(rows["was_home"], home, away)
    rows["opponent"] = np.where(rows["was_home"], away, home)
    rows["code"] = rows["element"].map(players["code"])
    rows["web_name"] = rows["element"].map(players["web_name"])
    rows["price"] = rows["value"] / 10
    if "defensive_contribution" not in rows:
        rows["defensive_contribution"] = np.nan      # introduced in 2025/26
    rows = rows.rename(columns={"GW": "gw", "element": "player_id"})
    rows["season"], rows["matches"] = season, 1
    rows["kickoff"] = pd.to_datetime(rows["kickoff_time"], utc=True)
    return rows.drop_duplicates(["player_id", "fixture"])


def core_snapshot(season, gw):
    """Player state after `gw` finished and before the next deadline."""
    snap = pd.read_csv(_core_path(season, f"GW{gw}", "player_gameweek_stats.csv"))
    return snap.rename(columns={"id": "player_id", "now_cost": "price",
                                "chance_of_playing_next_round": "chance"})


def _parse_return(news, reference):
    """'Knee injury - Expected back 16 Jan' -> the next 16 January."""
    text = news.fillna("").str.extract(r"(?:back|until) (\d{1,2} [A-Z][a-z]{2})")[0]
    year = reference.year
    date = pd.to_datetime(text + f" {year}", format="%d %b %Y", errors="coerce", utc=True)
    stale = date < reference - pd.Timedelta(days=60)
    return date.where(~stale, date + pd.DateOffset(years=1))


def pre_deadline_news(season, gw):
    """Availability, price and FPL's own forecast as known before `gw`."""
    if season not in CORE_SEASONS or gw - 1 not in finished_gameweeks(season):
        return None
    snap = core_snapshot(season, gw - 1)
    deadline = pd.to_datetime(_summaries(season).set_index("id")["deadline_time"], utc=True)[gw]
    out = snap[["player_id", "status", "chance", "news", "price", "ep_next",
                "selected_by_percent"]].copy()
    out["returns"] = _parse_return(out["news"], deadline)
    # Early 2025/26 files store a blank chance as 0, even for fit players: trust the status.
    default = out["status"].map({"a": 100.0, "d": 50.0}).fillna(0.0)
    out["chance"] = out["chance"].where(out["chance"].notna() & out["status"].ne("a"), default)
    out["season"], out["gw"] = season, gw
    return out


def _current_teams(season):
    """Club per player per gameweek, falling back to the season-level club."""
    history = pd.read_csv(_core_path(season, "team_history.csv"))
    players = pd.read_csv(_core_path(season, "players.csv"))
    return history.set_index(["player_id", "gw"])["team_code"], players.set_index("player_id")


def _core_current():
    schedule = fixtures()
    schedule = schedule[schedule["season"] == SEASON]
    by_gw_team, players = _current_teams(SEASON)
    frames = []
    for gw in finished_gameweeks():
        rows = core_snapshot(SEASON, gw)
        rows["gw"] = gw
        key = pd.MultiIndex.from_arrays([rows["player_id"], rows["gw"]])
        rows["team"] = by_gw_team[~by_gw_team.index.duplicated()].reindex(key).to_numpy()
        rows["team"] = rows["team"].fillna(rows["player_id"].map(players["team_code"]))
        week = schedule[schedule["gw"] == gw]
        long = pd.concat([
            pd.DataFrame({"team": week["home"], "opponent": week["away"], "was_home": True,
                          "kickoff": week["kickoff"]}),
            pd.DataFrame({"team": week["away"], "opponent": week["home"], "was_home": False,
                          "kickoff": week["kickoff"]})]).sort_values("kickoff")
        # Source totals are per gameweek, so a double becomes one row with matches=2.
        long["matches"] = long.groupby("team")["team"].transform("size")
        frames.append(rows.merge(long.drop_duplicates("team"), on="team", how="inner"))
    if not frames:
        return pd.DataFrame()
    rows = pd.concat(frames, ignore_index=True)
    rows["code"] = rows["player_id"].map(players["player_code"])
    rows["pos"] = rows["player_id"].map(players["position"]).map(POSITION_IDS)
    rows["season"] = SEASON
    return rows


def fixtures():
    frames = []
    for season in PAST_SEASONS:
        folder = RAW_DIR / "vaastav" / season_name(season)
        teams = pd.read_csv(folder / "teams.csv").set_index("id")["code"]
        games = pd.read_csv(folder / "fixtures.csv")
        frames.append(pd.DataFrame({
            "season": season, "gw": games["event"], "home": games["team_h"].map(teams),
            "away": games["team_a"].map(teams), "home_goals": games["team_h_score"],
            "away_goals": games["team_a_score"],
            "kickoff": pd.to_datetime(games["kickoff_time"], utc=True)}))
    for gw in range(1, 39):
        path = _core_path(SEASON, f"GW{gw}", "fixtures.csv")
        if not path.exists():
            continue
        games = pd.read_csv(path)
        games = games[games["match_id"].str.contains("-prem-")]
        played = games["finished"].astype(str).str.lower().eq("true")
        frames.append(pd.DataFrame({
            "season": SEASON, "gw": gw, "home": games["home_team"], "away": games["away_team"],
            "home_goals": games["home_score"].where(played),
            "away_goals": games["away_score"].where(played),
            "kickoff": pd.to_datetime(games["kickoff_time"], utc=True, format="ISO8601")}))
    table = pd.concat(frames, ignore_index=True).dropna(subset=["gw", "home", "away"])
    table = table.astype({"gw": int, "home": int, "away": int})
    if table.duplicated(["season", "home", "away"]).any():
        raise ValueError("The fixture list contains a duplicate home/away pairing.")
    return table.sort_values("kickoff").reset_index(drop=True)


def history():
    keep = ["season", "gw", "kickoff", "player_id", "code", "web_name", "pos", "team",
            "opponent", "was_home", "matches", "price", *STATS]
    parts = [_vaastav_season(s)[keep] for s in PAST_SEASONS]
    current = _core_current()
    if len(current):
        parts.append(current[keep])
    rows = pd.concat(parts, ignore_index=True)
    rows = rows.dropna(subset=["code", "team", "opponent", "pos"])
    rows = rows.astype({"code": int, "team": int, "opponent": int, "pos": int})
    fill = [c for c in STATS if c != "defensive_contribution"]
    rows[fill] = rows[fill].fillna(0.0)
    # FPL only published xG and starts from late 2022: use goals, assists and 60+ minutes before.
    weekly = rows.groupby(["season", "gw"])
    for column, proxy in [("expected_goals", rows["goals_scored"]),
                          ("expected_assists", rows["assists"]),
                          ("starts", (rows["minutes"] >= 60).astype(float))]:
        unpublished = weekly[column].transform("sum") == 0
        rows[column] = rows[column].where(~unpublished, proxy)
    current_rows = rows["season"].isin(CORE_SEASONS)
    rows.loc[current_rows, "defensive_contribution"] = (
        rows.loc[current_rows, "defensive_contribution"].fillna(0.0))

    news = [pre_deadline_news(s, gw) for s in CORE_SEASONS for gw in range(2, 39)]
    news = pd.concat([n for n in news if n is not None], ignore_index=True)
    rows = rows.merge(news.drop(columns=["price", "news"]).rename(columns={"ep_next": "fpl_forecast"}),
                      on=["season", "gw", "player_id"], how="left")
    # The current-season snapshot price is taken after the deadline: use the previous one.
    before = news.set_index(["season", "gw", "player_id"])["price"]
    key = pd.MultiIndex.from_frame(rows[["season", "gw", "player_id"]])
    known = pd.Series(before.reindex(key).to_numpy(), index=rows.index)
    live = rows["season"].eq(SEASON)
    rows.loc[live, "price"] = known[live].fillna(rows.loc[live, "price"])
    return rows.sort_values(["season", "gw", "kickoff", "code"]).reset_index(drop=True)


def team_names():
    names = {}
    for season in PAST_SEASONS:
        teams = pd.read_csv(RAW_DIR / "vaastav" / season_name(season) / "teams.csv")
        names.update(dict(zip(teams["code"], teams["name"])))
    teams = pd.read_csv(_core_path(SEASON, "teams.csv"))
    names.update(dict(zip(teams["code"], teams["name"])))
    return names


def team_xg(rows):
    """Team expected goals per match: the sum of its players' xG."""
    return rows.groupby(["season", "gw", "team", "opponent"])["expected_goals"].sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="only summarise downloaded files")
    if not parser.parse_args().offline:
        download()
    table = history()
    print(f"{len(table):,} player rows, {table['code'].nunique():,} players, "
          f"through {season_name(SEASON)} GW{max(finished_gameweeks())}")
