"""Player features known before each gameweek deadline.

`StateTracker` walks through gameweeks in order. Features for gameweek N are
read from the state *before* gameweek N is added, so neither match of a double
gameweek can leak into the other.
"""
import numpy as np
import pandas as pd

RATE_DECAY = 0.95                    # per gameweek; half-life of about 14 gameweeks
MINUTES_DECAY = 0.75
SEASON_DECAY = 0.75                  # extra discount for the summer break
SUMS = ["minutes", "xg", "xa", "team_xg", "saves", "yellow", "bonus", "bps",
        "dc", "dc_minutes", "opp_xg", "conceded"]

FEATURES = [
    "pos", "price", "horizon", "chance", "days_to_return", "min_last1", "min_last2", "min_last3",
    "min_last5", "min_ewm", "start_ewm", "played_ewm", "sixty_ewm", "games_seen", "weeks_at_club",
    "price_rank_club", "season_minutes_share", "gw",
]


class StateTracker:
    """Running totals for every player, stored as one array row per player code."""

    def __init__(self, codes):
        self.index = pd.Index(sorted(set(codes)))
        n = len(self.index)
        self.season = None
        self.sums = np.zeros((n, len(SUMS)))
        self.recent = np.full((n, 5), np.nan)        # minutes per match, newest last
        self.points = np.full((n, 5), np.nan)
        self.ewm = np.full((n, 4), np.nan)
        self.team, self.stay, self.seen = np.full(n, -1), np.zeros(n), np.zeros(n)
        self.season_minutes, self.season_games = np.zeros(n), np.zeros(n)

    def add(self, week):
        """Update with the finished gameweek `week` (rows from data.history)."""
        season = int(week["season"].iloc[0])
        if season != self.season:
            self.sums *= SEASON_DECAY
            self.season_minutes[:], self.season_games[:] = 0, 0
            self.season = season
        self.sums *= RATE_DECAY

        w, on = week, week["minutes"] / (90 * week["matches"])
        club = w.groupby(["team", "opponent"])["expected_goals"].sum()
        own = club.reindex(pd.MultiIndex.from_frame(w[["team", "opponent"]])).to_numpy()
        other = club.reindex(pd.MultiIndex.from_frame(w[["opponent", "team"]])).fillna(0).to_numpy()
        measured = w["defensive_contribution"].notna()
        rows = pd.DataFrame({
            "code": w["code"], "minutes": w["minutes"],
            "xg": 0.85 * w["expected_goals"] + 0.15 * w["goals_scored"],
            "xa": 0.85 * w["expected_assists"] + 0.15 * w["assists"],
            "team_xg": own * on, "saves": w["saves"], "yellow": w["yellow_cards"],
            "bonus": w["bonus"], "bps": w["bps"],
            "dc": w["defensive_contribution"].fillna(0), "dc_minutes": w["minutes"] * measured,
            "opp_xg": other * on, "conceded": w["goals_conceded"],
            "matches": w["matches"], "starts": w["starts"], "points": w["total_points"],
            "team": w["team"]})
        # Both matches of a double gameweek are added together.
        total = rows.drop(columns="team").groupby("code").sum()
        team = rows.groupby("code")["team"].last()
        at = self.index.get_indexer(total.index)
        self.sums[at] += total[SUMS].to_numpy()

        moved = self.team[at] != team.to_numpy()
        self.stay[at] = np.where(moved, 0, self.stay[at]) + 1
        self.team[at] = team.to_numpy()
        self.seen[at] += 1
        minutes = (total["minutes"] / total["matches"]).to_numpy()
        now = np.column_stack([minutes, total["starts"] / total["matches"],
                               minutes > 0, minutes >= 60]).astype(float)
        old = np.where(np.isnan(self.ewm[at]), now, self.ewm[at])
        self.ewm[at] = MINUTES_DECAY * old + (1 - MINUTES_DECAY) * now
        self.recent[at] = np.column_stack([self.recent[at][:, 1:], minutes])
        self.points[at] = np.column_stack([self.points[at][:, 1:], total["points"]])
        self.season_minutes[at] += total["minutes"].to_numpy()
        self.season_games[at] += total["matches"].to_numpy()

    def features(self, players):
        """`players` needs code, pos, team, price, season, gw, kickoff, chance, returns, horizon."""
        at = self.index.get_indexer(players["code"])
        known = at >= 0

        def read(array, missing):
            values = np.where(known, array[at], missing)
            return values

        new = {f"s_{key}": read(self.sums[:, i], 0.0) for i, key in enumerate(SUMS)}
        for n in (1, 2, 3, 5):
            new[f"min_last{n}"] = read(_row_mean(self.recent[:, -n:]), np.nan)
        for i, name in enumerate(["min_ewm", "start_ewm", "played_ewm", "sixty_ewm"]):
            new[name] = read(self.ewm[:, i], np.nan)
        new["games_seen"] = np.minimum(read(self.seen, 0), 38)
        same_club = read(self.team, -1) == players["team"].to_numpy()
        new["weeks_at_club"] = np.where(same_club, np.minimum(read(self.stay, 0), 38), 0)
        share = np.divide(self.season_minutes, 90 * self.season_games,
                          out=np.full(len(self.index), np.nan), where=self.season_games > 0)
        same_season = len(players) and int(players["season"].iloc[0]) == self.season
        new["season_minutes_share"] = read(share, np.nan) if same_season else np.nan
        new["last5_points"] = np.nan_to_num(read(_row_mean(self.points), 0.0))
        out = pd.concat([players, pd.DataFrame(new, index=players.index)], axis=1)
        out["price_rank_club"] = out.groupby(["team", "pos", "gw"])["price"].rank(
            ascending=False, method="average")
        # Before 2025/26 there is no injury news: -1 and -60 mean "nothing known".
        gap = (pd.to_datetime(out["returns"], utc=True) - out["kickoff"]).dt.total_seconds() / 86400
        out["days_to_return"] = gap.clip(-60, 200).fillna(-60)
        out["has_news"] = out["chance"].notna()
        out["chance"] = out["chance"].fillna(-1.0)
        return out


def _row_mean(array):
    count = np.isfinite(array).sum(axis=1)
    return np.divide(np.nansum(array, axis=1), count,
                     out=np.full(len(array), np.nan), where=count > 0)


def _target_rows(week, now, horizon):
    """Rows of a later gameweek, seen with the news and price available at `now`."""
    rows = week.copy()
    rows["horizon"] = horizon
    if horizon > 1:
        known = now.drop_duplicates("code").set_index("code")
        rows = rows[rows["code"].isin(known.index)].copy()
        for column in ["price", "chance", "returns", "status", "fpl_forecast"]:
            rows[column] = rows["code"].map(known[column])
    return rows


def build_training_table(history, horizons=(1, 2, 4, 6)):
    """Features and outcomes for every player-fixture, at several lead times.

    `asof` is the index of the first unplayed gameweek when the features were
    known; `target_week` is the index of the gameweek being predicted.
    """
    weeks = [w for _, w in history.groupby(["season", "gw"], sort=True)]
    tracker, out = StateTracker(history["code"]), []
    for i, week in enumerate(weeks):
        if i:
            for h in horizons:
                j = i + h - 1
                if j < len(weeks) and weeks[j]["season"].iloc[0] == week["season"].iloc[0]:
                    rows = tracker.features(_target_rows(weeks[j], week, h))
                    out.append(rows.assign(asof=i, target_week=j))
        tracker.add(week)
    table = pd.concat(out, ignore_index=True)
    table["returns"] = pd.to_datetime(table["returns"], utc=True)
    return table, tracker
