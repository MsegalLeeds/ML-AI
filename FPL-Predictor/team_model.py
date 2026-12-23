"""Expected goals for every fixture.

A time-weighted Poisson regression gives each club an attack and a defence
rating plus home advantage. The target blends goals with xG, which is less
noisy. Unlike a rolling five-match window it works from gameweek 1 and for any
future fixture, because ratings are shrunk towards the league average (or
towards the usual promoted-club level for new clubs).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

HALF_LIFE_DAYS = 240
XG_WEIGHT = 0.7
RIDGE = 0.015
LOOKBACK_DAYS = 1100


def results_long(schedule, xg):
    """Two rows per match: one for each club's goals."""
    home = schedule.rename(columns={"home": "team", "away": "opponent",
                                    "home_goals": "goals", "away_goals": "conceded"})
    away = schedule.rename(columns={"away": "team", "home": "opponent",
                                    "away_goals": "goals", "home_goals": "conceded"})
    long = pd.concat([home.assign(is_home=1.0), away.assign(is_home=0.0)], ignore_index=True)
    key = pd.MultiIndex.from_frame(long[["season", "gw", "team", "opponent"]])
    long["xg"] = xg.reindex(key).to_numpy()
    return long


def promoted_clubs(schedule):
    """{season: clubs that were not in the previous season's fixture list}."""
    clubs = {s: set(g["home"]) for s, g in schedule.groupby("season")}
    return {s: clubs[s] - clubs[s - 1] if s - 1 in clubs else set() for s in clubs}


class TeamModel:
    def __init__(self, half_life=HALF_LIFE_DAYS, xg_weight=XG_WEIGHT, ridge=RIDGE):
        self.half_life, self.xg_weight, self.ridge = half_life, xg_weight, ridge

    def _design(self, long):
        n, k = len(long), len(self.clubs)
        X = np.zeros((n, 2 * k + 3))
        rows = np.arange(n)
        for offset, column in ((0, "team"), (k, "opponent")):
            position = long[column].map(self.clubs)
            seen = position.notna().to_numpy()
            X[rows[seen], offset + position[seen].astype(int)] = 1
        # Scaling a column up makes the ridge penalty on it negligible.
        X[:, 2 * k] = 5 * long["is_home"]
        new = [(t in self.promoted.get(s, ()), o in self.promoted.get(s, ()))
               for s, t, o in zip(long["season"], long["team"], long["opponent"])]
        X[:, 2 * k + 1:] = 3 * np.array(new, dtype=float).reshape(-1, 2)
        return X

    def fit(self, long, promoted, as_of):
        """Use only matches that kicked off before `as_of`."""
        age = (as_of - long["kickoff"]).dt.total_seconds() / 86400
        train = long[(age > 0) & (age < LOOKBACK_DAYS) & long["goals"].notna()]
        if train.empty:
            raise ValueError("No completed matches before the requested date.")
        self.promoted = promoted
        self.clubs = {c: i for i, c in enumerate(sorted(train["team"].unique()))}
        target = (self.xg_weight * train["xg"].fillna(train["goals"])
                  + (1 - self.xg_weight) * train["goals"])
        weight = 0.5 ** (age[train.index] / self.half_life)
        self.model = PoissonRegressor(alpha=self.ridge, max_iter=1000)
        self.model.fit(self._design(train), target, sample_weight=weight)
        # xG totals can sit slightly above or below actual goals: match the goal level.
        fitted = self.model.predict(self._design(train))
        self.scale = float((train["goals"] * weight).sum() / (fitted * weight).sum())
        return self

    def predict(self, long):
        return np.clip(self.scale * self.model.predict(self._design(long)), 0.15, 4.5)


def walk_forward(schedule, xg, start_season, horizons=(1,), **settings):
    """Expected goals for every match, as forecast 1, 2, ... gameweeks ahead.

    horizon=1 means the forecast made just before that gameweek; horizon=3 is
    the one made two gameweeks earlier, without the results in between.
    """
    long, promoted = results_long(schedule, xg), promoted_clubs(schedule)
    weeks = [w for _, w in long[long["season"] >= start_season].groupby(["season", "gw"])]
    out = []
    for i, week in enumerate(weeks):
        start = week["kickoff"].min()
        if not (long["kickoff"] < start).any():
            continue                             # nothing to learn from yet
        model = TeamModel(**settings).fit(long, promoted, start)
        for h in horizons:
            if i + h - 1 < len(weeks):
                later = weeks[i + h - 1]
                if later["season"].iloc[0] == week["season"].iloc[0]:
                    out.append(later.assign(horizon=h, expected_goals=model.predict(later)))
    return pd.concat(out, ignore_index=True)
