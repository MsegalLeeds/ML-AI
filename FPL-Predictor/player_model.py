"""Expected FPL points per player per fixture.

points = appearance + goals + assists + clean sheet + saves + defensive
         contribution + bonus - goals conceded - cards

Each part is a probability or an expected count, so a forecast can always be
explained. (A gradient-boosted model of total points was also tested; blending
it in did not improve the 2025/26 backtest, so it was left out.)
"""
import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from config import (ASSIST_POINTS, CLEAN_SHEET_POINTS, DEF, DEFCON_POINTS, DEFCON_THRESHOLD, GK,
                    GOAL_POINTS)
from features import FEATURES

PRIOR_MINUTES = {"xg": 600, "xa": 700, "saves": 900, "yellow": 1200, "bps": 600, "dc": 450}
DEFCON_DISPERSION = 9.0              # negative-binomial size, checked against 2025/26 frequencies
COMPONENTS = ["pts_appearance", "pts_goals", "pts_assists", "pts_clean_sheet", "pts_saves",
              "pts_defcon", "pts_bonus", "pts_conceded", "pts_cards"]

def _floor_expectation(rate, step, top=15):
    """E[floor(N / step)] for Poisson N."""
    counts = np.arange(top + 1)
    return (poisson.pmf(counts[None, :], np.asarray(rate)[:, None]) * (counts // step)).sum(axis=1)


class PlayerModel:
    def __init__(self, seed=0):
        self.seed = seed

    # ---- shrunk per-90 rates ------------------------------------------------

    def _fit_priors(self, train):
        """Position averages, tilted by price, for players with little history."""
        self.priors = {}
        played = train[(train["minutes"] > 0) & (train["matches"] == 1)]
        for pos, group in played.groupby("pos"):
            price = np.clip(group["price"], 4, 13)
            nineties = group["minutes"] / 90
            targets = {"xg": group["expected_goals"], "xa": group["expected_assists"],
                       "saves": group["saves"], "yellow": group["yellow_cards"],
                       "bps": group["bps"], "dc": group["defensive_contribution"]}
            for name, value in targets.items():
                ok = value.notna()
                exposure = nineties[ok] * (group["team_goals"][ok] if name in ("xg", "xa") else 1)
                if exposure.sum() == 0:
                    self.priors[pos, name] = (0.0, 0.0, 5.0, 0.0)
                    continue
                centre = np.average(price[ok], weights=exposure)
                level = value[ok].sum() / exposure.sum()
                dp = price[ok] - centre
                slope = ((dp * (value[ok] - level * exposure)).sum()
                         / max((dp ** 2 * exposure).sum(), 1e-9))
                self.priors[pos, name] = (level, slope, centre, 0.25 * level)

    def _rates(self, rows):
        out = rows.copy()
        for name, prior_minutes in PRIOR_MINUTES.items():
            params = np.array([self.priors.get((p, name), (0, 0, 5, 0)) for p in rows["pos"]])
            prior = params[:, 0] + params[:, 1] * (np.clip(rows["price"], 4, 13) - params[:, 2])
            prior = np.maximum(prior, params[:, 3])
            if name in ("xg", "xa"):          # share of the club's expected goals
                exposure, unit = rows["s_team_xg"], 1.4 * prior_minutes / 90
            elif name == "saves":             # relative to the chances faced
                exposure, unit = rows["s_minutes"] / 90, prior_minutes / 90
            elif name == "dc":
                exposure, unit = rows["s_dc_minutes"] / 90, prior_minutes / 90
            else:
                exposure, unit = rows["s_minutes"] / 90, prior_minutes / 90
            out[f"r_{name}"] = (rows[f"s_{name}"] + prior * unit) / (exposure + unit)
        return out

    # ---- fit ---------------------------------------------------------------

    def fit(self, train):
        train = train[train["matches"] == 1]
        near = train[train["horizon"] == 1]
        self._fit_priors(near)

        bucket = np.select([train["minutes"] <= 0, train["minutes"] < 60], [0, 1], 2)
        # Recent seasons carry injury news and current rotation habits.
        weight = np.where(train["has_news"], 1.0, 0.35)
        self.minutes_model = HistGradientBoostingClassifier(
            max_iter=160, learning_rate=0.06, max_leaf_nodes=20, min_samples_leaf=80,
            l2_regularization=5.0, random_state=self.seed)
        self.minutes_model.fit(train[FEATURES], bucket, sample_weight=weight)
        cameo = near[(near["minutes"] > 0) & (near["minutes"] < 60)]
        full = near[near["minutes"] >= 60]
        self.cameo_minutes = cameo.groupby("pos")["minutes"].mean().to_dict()
        self.full_minutes = full.groupby("pos")["minutes"].mean().to_dict()

        # Match the overall level of goals, assists and bonus to what FPL awarded.
        rated = self._rates(near)
        exposure = rated["minutes"] / 90 * rated["team_goals"]
        self.goal_scale, self.assist_scale = {}, {}
        for pos, g in rated.assign(e=exposure).groupby("pos"):
            self.goal_scale[pos] = g["goals_scored"].sum() / max((g["r_xg"] * g["e"]).sum(), 1e-9)
            self.assist_scale[pos] = g["assists"].sum() / max((g["r_xa"] * g["e"]).sum(), 1e-9)
        on = rated[rated["minutes"] >= 60]
        self.bonus_model = HistGradientBoostingRegressor(
            loss="poisson", max_iter=80, learning_rate=0.05, max_leaf_nodes=8,
            min_samples_leaf=300, random_state=self.seed)
        self.bonus_model.fit(self._bonus_features(on), on["bonus"])

        return self

    @staticmethod
    def _bonus_features(rated):
        return pd.DataFrame({
            "pos": rated["pos"], "bps": rated["r_bps"],
            "xg": rated["r_xg"] * rated["team_goals"], "xa": rated["r_xa"] * rated["team_goals"],
            "team_goals": rated["team_goals"], "opponent_goals": rated["opponent_goals"]})

    # ---- predict -----------------------------------------------------------

    def predict(self, rows):
        """`rows` needs the features plus team_goals and opponent_goals."""
        r = self._rates(rows)
        p = self.minutes_model.predict_proba(r[FEATURES])
        p_out, p_cameo, p_full = p.T.copy()
        # Certain absences: flagged 0% now, or a return date after this kickoff.
        ruled_out = ((r["horizon"] == 1) & (r["chance"] == 0)) | (r["days_to_return"] > 0)
        ruled_out |= r["status"].isin(["u"])
        p_cameo[ruled_out], p_full[ruled_out], p_out[ruled_out] = 0, 0, 1
        pos = r["pos"].to_numpy()
        lookup = lambda table: r["pos"].map(table).fillna(0).to_numpy(dtype=float)
        minutes = p_cameo * lookup(self.cameo_minutes) + p_full * lookup(self.full_minutes)
        share, played = minutes / 90, p_cameo + p_full
        team, opponent = r["team_goals"].to_numpy(), r["opponent_goals"].to_numpy()

        out = pd.DataFrame(index=rows.index)
        out["p_play"], out["p_60"], out["x_minutes"] = played, p_full, minutes
        out["x_goals"] = r["r_xg"] * team * share * lookup(self.goal_scale)
        out["x_assists"] = r["r_xa"] * team * share * lookup(self.assist_scale)
        out["p_clean_sheet"] = np.exp(-opponent * lookup(self.full_minutes) / 90)

        back = np.isin(pos, [GK, DEF])
        saves_rate = r["r_saves"] * (0.35 + 0.65 * opponent / 1.4)
        out["pts_appearance"] = p_cameo + 2 * p_full
        out["pts_goals"] = out["x_goals"] * lookup(GOAL_POINTS)
        out["pts_assists"] = out["x_assists"] * ASSIST_POINTS
        out["pts_clean_sheet"] = p_full * out["p_clean_sheet"] * lookup(CLEAN_SHEET_POINTS)
        out["pts_saves"] = np.where(pos == GK, played * _floor_expectation(saves_rate, 3), 0)
        out["pts_conceded"] = -np.where(back, p_full * _floor_expectation(opponent, 2), 0)
        threshold = lookup(DEFCON_THRESHOLD)
        rate = np.maximum(r["r_dc"].to_numpy() * lookup(self.full_minutes) / 90, 1e-6)
        size = DEFCON_DISPERSION
        reach = nbinom.sf(threshold - 1, size, size / (size + rate))
        out["p_defcon"] = np.where(threshold > 0, p_full * reach, 0)
        out["pts_defcon"] = DEFCON_POINTS * out["p_defcon"]
        out["pts_bonus"] = p_full * self.bonus_model.predict(self._bonus_features(r))
        out["pts_cards"] = -share * r["r_yellow"] * 1.1       # 10% extra covers red cards
        out.loc[ruled_out, COMPONENTS] = 0.0
        out["xp"] = out[COMPONENTS].sum(axis=1)
        return out
