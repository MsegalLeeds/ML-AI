"""Fast tests on made-up data. No downloads needed."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import data
import fpl_api
import updates
from config import MAX_PER_CLUB, SQUAD_SHAPE
from features import StateTracker, build_training_table
from optimizer import Plan, optimise, pick_team, rate_team
from player_model import _floor_expectation
from simulate_season import actual_points
from team_model import TeamModel, promoted_clubs, results_long, walk_forward


def make_players(seed=0, weeks=("GW1", "GW2", "GW3")):
    rng = np.random.default_rng(seed)
    rows, code = [], 1
    for team in range(1, 13):
        for pos, count in {1: 2, 2: 5, 3: 5, 4: 3}.items():
            for _ in range(count):
                quality = rng.random()
                rows.append({"code": code, "pos": pos, "team": team,
                             "price": round(4 + 6 * quality, 1),
                             **{w: 1 + 5 * quality + rng.normal(0, 0.5) for w in weeks}})
                code += 1
    return pd.DataFrame(rows), list(weeks)


def make_history(gameweeks=8, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for gw in range(1, gameweeks + 1):
        for team, opponent, home in [(1, 2, True), (2, 1, False)]:
            for k in range(3):
                minutes = float(rng.choice([0, 30, 90]))
                rows.append({
                    "season": 2025, "gw": gw, "code": team * 10 + k, "team": team,
                    "opponent": opponent, "was_home": home, "matches": 1, "pos": 2 + k,
                    "price": 5.0, "minutes": minutes, "starts": float(minutes == 90),
                    "kickoff": pd.Timestamp("2025-08-01", tz="UTC") + pd.Timedelta(weeks=gw),
                    "goals_scored": 0.0, "assists": 0.0, "expected_goals": rng.random() * minutes / 90,
                    "expected_assists": 0.1, "saves": 0.0, "yellow_cards": 0.0, "bonus": 0.0,
                    "bps": 5.0, "defensive_contribution": 6.0, "goals_conceded": 1.0,
                    "total_points": 2.0, "chance": 100.0, "returns": pd.NaT, "status": "a",
                    "fpl_forecast": 2.0})
    return pd.DataFrame(rows)


class Leakage(unittest.TestCase):
    def test_changing_a_result_does_not_change_its_own_features(self):
        history = make_history()
        changed = history.copy()
        target = changed["gw"] == 6
        changed.loc[target, ["minutes", "expected_goals", "total_points"]] = [90.0, 3.0, 20.0]
        columns = ["s_minutes", "s_xg", "min_last3", "min_ewm", "last5_points"]
        views = []
        for table in (history, changed):
            features, _ = build_training_table(table, (1, 2))
            views.append(features[features["asof"] <= 5][["code", "gw", "horizon", *columns]])
        pd.testing.assert_frame_equal(*views)

    def test_later_gameweeks_use_the_news_known_now(self):
        history = make_history()
        history.loc[history["gw"] == 5, "chance"] = 0.0
        table, _ = build_training_table(history, (1, 2))
        ahead = table[(table["horizon"] == 2) & (table["gw"] == 5)]
        self.assertTrue((ahead["chance"] == 100).all())

    def test_double_gameweek_is_added_together(self):
        week = make_history(1)
        week["minutes"] = 90.0
        tracker = StateTracker(week["code"])
        tracker.add(pd.concat([week, week.assign(opponent=3)]))
        self.assertTrue((tracker.seen == 1).all())
        self.assertTrue((tracker.season_games == 2).all())
        self.assertTrue((tracker.recent[:, -1] == 90).all())


class TeamGoals(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        strength = {1: 2.4, 2: 1.4, 3: 1.4, 4: 0.7}
        rows, day = [], pd.Timestamp("2025-08-01", tz="UTC")
        for gw in range(1, 25):
            for home, away in ([(1, 2), (3, 4)], [(4, 1), (2, 3)], [(1, 3), (4, 2)])[gw % 3]:
                rows.append({"season": 2025, "gw": gw, "home": home, "away": away,
                             "home_goals": rng.poisson(strength[home]),
                             "away_goals": rng.poisson(strength[away]),
                             "kickoff": day + pd.Timedelta(weeks=gw)})
        self.schedule = pd.DataFrame(rows)
        self.xg = pd.Series(dtype=float, index=pd.MultiIndex.from_tuples(
            [], names=["season", "gw", "team", "opponent"]))

    def test_stronger_club_is_expected_to_score_more(self):
        long = results_long(self.schedule, self.xg)
        model = TeamModel().fit(long, promoted_clubs(self.schedule),
                                self.schedule["kickoff"].max() + pd.Timedelta(days=1))
        game = long[(long["team"].isin([1, 4])) & (long["opponent"].isin([1, 4]))].head(2)
        goals = dict(zip(game["team"], model.predict(game)))
        rate = long.assign(e=model.predict(long)).groupby("team")["e"].mean()
        self.assertGreater(rate[1], rate[4])
        self.assertTrue(all(0.1 < g < 5 for g in goals.values()))

    def test_forecasts_ignore_later_results(self):
        changed = self.schedule.copy()
        changed.loc[changed["gw"] >= 10, ["home_goals", "away_goals"]] = 9
        a, b = (walk_forward(s, self.xg, 2025) for s in (self.schedule, changed))
        np.testing.assert_allclose(a.loc[a["gw"] <= 10, "expected_goals"],
                                   b.loc[b["gw"] <= 10, "expected_goals"])


class Optimiser(unittest.TestCase):
    def check_rules(self, players, squad):
        chosen = players[players["code"].isin(squad)]
        self.assertEqual(chosen["pos"].value_counts().to_dict(), SQUAD_SHAPE)
        self.assertLessEqual(chosen["team"].value_counts().max(), MAX_PER_CLUB)

    def test_new_squad_obeys_the_rules(self):
        players, weeks = make_players()
        plan = optimise(players, weeks[:1], bank=95)
        self.check_rules(players, plan.squads["GW1"])
        cost = players[players["code"].isin(plan.squads["GW1"])]["price"].sum()
        self.assertLessEqual(cost, 95 + 1e-6)
        self.assertAlmostEqual(plan.bank, 95 - cost, places=1)

    def test_transfers_balance_and_respect_the_hit_limit(self):
        players, weeks = make_players()
        start = optimise(players, weeks[:1], bank=85)
        plan = optimise(players, weeks, start.squads["GW1"], bank=6.0, free_transfers=1, max_hits=0)
        before, free = set(start.squads["GW1"]), 1
        for week in weeks:
            out, new = plan.transfers[week]
            self.assertEqual(set(plan.squads[week]), (before - set(out)) | set(new))
            self.assertLessEqual(len(new), free)
            self.assertEqual(plan.hits[week], 0)
            self.check_rules(players, plan.squads[week])
            before, free = set(plan.squads[week]), min(5, free - len(new) + 1)

    def test_a_big_gain_is_worth_a_hit_but_a_small_one_is_not(self):
        players, weeks = make_players()
        week = weeks[:1]
        squad = optimise(players, week, bank=85).squads["GW1"]
        for boost, expected in [(1.0, 0), (30.0, 1)]:
            changed = players.copy()
            changed.loc[~changed["code"].isin(squad), "GW1"] = 0.0    # no other upgrades
            targets = [changed[(changed["pos"] == p) & ~changed["code"].isin(squad)].index[0]
                       for p in (3, 4)]
            top = changed["GW1"].where(changed["code"].isin(squad)).min()
            changed.loc[targets, "GW1"] = top + boost
            plan = optimise(changed, week, squad, bank=20, free_transfers=1, max_hits=1)
            self.assertEqual(plan.hits["GW1"], expected)

    def test_locked_and_excluded_players(self):
        players, weeks = make_players()
        plain = optimise(players, weeks[:1])
        star = plain.captains["GW1"]
        weak = int(players.nsmallest(1, "GW1")["code"].iloc[0])
        plan = optimise(players, weeks[:1], locked=[weak], excluded=[star])
        self.assertIn(weak, plan.squads["GW1"])
        self.assertNotIn(star, plan.squads["GW1"])

    def test_best_squad_rates_about_100(self):
        players, weeks = make_players()
        best = optimise(players, weeks[:1])
        result = rate_team(players, weeks[:1], best.squads["GW1"], best.bank)
        self.assertAlmostEqual(result["score"], 100, delta=1)

    def test_impossible_budget_is_reported(self):
        players, weeks = make_players()
        with self.assertRaises(ValueError):
            optimise(players, weeks[:1], bank=30)


class Scoring(unittest.TestCase):
    def test_floor_expectation(self):
        # P(2 or 3 conceded) counts once, 4 or 5 twice, and so on.
        rng = np.random.default_rng(0)
        for rate in (0.5, 1.5, 3.0):
            simulated = (rng.poisson(rate, 400_000) // 2).mean()
            self.assertAlmostEqual(_floor_expectation([rate], 2)[0], simulated, places=2)

    def test_autosubs_and_vice_captain(self):
        players, _ = make_players()
        squad = pd.concat([players[players["pos"] == p].head(n) for p, n in SQUAD_SHAPE.items()])
        xi, captain, vice, bench = pick_team(squad, "GW1")
        plan = Plan(["GW1"], {}, {"GW1": xi}, {"GW1": captain}, {"GW1": vice}, {"GW1": bench})
        results = {"points": dict.fromkeys(squad["code"], 2),
                   "minutes": dict.fromkeys(squad["code"], 90),
                   "pos": squad.set_index("code")["pos"].to_dict()}
        self.assertEqual(actual_points(plan, "GW1", results), 24)
        results["minutes"][captain] = 0
        results["points"][captain] = 0
        self.assertEqual(actual_points(plan, "GW1", results), 24)   # a sub and the vice step in


class FplRules(unittest.TestCase):
    def test_selling_price(self):
        self.assertEqual(fpl_api.selling_price(50, 53), 51)
        self.assertEqual(fpl_api.selling_price(50, 47), 47)

    def test_free_transfers(self):
        weeks = [{"event": g, "event_transfers": n} for g, n in
                 [(1, 0), (2, 0), (3, 1), (4, 8), (5, 0)]]
        self.assertEqual(fpl_api.free_transfers(weeks[:2], []), 2)
        chips = [{"name": "wildcard", "event": 4}]
        self.assertEqual(fpl_api.free_transfers(weeks, chips), 3)
        rest = [{"event": g, "event_transfers": 0} for g in range(1, 12)]
        self.assertEqual(fpl_api.free_transfers(rest, []), 5)

    def test_free_hit_squad_is_not_carried_over(self):
        replies = {
            "entry/7/": {"name": "Test FC"},
            "entry/7/history/": {"current": [{"event": 1, "event_transfers": 0},
                                             {"event": 2, "event_transfers": 0},
                                             {"event": 3, "event_transfers": 9}],
                                 "chips": [{"name": "freehit", "event": 3}]},
            "entry/7/event/2/picks/": {"picks": [{"element": 1}, {"element": 2}],
                                       "entry_history": {"bank": 15}},
            "bootstrap-static/": {"elements": [
                {"id": 1, "now_cost": 60, "cost_change_start": 4},
                {"id": 2, "now_cost": 55, "cost_change_start": 0}]},
            "entry/7/transfers/": [
                {"event": 2, "time": "b", "element_in": 2, "element_in_cost": 50},
                {"event": 3, "time": "c", "element_in": 1, "element_in_cost": 59}]}
        with patch.object(fpl_api, "_get", replies.__getitem__):
            team = fpl_api.load_team(7, 3)
        self.assertEqual(team.player_ids, [1, 2])
        self.assertEqual(team.sell_prices, {1: 5.8, 2: 5.2})
        self.assertEqual((team.bank, team.free_transfers), (1.5, 2))

    def test_return_date_rolls_into_the_new_year(self):
        news = pd.Series(["Knee injury - Expected back 16 Jan", "Suspended until 28 Dec", None])
        dates = data._parse_return(news, pd.Timestamp("2026-12-26", tz="UTC"))
        self.assertEqual([str(d)[:10] for d in dates], ["2027-01-16", "2026-12-28", "NaT"])


class Updates(unittest.TestCase):
    def run_refresh(self, local_time, table=b"new", digest=None, broken=False):
        def get(name):
            if broken:
                raise OSError("offline")
            return {"predictions.csv": table, "predictions.json": json.dumps(
                {"generated": "2026-12-24T08:00:00+00:00",
                 "sha256": digest or updates.checksum(table)}).encode()}.get(name, b"{}")

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            if local_time:
                (folder / "predictions.csv").write_bytes(b"old")
                (folder / "predictions.json").write_text(json.dumps({"generated": local_time}))
            with patch.object(updates, "OUTPUT_DIR", folder), patch.object(updates, "_get", get):
                message = updates.refresh()
            path = folder / "predictions.csv"
            return message, path.read_bytes() if path.exists() else None

    def test_downloads_only_newer_forecasts(self):
        self.assertEqual(self.run_refresh(None), (None, b"new"))
        self.assertEqual(self.run_refresh("2026-12-23T08:00:00+00:00"), (None, b"new"))
        self.assertEqual(self.run_refresh("2026-12-24T09:00:00+00:00"), (None, b"old"))

    def test_problems_keep_the_old_forecast(self):
        for settings in ({"broken": True}, {"digest": "mismatch"}):
            message, table = self.run_refresh("2026-12-23T08:00:00+00:00", **settings)
            self.assertTrue(message)
            self.assertEqual(table, b"old")


if __name__ == "__main__":
    unittest.main()
