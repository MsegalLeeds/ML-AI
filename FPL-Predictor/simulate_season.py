"""Play a past season with the model making every decision, without using chips."""
import argparse
import json

import numpy as np
import pandas as pd

import data
from backtest import HORIZONS, prepare
from config import BUDGET, GK, OUTPUT_DIR, SEASON, XI_MIN
from optimizer import optimise
from player_model import PlayerModel

LOOKAHEAD = 5


def actual_points(plan, week, results):
    """Official-style scoring with automatic substitutions and vice-captain."""
    points, minutes, pos = results["points"], results["minutes"], results["pos"]
    xi = list(plan.lineups[week])
    played = lambda c: minutes.get(c, 0) > 0
    for sub in plan.bench[week]:
        if not played(sub):
            continue
        for out in [c for c in xi if not played(c)]:
            trial = [sub if c == out else c for c in xi]
            counts = pd.Series([pos[c] for c in trial]).value_counts()
            same_keeper = (pos[sub] == GK) == (pos[out] == GK)
            if same_keeper and all(counts.get(p, 0) >= k for p, k in XI_MIN.items()):
                xi = trial
                break
    captain = plan.captains[week] if played(plan.captains[week]) else plan.vices[week]
    return sum(points.get(c, 0) for c in xi) + points.get(captain, 0)


def run(season=SEASON, refit_every=4, column="xp", table=None):
    if table is None:
        _, table, _ = prepare()
    rows = table[table["season"] == season]
    squad, bank, free, bought, model, log = None, BUDGET, 1, {}, None, []
    for i, (asof, now) in enumerate(rows.groupby("asof")):
        gw = int(now.loc[now["horizon"] == 1, "gw"].iloc[0])
        if column == "xp":
            if i % refit_every == 0:
                model = PlayerModel().fit(table[table["target_week"] < asof])
            now = now.assign(xp=model.predict(now)["xp"])
        now = now[now["horizon"] <= LOOKAHEAD]
        wide = now.pivot_table(index="code", columns="horizon", values=column, aggfunc="sum",
                               fill_value=0.0)
        weeks = [f"h{h}" for h in wide.columns]
        wide.columns = weeks
        info = now.sort_values("horizon").groupby("code")[["pos", "team", "price", "web_name"]].first()
        players = info.join(wide).reset_index()
        price = players.set_index("code")["price"].to_dict()

        sell = {}
        if squad:
            for code in squad:             # players who left the league keep their last price
                current = price.get(code, bought[code])
                gain = current - bought[code]
                sell[code] = round(bought[code] + (np.floor(gain * 5 + 1e-6) / 10 if gain > 0
                                                   else gain), 1)
            gone = squad - set(price)
            if gone:
                extra = last[last["code"].isin(gone)].reindex(columns=players.columns)
                extra[weeks] = 0.0
                players = pd.concat([players, extra], ignore_index=True)
        plan = optimise(players, weeks, squad, bank, sell, free, seconds=20, gap=0.005)
        out, new = plan.transfers["h1"]
        last = players
        first = squad is None
        squad, bank = set(plan.squads["h1"]), plan.bank
        bought = {c: price[c] if c in new else bought[c] for c in squad}
        hits = plan.hits["h1"]
        free = 1 if first else min(5, free - len(new) + hits + 1)

        actual = rows[(rows["horizon"] == 1) & (rows["gw"] == gw)].groupby("code").agg(
            points=("total_points", "sum"), minutes=("minutes", "sum"))
        results = {"points": actual["points"].to_dict(), "minutes": actual["minutes"].to_dict(),
                   "pos": players.set_index("code")["pos"].to_dict()}
        scored = actual_points(plan, "h1", results) - 4 * hits
        names = players.set_index("code")["web_name"]
        log.append({"gw": gw, "points": int(scored), "expected": round(plan.expected["h1"], 1),
                    "hits": hits, "in": ", ".join(names[new]) if not first else "(first squad)",
                    "out": ", ".join(names[out]), "captain": names[plan.captains["h1"]]})
    log = pd.DataFrame(log)
    average = data._summaries(season).set_index("id")["average_entry_score"]
    log["average_manager"] = log["gw"].map(average)
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=int, default=SEASON)
    season = parser.parse_args().season
    log = run(season)
    print(log.to_string(index=False))
    print(json.dumps({"model": int(log["points"].sum()),
                      "average_manager": int(log["average_manager"].sum())}))
    OUTPUT_DIR.mkdir(exist_ok=True)
    log.to_csv(OUTPUT_DIR / f"simulation_{season}.csv", index=False)
