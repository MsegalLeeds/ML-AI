"""Choose squads and transfers with integer programming (SciPy's HiGHS solver).

Forecast format: one row per player with `code`, `pos`, `team`, `price` and one
expected-points column per gameweek.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from config import (BUDGET, GK, HIT_COST, MAX_FREE_TRANSFERS, MAX_PER_CLUB, SQUAD_SHAPE, XI_MAX,
                    XI_MIN)

BENCH_WEIGHT = {True: 0.03, False: 0.12}     # goalkeeper, outfield: chance a sub is used
WEEK_DISCOUNT = 0.9                          # later forecasts are less reliable
SAVED_TRANSFER_VALUE = 1.25                  # points assumed for each banked transfer
CANDIDATES = {1: 10, 2: 24, 3: 26, 4: 16}


@dataclass
class Plan:
    weeks: list
    squads: dict                              # gameweek -> 15 codes
    lineups: dict                             # gameweek -> 11 codes
    captains: dict
    vices: dict
    bench: dict                               # gameweek -> 4 codes in substitution order
    transfers: dict = field(default_factory=dict)   # gameweek -> (out codes, in codes)
    hits: dict = field(default_factory=dict)
    bank: float = 0.0
    expected: dict = field(default_factory=dict)    # XI plus captain, before hits


def shortlist(players, weeks, keep=(), exclude=()):
    """Drop players who could not plausibly be picked, so the solver is fast."""
    total = players[weeks].sum(axis=1)
    chosen = set(keep)
    for pos, n in CANDIDATES.items():
        group = players[players["pos"] == pos]
        chosen |= set(group.loc[total[group.index].nlargest(n).index, "code"])
        chosen |= set(group.loc[(total[group.index] / group["price"]).nlargest(n // 2).index, "code"])
        chosen |= set(group.nsmallest(4, "price")["code"])
    chosen -= set(exclude) - set(keep)
    return players[players["code"].isin(chosen)].reset_index(drop=True)


class _Problem:
    """Collects variables and sparse constraints for scipy.optimize.milp."""

    def __init__(self):
        self.cost, self.upper, self.lower, self.integer = [], [], [], []
        self.r, self.c, self.v, self.lo, self.hi = [], [], [], [], []

    def add(self, n, cost=0.0, lower=0.0, upper=1.0, integer=1):
        start = len(self.cost)
        self.cost += list(np.broadcast_to(cost, n).astype(float))
        self.lower += [lower] * n
        self.upper += [upper] * n
        self.integer += [integer] * n
        return np.arange(start, start + n)

    def constrain(self, terms, low=-np.inf, high=np.inf):
        row = len(self.lo)
        for index, value in terms:
            index = np.atleast_1d(index)
            self.r += [row] * len(index)
            self.c += list(index)
            self.v += list(np.broadcast_to(value, len(index)).astype(float))
        self.lo.append(low)
        self.hi.append(high)

    def solve(self, seconds, gap):
        A = coo_matrix((self.v, (self.r, self.c)), shape=(len(self.lo), len(self.cost))).tocsr()
        result = milp(np.array(self.cost), integrality=np.array(self.integer),
                      bounds=Bounds(self.lower, self.upper),
                      constraints=LinearConstraint(A, self.lo, self.hi),
                      options={"time_limit": seconds, "mip_rel_gap": gap})
        if result.x is None:
            raise ValueError(f"No valid squad found: {result.message}")
        return result.x


def optimise(players, weeks, squad=None, bank=None, sell_prices=None, free_transfers=1,
             max_hits=1, locked=(), excluded=(), hold=False,
             seconds=30, gap=0.002):
    """Plan squads for `weeks` (forecast column names).

    squad=None builds from scratch with `bank` (default 100.0) to spend, which
    is also the answer for a Wildcard, or for a Free Hit with a single week.
    hold=True keeps the first squad for every week, with no later transfers.
    """
    if not weeks:
        raise ValueError("Choose at least one gameweek.")
    if players["code"].duplicated().any():
        raise ValueError("Each player must appear once in the forecast table.")
    fresh = squad is None
    squad = set() if fresh else set(squad)
    bank = (BUDGET if fresh else 0.0) if bank is None else float(bank)
    if not fresh:
        unknown = squad - set(players["code"])
        if len(squad) != 15 or unknown:
            raise ValueError(f"The squad needs 15 known players; got {len(squad)}, "
                             f"{len(unknown)} not in the forecasts.")
    pool = shortlist(players, weeks, squad | set(locked), excluded)
    n, codes = len(pool), pool["code"].to_numpy()
    buy = pool["price"].to_numpy(float)
    sell = np.array([(sell_prices or {}).get(c, p) for c, p in zip(codes, buy)])
    is_gk = (pool["pos"] == GK).to_numpy()
    owned = np.isin(codes, list(squad)).astype(float)
    bench_weight = np.where(is_gk, BENCH_WEIGHT[True], BENCH_WEIGHT[False])

    p, v = _Problem(), []
    for t, week in enumerate(weeks):
        xp, d = pool[week].to_numpy(float), WEEK_DISCOUNT ** t
        v.append({
            "own": p.add(n, -d * bench_weight * xp),
            "start": p.add(n, -d * (1 - bench_weight) * xp),
            "captain": p.add(n, -d * xp),
            "in": p.add(n, 1e-4), "out": p.add(n, 1e-4),
            "hits": p.add(1, d * HIT_COST, 0, 15 if fresh and t == 0 else max_hits),
            "ft": p.add(1, 0.0, 0, MAX_FREE_TRANSFERS),
            "bank": p.add(1, 0.0, 0, np.inf, integer=0)})
    final_ft = p.add(1, -SAVED_TRANSFER_VALUE * WEEK_DISCOUNT ** len(weeks), 0, MAX_FREE_TRANSFERS)

    for t, x in enumerate(v):
        for pos, count in SQUAD_SHAPE.items():
            at = np.flatnonzero(pool["pos"] == pos)
            p.constrain([(x["own"][at], 1)], count, count)
            p.constrain([(x["start"][at], 1)], XI_MIN[pos], XI_MAX[pos])
        for _, at in pool.groupby("team").indices.items():
            if len(at) > MAX_PER_CLUB:
                p.constrain([(x["own"][at], 1)], high=MAX_PER_CLUB)
        p.constrain([(x["start"], 1)], 11, 11)
        p.constrain([(x["captain"], 1)], 1, 1)
        for i in range(n):
            p.constrain([(x["start"][i], 1), (x["own"][i], -1)], high=0)
            p.constrain([(x["captain"][i], 1), (x["start"][i], -1)], high=0)
            change = [(x["own"][i], 1), (x["in"][i], -1), (x["out"][i], 1)]
            if t:
                p.constrain(change + [(v[t - 1]["own"][i], -1)], 0, 0)
            else:
                p.constrain(change, owned[i], owned[i])
            p.constrain([(x["in"][i], 1), (x["out"][i], 1)], high=0 if hold and t else 1)
        # Money: bank after = bank before + sales - purchases.
        money = [(x["bank"], 1), (x["in"], buy), (x["out"], -sell)]
        if t:
            p.constrain(money + [(v[t - 1]["bank"], -1)], 0, 0)
        else:
            p.constrain(money, bank, bank)
        # Transfers used beyond the free ones cost 4 points; the rest roll over.
        later = v[t + 1]["ft"] if t + 1 < len(v) else final_ft
        if fresh and t == 0:
            p.constrain([(x["ft"], 1)], 0, 0)
            p.constrain([(x["hits"], 1)], 0, 0)
            p.constrain([(later, 1)], 0, 1)
        else:
            if t == 0:
                p.constrain([(x["ft"], 1)], free_transfers, free_transfers)
            p.constrain([(x["in"], 1), (x["ft"], -1), (x["hits"], -1)], high=0)
            p.constrain([(later, 1), (x["ft"], -1), (x["in"], 1), (x["hits"], -1)], high=1)
    for code in locked:
        p.constrain([(v[0]["own"][np.flatnonzero(codes == code)], 1)], 1, 1)

    solution = p.solve(seconds, gap)
    pick = lambda index: [int(c) for c in codes[solution[index] > 0.5]]
    plan = Plan(list(weeks), {}, {}, {}, {}, {}, bank=round(max(0.0, float(solution[v[0]["bank"]][0])), 1))
    for x, week in zip(v, weeks):
        value = pool.set_index("code")[week]
        plan.squads[week] = pick(x["own"])
        plan.lineups[week], plan.captains[week], plan.vices[week], plan.bench[week] = pick_team(
            pool[pool["code"].isin(plan.squads[week])], week)
        plan.expected[week] = float(value[plan.lineups[week]].sum() + value[plan.captains[week]])
        plan.transfers[week] = (pick(x["out"]), pick(x["in"]))
        plan.hits[week] = int(round(solution[x["hits"]][0]))
    return plan


def pick_team(squad, week):
    """Best legal XI, captain, vice-captain and bench order for one gameweek."""
    ranked = squad.sort_values(week, ascending=False)
    if ranked["pos"].value_counts().to_dict() != SQUAD_SHAPE:
        raise ValueError("A squad needs 2 GK, 5 DEF, 5 MID and 3 FWD.")
    chosen = [c for pos, k in XI_MIN.items() for c in ranked.loc[ranked["pos"] == pos, "code"][:k]]
    counts = dict(XI_MIN)
    for row in ranked.itertuples():
        if len(chosen) == 11:
            break
        if row.code not in chosen and counts[row.pos] < XI_MAX[row.pos]:
            chosen.append(row.code)
            counts[row.pos] += 1
    order = ranked[ranked["code"].isin(chosen)]["code"].tolist()
    rest = ranked[~ranked["code"].isin(chosen)]
    bench = rest[rest["pos"] == GK]["code"].tolist() + rest[rest["pos"] != GK]["code"].tolist()
    return order, order[0], order[1], bench


def rate_team(players, weeks, squad, bank=0.0, sell_prices=None):
    """Projected points of a squad compared with the best one the same money buys."""
    value = (sum((sell_prices or {}).get(r.code, r.price)
                 for r in players[players["code"].isin(squad)].itertuples()) + bank)
    best = optimise(players, weeks, bank=value, hold=True, seconds=20, gap=0.005)
    own = players[players["code"].isin(squad)]
    mine = {}
    for week in weeks:
        xi, captain, _, _ = pick_team(own, week)
        points = own.set_index("code")[week]
        mine[week] = float(points[xi].sum() + points[captain])
    ideal = {w: float(best.expected[w]) for w in weeks}
    return {"score": round(100 * sum(mine.values()) / max(sum(ideal.values()), 1e-9), 1),
            "mine": mine, "ideal": ideal, "best": best}
