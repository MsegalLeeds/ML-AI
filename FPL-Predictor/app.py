import json

import pandas as pd
import streamlit as st

from config import BUDGET, OUTPUT_DIR, POSITIONS, SQUAD_SHAPE
from fpl_api import FPLError, load_team
from optimizer import optimise, pick_team, rate_team
from predict import META, PREDICTIONS, wide
from updates import refresh

st.set_page_config(page_title="FPL Predictor", layout="wide")

PARTS = {"pts_appearance": "Appearance", "pts_goals": "Goals", "pts_assists": "Assists",
         "pts_clean_sheet": "Clean sheet", "pts_saves": "Saves",
         "pts_defcon": "Defensive contribution", "pts_bonus": "Bonus",
         "pts_conceded": "Goals conceded", "pts_cards": "Cards"}


@st.cache_data
def load(version):
    predictions = pd.read_csv(PREDICTIONS)
    table, weeks = wide(predictions)
    return predictions, table, weeks, json.loads(META.read_text())


@st.cache_data(show_spinner="Planning...")
def cached_plan(version, weeks, squad, bank, sell, free, max_hits, locked, excluded):
    return optimise(load(version)[1], list(weeks), None if squad is None else set(squad), bank,
                    dict(sell), free, max_hits, locked, excluded, seconds=30, gap=0.005)


@st.cache_data(show_spinner="Rating your team...")
def cached_rating(version, weeks, squad, bank, sell):
    return rate_team(load(version)[1], list(weeks), set(squad), bank, dict(sell))


@st.cache_data(ttl=900, show_spinner="Checking for new forecasts...")
def check_for_updates():
    return refresh()


problem = check_for_updates()
if problem:
    st.info(problem)
if not PREDICTIONS.exists() or not META.exists():
    st.error("No forecasts yet. Run this first:")
    st.code("python predict.py")
    st.stop()

VERSION = PREDICTIONS.stat().st_mtime_ns
predictions, players, WEEKS, meta = load(VERSION)
label = {r.code: f"{r.web_name} ({r.club}, £{r.price:.1f}m)" for r in players.itertuples()}
name = players.set_index("code")["web_name"].to_dict()
deadline = pd.Timestamp(meta["deadline"]).tz_convert("Europe/London")

st.title("FPL Predictor")
st.caption(f"{meta['season']} | Next: GW{meta['next_gw']}, deadline {deadline:%a %d %b %H:%M} | "
           f"Results through GW{meta['data_through_gw']} | "
           f"Updated {pd.Timestamp(meta['generated']).tz_convert('Europe/London'):%a %d %b %H:%M}")
if pd.Timestamp.now(tz="UTC") > pd.Timestamp(meta["deadline"]):
    st.warning("This deadline has passed. New forecasts arrive automatically once the gameweek "
               "has finished.")


def show_team(codes, week, captain=None, vice=None):
    rows = players.set_index("code").loc[codes]
    fixture = predictions[predictions["gw"] == int(week[2:])].groupby("code")["fixture"].agg(", ".join)
    st.dataframe(pd.DataFrame({
        "Pos": rows["pos"].map(POSITIONS),
        "Player": [n + (" (C)" if c == captain else " (VC)" if c == vice else "")
                   for c, n in rows["web_name"].items()],
        "Club": rows["club"], "Fixture": fixture.reindex(rows.index).fillna("No game"),
        "Points": rows[week].round(1), "News": rows["news"].fillna("")}),
        hide_index=True, width="stretch")


def show_plan(plan):
    tabs = st.tabs(plan.weeks)
    for tab, week in zip(tabs, plan.weeks):
        with tab:
            a, b = st.columns(2)
            a.metric("Projected points", f"{plan.expected[week] - 4 * plan.hits[week]:.1f}",
                     help="Starting XI plus captain, after any points hit.")
            b.metric("Points hit", -4 * plan.hits[week])
            show_team(plan.lineups[week], week, plan.captains[week], plan.vices[week])
            st.caption("Bench, in order")
            show_team(plan.bench[week], week)


points_tab, team_tab, compare_tab, build_tab, accuracy_tab = st.tabs(
    ["Predicted points", "My team", "Compare players", "Wildcard / Free Hit", "Accuracy"])

# ------------------------------------------------------------ predicted points
with points_tab:
    c1, c2, c3, c4 = st.columns(4)
    positions = c1.multiselect("Position", list(POSITIONS.values()))
    clubs = c2.multiselect("Club", sorted(players["club"].unique()))
    limit = c3.slider("Maximum price", 3.5, 16.0, 16.0, 0.5, format="£%.1fm")
    search = c4.text_input("Search player")
    view = players.assign(Total=players[WEEKS].sum(axis=1), Pos=players["pos"].map(POSITIONS))
    view = view[view["price"] <= limit]
    if positions:
        view = view[view["Pos"].isin(positions)]
    if clubs:
        view = view[view["club"].isin(clubs)]
    if search:
        view = view[view["web_name"].str.contains(search, case=False, regex=False)]
    view["Per £m"] = view["Total"] / view["price"]
    view["news"] = view["news"].fillna("")
    st.dataframe(
        view.sort_values(WEEKS[0], ascending=False)[
            ["web_name", "Pos", "club", "price", *WEEKS, "Total", "Per £m", "selected_by_percent",
             "news"]].round(2).rename(columns={
                 "web_name": "Player", "club": "Club", "price": "£m",
                 "selected_by_percent": "Owned %", "news": "News"}),
        hide_index=True, width="stretch", height=560,
        column_config={c: st.column_config.NumberColumn(format="%.1f")
                       for c in ["£m", *WEEKS, "Total", "Per £m", "Owned %"]})

# ------------------------------------------------------------ my team
with team_tab:
    left, right = st.columns([2, 3])
    with left.form("import"):
        team_id = st.text_input("FPL team ID", help="The number in the address bar on your FPL "
                                                    "Points page: /entry/NUMBER/event/...")
        if st.form_submit_button("Load my team", type="primary"):
            try:
                if not team_id.strip().isdigit():
                    raise FPLError("The team ID is a number, for example 123456.")
                team = load_team(team_id.strip(), meta["data_through_gw"])
                codes = players.set_index("player_id")["code"]
                known = [i for i in team.player_ids if i in codes.index]
                st.session_state["squad"] = [int(codes[i]) for i in known]
                st.session_state["bank"] = float(team.bank)
                st.session_state["free"] = int(team.free_transfers)
                st.session_state["sell"] = {int(codes[i]): team.sell_prices[i] for i in known}
                if len(known) < 15:
                    st.warning("Some of your players have left the league. Add replacements.")
            except FPLError as exc:
                st.error(str(exc))
    right.caption("FPL only publishes squads as they stood at the last deadline. If you have "
                  "already made transfers this week, edit the squad below.")
    squad = right.multiselect("Your 15 players", list(label), format_func=label.get, key="squad",
                              max_selections=15)
    st.session_state.setdefault("bank", 0.0)
    st.session_state.setdefault("free", 1)
    c1, c2, c3 = st.columns(3)
    bank = c1.number_input("Money in the bank (£m)", 0.0, 50.0, step=0.1, key="bank")
    free = c2.number_input("Free transfers", 1, 5, key="free")
    hits = c3.number_input("Most extra transfers per week (−4 each)", 0, 3, 1)

    shape = players[players["code"].isin(squad)]["pos"].value_counts().to_dict()
    if shape != SQUAD_SHAPE:
        have = ", ".join(f"{shape.get(p, 0)}/{n} {POSITIONS[p]}" for p, n in SQUAD_SHAPE.items())
        st.info(f"Load your team or pick 15 players to continue. So far: {have}.")
    else:
        sell = tuple(sorted((c, v) for c, v in st.session_state.get("sell", {}).items()
                            if c in squad))
        chosen = tuple(sorted(squad))
        rating = cached_rating(VERSION, tuple(WEEKS), chosen, bank, sell)
        c1, c2, c3 = st.columns(3)
        c1.metric("Team rating", f"{rating['score']:.0f} / 100",
                  help="Your projected points as a share of the best squad the same money buys.")
        c2.metric(f"{WEEKS[0]} projection", f"{rating['mine'][WEEKS[0]]:.1f}")
        c3.metric(f"Next {len(WEEKS)} gameweeks", f"{sum(rating['mine'].values()):.1f}")

        st.subheader(f"Best team for {WEEKS[0]}")
        own = players[players["code"].isin(squad)]
        xi, captain, vice, bench = pick_team(own, WEEKS[0])
        show_team(xi, WEEKS[0], captain, vice)
        st.caption("Bench, in order")
        show_team(bench, WEEKS[0])

        st.subheader("Transfer plan")
        c1, c2 = st.columns(2)
        keep = c1.multiselect("Never sell this week", squad, format_func=label.get)
        avoid = c2.multiselect("Never buy", [c for c in label if c not in squad],
                               format_func=label.get)
        try:
            plan = cached_plan(VERSION, tuple(WEEKS), chosen, bank, sell, int(free), int(hits),
                               tuple(keep), tuple(avoid))
            moves = []
            for week in plan.weeks:
                out, new = plan.transfers[week]
                moves.append({"Gameweek": week,
                              "Sell": ", ".join(name[c] for c in out) or "Save the transfer",
                              "Buy": ", ".join(name[c] for c in new),
                              "Hit": -4 * plan.hits[week], "Captain": name[plan.captains[week]]})
            st.dataframe(pd.DataFrame(moves), hide_index=True, width="stretch")
            st.caption("Only act on the first row. Re-run it each week, as later moves will "
                       "change with form and injuries.")
            with st.expander("Line-ups after these transfers"):
                show_plan(plan)
        except ValueError as exc:
            st.error(str(exc))

        st.subheader("Chip values")
        chips = []
        for week in WEEKS:
            lineup, top, _, spare = pick_team(own, week)
            value = own.set_index("code")[week]
            chips.append({"Gameweek": week, "Triple Captain": round(value[top], 1),
                          "On": name[top], "Bench Boost": round(value[spare].sum(), 1)})
        st.dataframe(pd.DataFrame(chips), hide_index=True, width="stretch")
        st.caption("Extra points each chip is projected to add with your current squad.")

# ------------------------------------------------------------ compare
with compare_tab:
    best = players.nlargest(2, WEEKS[0])["code"].tolist()
    picked = st.multiselect("Players", list(label), default=best, format_func=label.get,
                            max_selections=5)
    if picked:
        chart = players.set_index("code").loc[picked, WEEKS].T
        chart.columns = [f"{name[c]} ({club})" for c, club in
                         zip(picked, players.set_index("code").loc[picked, "club"])]
        chart.index.name = "Gameweek"
        st.line_chart(chart, y_label="Predicted points")
        week = st.selectbox("Breakdown for", WEEKS)
        rows = predictions[predictions["gw"].eq(int(week[2:])) & predictions["code"].isin(picked)]
        if rows.empty:
            st.info("None of these players has a game that week.")
        else:
            rows = rows.assign(Player=rows["web_name"] + " v " + rows["fixture"])
            detail = rows.set_index("Player")[[*PARTS, "xp"]].rename(
                columns={**PARTS, "xp": "Total"}).T.round(2)
            st.dataframe(detail, width="stretch")
            odds = rows.set_index("Player")[["p_play", "p_60", "p_clean_sheet", "p_defcon"]] * 100
            st.dataframe(odds.rename(columns={
                "p_play": "Plays %", "p_60": "60+ minutes %", "p_clean_sheet": "Clean sheet %",
                "p_defcon": "Defensive contribution %"}).T.round(0), width="stretch")

# ------------------------------------------------------------ wildcard
with build_tab:
    st.write("Build the best squad from scratch. Use one gameweek for a Free Hit, or several "
             "for a Wildcard.")
    with st.form("build"):
        c1, c2 = st.columns(2)
        money = c1.number_input("Budget (£m)", 80.0, 120.0, BUDGET, 0.1)
        length = c2.slider("Gameweeks to plan for", 1, len(WEEKS), len(WEEKS))
        must = st.multiselect("Must include", list(label), format_func=label.get)
        never = st.multiselect("Leave out", list(label), format_func=label.get)
        build = st.form_submit_button("Build squad", type="primary")
    if build:
        try:
            show_plan(cached_plan(VERSION, tuple(WEEKS[:length]), None, money, (), 1, 0,
                                  tuple(must), tuple(never)))
        except ValueError as exc:
            st.error(str(exc))

# ------------------------------------------------------------ accuracy
with accuracy_tab:
    files = sorted(OUTPUT_DIR.glob("backtest_*.json"), reverse=True)
    if not files:
        st.info("No backtest yet. Run this to measure the forecasts on past gameweeks:")
        st.code("python backtest.py")
    for file in files:
        year = int(file.stem.split("_")[1])
        st.subheader(f"{year}/{(year + 1) % 100:02d}, one gameweek ahead")
        result = pd.DataFrame(json.loads(file.read_text())).T.rename(
            index={"xp": "This model", "last5_points": "Average of last five",
                   "fpl_forecast": "FPL's own forecast"},
            columns={"rmse_regulars": "Typical error (RMSE)", "mae_regulars": "Average miss",
                     "rank_correlation": "Ranking skill",
                     "top20_average_points": "Points per top-20 pick"})
        st.dataframe(result[["Typical error (RMSE)", "Average miss", "Ranking skill",
                             "Points per top-20 pick"]].round(2), width="stretch")
    if files:
        st.caption("Each gameweek was forecast using only earlier results. Lower error is better; "
                   "higher ranking skill (0 to 1) and top-20 points are better. Errors cover "
                   "players averaging 30+ minutes over their last three gameweeks.")
