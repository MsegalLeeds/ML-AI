"""Read a manager's public squad from the official FPL website."""
import json
import urllib.error
import urllib.request
from dataclasses import dataclass

URL = "https://fantasy.premierleague.com/api"


class FPLError(ValueError):
    """A problem worth showing to the user."""


def _get(path):
    request = urllib.request.Request(f"{URL}/{path}", headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise FPLError("No FPL team found with that ID.") from exc
        raise FPLError(f"The FPL site returned an error ({exc.code}). It is often closed "
                       "around deadlines.") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise FPLError("Could not reach the FPL site.") from exc


@dataclass
class Team:
    name: str
    player_ids: list
    bank: float
    free_transfers: int
    sell_prices: dict                    # player_id -> price
    chips_used: list


def selling_price(bought, now):
    """FPL returns half of any rise, rounded down to 0.1. Prices in tenths."""
    return now if now <= bought else bought + (now - bought) // 2


def free_transfers(weeks, chips):
    """Free transfers available now, replayed from the season so far."""
    chip_weeks = {c["event"] for c in chips if c["name"] in ("wildcard", "freehit")}
    available = 0
    for i, week in enumerate(weeks):
        if i == 0:
            available = 1                # the first squad is free to build
        elif week["event"] not in chip_weeks:
            available = min(5, max(0, available - week["event_transfers"]) + 1)
    return max(1, available)


def load_team(team_id, gw):
    """Squad as it stood after gameweek `gw`. Later transfers are not public."""
    entry = _get(f"entry/{int(team_id)}/")
    record = _get(f"entry/{int(team_id)}/history/")
    if not record["current"]:
        raise FPLError("That team has not played a gameweek yet.")
    chips = record.get("chips", [])
    free_hit = {c["event"] for c in chips if c["name"] == "freehit"}
    squad_gw = gw - 1 if gw in free_hit and gw > 1 else gw   # free-hit squads do not carry over
    picks = _get(f"entry/{int(team_id)}/event/{squad_gw}/picks/")
    ids = [p["element"] for p in picks["picks"]]
    elements = {e["id"]: e for e in _get("bootstrap-static/")["elements"]}
    paid = {}
    for move in sorted(_get(f"entry/{int(team_id)}/transfers/"), key=lambda m: m["time"]):
        if move["event"] not in free_hit:
            paid[move["element_in"]] = move["element_in_cost"]
    prices = {}
    for i in ids:
        now = elements[i]["now_cost"]
        bought = paid.get(i, now - elements[i]["cost_change_start"])
        prices[i] = selling_price(bought, now) / 10
    return Team(entry["name"], ids, picks["entry_history"]["bank"] / 10,
                free_transfers(record["current"], chips), prices, [c["name"] for c in chips])
