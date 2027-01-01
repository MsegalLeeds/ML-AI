"""Fetch the forecasts that GitHub Actions publishes when new data arrives.

The workflow in .github/workflows/fpl-forecasts.yml stores them on the
`fpl-data` branch. A newer forecast made on this computer is never replaced.
"""
import hashlib
import json
import os
import urllib.error
import urllib.request

import pandas as pd

from config import FORECAST_URL, OUTPUT_DIR, SEASON


def checksum(body):
    return hashlib.sha256(body).hexdigest()


def _get(name):
    with urllib.request.urlopen(f"{FORECAST_URL}/{name}", timeout=15) as response:
        return response.read()


def _save(name, body):
    """Replace a file in one step, so the app never reads half of it."""
    temporary = OUTPUT_DIR / f"{name}.tmp"
    temporary.write_bytes(body)
    os.replace(temporary, OUTPUT_DIR / name)


def refresh():
    """Download newer forecasts if there are any. Returns a problem to show, or None."""
    local = OUTPUT_DIR / "predictions.json"
    try:
        body = _get("predictions.json")
        remote = json.loads(body)
        if local.exists() and (OUTPUT_DIR / "predictions.csv").exists():
            mine = json.loads(local.read_text())
            if pd.Timestamp(mine["generated"]) >= pd.Timestamp(remote["generated"]):
                return None
        table = _get("predictions.csv")
        if checksum(table) != remote["sha256"]:
            return "New forecasts are still being published. Try again in a few minutes."
        OUTPUT_DIR.mkdir(exist_ok=True)
        _save("predictions.csv", table)
        _save("predictions.json", body)
        name = f"backtest_{SEASON}.json"
        try:
            _save(name, _get(name))
        except urllib.error.HTTPError:
            pass                                 # no accuracy report published yet
    except (OSError, ValueError, KeyError):
        return "Could not check for newer forecasts, so these may be out of date."
    return None
