"""Settings shared by every module. Update SEASON each summer."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "output"

# Where GitHub Actions publishes forecasts (the fpl-data branch of this repository)
FORECAST_URL = "https://raw.githubusercontent.com/MsegalLeeds/ML-AI/fpl-data"

SEASON = 2026                        # 2026 means 2026/27
PAST_SEASONS = [2022, 2023, 2024, 2025]
CORE_SEASONS = [2025, 2026]          # seasons with pre-deadline injury news

GK, DEF, MID, FWD = 1, 2, 3, 4
POSITIONS = {GK: "GK", DEF: "DEF", MID: "MID", FWD: "FWD"}

# FPL 2026/27 scoring
GOAL_POINTS = {GK: 10, DEF: 6, MID: 5, FWD: 4}
CLEAN_SHEET_POINTS = {GK: 4, DEF: 4, MID: 1, FWD: 0}
ASSIST_POINTS = 3
DEFCON_THRESHOLD = {DEF: 10, MID: 12, FWD: 12}   # goalkeepers cannot earn it
DEFCON_POINTS = 2

# Squad rules
SQUAD_SHAPE = {GK: 2, DEF: 5, MID: 5, FWD: 3}
XI_MIN = {GK: 1, DEF: 3, MID: 2, FWD: 1}
XI_MAX = {GK: 1, DEF: 5, MID: 5, FWD: 3}
MAX_PER_CLUB = 3
BUDGET = 100.0
HIT_COST = 4
MAX_FREE_TRANSFERS = 5
HORIZON = 6                          # gameweeks forecast ahead


def season_name(year, short=True):
    """2026 -> '2026-27' (vaastav) or '2026-2027' (FPL-Core-Insights)."""
    return f"{year}-{(year + 1) % 100:02d}" if short else f"{year}-{year + 1}"
