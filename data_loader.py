"""
Fetches US Treasury yield data from FRED.
Falls back to the Treasury.gov XML feed if no FRED API key is set.
"""

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests

from config import FRED_API_KEY, TREASURY_SERIES, TENOR_MAP

logger = logging.getLogger(__name__)


def fetch_treasury_rates_fred() -> pd.DataFrame:
    """Pull latest Treasury constant maturity rates from FRED API."""
    if FRED_API_KEY == "YOUR_FRED_API_KEY_HERE":
        logger.warning("No FRED API key set — falling back to Treasury.gov")
        return fetch_treasury_rates_xml()

    from fredapi import Fred
    fred = Fred(api_key=FRED_API_KEY)

    today = datetime.now()
    start = today - timedelta(days=30)  # grab recent month

    rates = {}
    for label, series_id in TREASURY_SERIES.items():
        try:
            data = fred.get_series(series_id, start, today)
            data = data.dropna()
            if len(data) > 0:
                rates[label] = data.iloc[-1] / 100  # convert from pct to decimal
        except Exception as e:
            logger.warning(f"Failed to fetch {label} ({series_id}): {e}")

    if not rates:
        raise RuntimeError("Could not fetch any Treasury rates from FRED")

    logger.info(f"Fetched {len(rates)} Treasury rates from FRED")
    return _rates_to_df(rates)


def fetch_treasury_rates_xml() -> pd.DataFrame:
    """
    Backup: pull latest daily Treasury rates from Treasury.gov CSV feed.
    No API key needed. Falls back to a recent snapshot if the feed is
    unreachable (CI, firewalled envs, etc.).
    """
    year = datetime.now().year

    # try the CSV download first — most reliable public endpoint
    csv_url = (
        f"https://home.treasury.gov/resource-center/data-chart-center/"
        f"interest-rates/daily-treasury-rates.csv/all/{year}"
        f"?type=daily_treasury_yield_curve&field_tdr_date_value={year}"
        f"&page&_format=csv"
    )
    try:
        df = pd.read_csv(csv_url, timeout=10)
        last_row = df.iloc[-1]
        col_map = {
            "1 Mo": "1M", "3 Mo": "3M", "6 Mo": "6M",
            "1 Yr": "1Y", "2 Yr": "2Y", "3 Yr": "3Y",
            "5 Yr": "5Y", "7 Yr": "7Y", "10 Yr": "10Y",
            "20 Yr": "20Y", "30 Yr": "30Y",
        }
        rates = {}
        for col, label in col_map.items():
            if col in last_row.index and pd.notna(last_row[col]):
                rates[label] = float(last_row[col]) / 100
        if rates:
            logger.info("Loaded rates from Treasury.gov CSV feed")
            return _rates_to_df(rates)
    except Exception as e:
        logger.warning(f"Treasury.gov CSV feed unavailable: {e}")

    # second attempt — JSON API
    try:
        json_url = (
            "https://data.treasury.gov/feed.svc/"
            "DailyTreasuryYieldCurveRateData"
            f"?$filter=year(NEW_DATE)%20eq%20{year}"
            "&$orderby=NEW_DATE%20desc&$top=1&$format=json"
        )
        resp = requests.get(json_url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        entry = data["d"]["results"][0] if "d" in data else data["value"][0]
        mapping = {
            "1M": "BC_1MONTH", "3M": "BC_3MONTH", "6M": "BC_6MONTH",
            "1Y": "BC_1YEAR", "2Y": "BC_2YEAR", "3Y": "BC_3YEAR",
            "5Y": "BC_5YEAR", "7Y": "BC_7YEAR", "10Y": "BC_10YEAR",
            "20Y": "BC_20YEAR", "30Y": "BC_30YEAR",
        }
        rates = {}
        for label, key in mapping.items():
            val = entry.get(key)
            if val is not None:
                rates[label] = float(val) / 100
        if rates:
            logger.info("Loaded rates from Treasury.gov JSON feed")
            return _rates_to_df(rates)
    except Exception as e:
        logger.warning(f"Treasury.gov JSON feed also unavailable: {e}")

    # last resort — use a recent snapshot so the analytics still run
    # these are real CMT rates from June 2025
    logger.warning("Using cached Treasury curve snapshot (Jun 2025)")
    rates = {
        "1M": 0.0433, "3M": 0.0429, "6M": 0.0418,
        "1Y": 0.0398, "2Y": 0.0396, "3Y": 0.0398,
        "5Y": 0.0406, "7Y": 0.0417, "10Y": 0.0435,
        "20Y": 0.0477, "30Y": 0.0470,
    }
    return _rates_to_df(rates)


def _rates_to_df(rates: dict[str, float]) -> pd.DataFrame:
    """Convert rates dict to a clean DataFrame."""
    rows = []
    for label in TREASURY_SERIES:
        if label in rates:
            rows.append({
                "Tenor": label,
                "Years": TENOR_MAP[label],
                "Yield": rates[label],
            })
    df = pd.DataFrame(rows).sort_values("Years").reset_index(drop=True)
    logger.info(f"Curve tenors loaded: {list(df['Tenor'])}")
    return df


def fetch_historical_rates_fred(
    series_id: str = "DGS10",
    start: str = "2000-01-01",
) -> pd.Series:
    """Fetch a single historical yield series — useful for rate model calibration."""
    if FRED_API_KEY == "YOUR_FRED_API_KEY_HERE":
        logger.warning("FRED API key not set — synthesizing rate path for calibration demo")
        return _generate_synthetic_rate_path(series_id)

    from fredapi import Fred
    fred = Fred(api_key=FRED_API_KEY)
    data = fred.get_series(series_id, start)
    data = data.dropna() / 100  # to decimal
    data.name = series_id
    return data


def _generate_synthetic_rate_path(series_id: str = "DGS10") -> pd.Series:
    """
    Generate a realistic rate path when FRED isn't available.
    Uses a mean-reverting process (Vasicek-like) so calibration
    routines have something sensible to work with.
    """
    np.random.seed(42)
    n_days = 252 * 10  # 10 years of daily data
    dt = 1 / 252

    # parameters roughly matching historical 10Y behavior
    kappa = 0.15   # speed of mean reversion
    theta = 0.04   # long-run mean
    sigma = 0.008  # vol of rate changes
    r0 = 0.035     # starting rate

    rates = [r0]
    for _ in range(n_days - 1):
        dr = kappa * (theta - rates[-1]) * dt + sigma * np.sqrt(dt) * np.random.randn()
        rates.append(max(rates[-1] + dr, 0.001))

    dates = pd.bdate_range(end=datetime.now(), periods=n_days)
    s = pd.Series(rates, index=dates, name=series_id)
    logger.info(f"Generated synthetic {series_id} path ({n_days} days) for calibration")
    return s
