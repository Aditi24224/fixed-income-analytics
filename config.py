"""
Fixed income analytics configuration.
Set your FRED API key here or via environment variable.
Free key from: https://fred.stlouisfed.org/docs/api/api_key.html
"""

import os
from pathlib import Path
from dataclasses import dataclass, field

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# FRED API key — sign up free at https://fred.stlouisfed.org/docs/api/api_key.html
FRED_API_KEY = os.environ.get("FRED_API_KEY", "YOUR_FRED_API_KEY_HERE")

# Treasury constant maturity series on FRED
TREASURY_SERIES = {
    "1M": "DGS1MO",
    "3M": "DGS3MO",
    "6M": "DGS6MO",
    "1Y": "DGS1",
    "2Y": "DGS2",
    "3Y": "DGS3",
    "5Y": "DGS5",
    "7Y": "DGS7",
    "10Y": "DGS10",
    "20Y": "DGS20",
    "30Y": "DGS30",
}

# tenors in years for interpolation
TENOR_MAP = {
    "1M": 1/12, "3M": 0.25, "6M": 0.5,
    "1Y": 1.0, "2Y": 2.0, "3Y": 3.0,
    "5Y": 5.0, "7Y": 7.0, "10Y": 10.0,
    "20Y": 20.0, "30Y": 30.0,
}


@dataclass
class BondSpec:
    """Specification for a fixed-coupon bond."""
    face_value: float = 1000.0
    coupon_rate: float = 0.05     # annual coupon rate
    maturity_years: float = 10.0
    freq: int = 2                  # coupons per year (2 = semi-annual)


@dataclass
class SwapSpec:
    """Plain vanilla interest rate swap specification."""
    notional: float = 10_000_000
    fixed_rate: float = 0.04       # to be solved for (par swap rate)
    maturity_years: float = 5.0
    fixed_freq: int = 2            # semi-annual fixed
    float_freq: int = 4            # quarterly float
