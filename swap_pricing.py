"""
Interest rate swap pricing.
Covers plain vanilla fixed-for-floating IRS.

Approach:
  - Fixed leg: discount all known coupon cash flows
  - Floating leg: value using forward rates (no reset risk at inception)
  - Par swap rate: fixed rate that makes NPV = 0
"""

import numpy as np
from scipy.interpolate import CubicSpline

from config import SwapSpec


def discount_factor(rate: float, t: float) -> float:
    """Continuous discounting."""
    return np.exp(-rate * t)


def compute_par_swap_rate(
    spot_tenors: np.ndarray,
    spot_rates: np.ndarray,
    maturity: float,
    fixed_freq: int = 2,
) -> float:
    """
    Par swap rate: the fixed rate s such that PV(fixed) = PV(float).

    PV(float) = 1 - DF(T)  [for a unit notional starting at par]
    PV(fixed) = s * sum_i[ delta_i * DF(t_i) ]
    Set equal and solve: s = (1 - DF(T)) / annuity
    """
    cs = CubicSpline(spot_tenors, spot_rates)

    # fixed leg payment dates
    n_periods = int(maturity * fixed_freq)
    annuity = 0.0
    for k in range(1, n_periods + 1):
        t = k / fixed_freq
        z = float(cs(t))
        annuity += (1.0 / fixed_freq) * discount_factor(z, t)

    # terminal discount factor
    z_T = float(cs(maturity))
    df_T = discount_factor(z_T, maturity)

    par_rate = (1.0 - df_T) / annuity
    return par_rate


def price_swap(
    swap: SwapSpec,
    spot_tenors: np.ndarray,
    spot_rates: np.ndarray,
    is_payer: bool = True,
) -> dict:
    """
    Value a plain vanilla IRS from the perspective of the payer (pays fixed).

    Fixed leg PV = sum of discounted fixed coupons.
    Floating leg PV = 1 - DF(T) (assuming notional exchange at start/end).
    NPV = (floating PV - fixed PV) * notional   [for payer]
    """
    cs = CubicSpline(spot_tenors, spot_rates)

    # fixed leg
    n_fixed = int(swap.maturity_years * swap.fixed_freq)
    fixed_pv = 0.0
    fixed_flows = []
    for k in range(1, n_fixed + 1):
        t = k / swap.fixed_freq
        z = float(cs(t))
        df = discount_factor(z, t)
        cf = swap.fixed_rate / swap.fixed_freq
        fixed_pv += cf * df
        fixed_flows.append({"time": t, "rate": z, "df": df, "cf": cf, "pv": cf * df})

    # floating leg (using forward rate replication)
    z_T = float(cs(swap.maturity_years))
    df_T = discount_factor(z_T, swap.maturity_years)
    float_pv = 1.0 - df_T

    # par swap rate for reference
    par_rate = compute_par_swap_rate(
        spot_tenors, spot_rates, swap.maturity_years, swap.fixed_freq
    )

    sign = 1.0 if is_payer else -1.0
    npv_unit = sign * (float_pv - fixed_pv)
    npv_dollar = npv_unit * swap.notional

    return {
        "fixed_leg_pv": fixed_pv * swap.notional,
        "floating_leg_pv": float_pv * swap.notional,
        "npv": npv_dollar,
        "par_swap_rate": par_rate,
        "dv01": _swap_dv01(swap, spot_tenors, spot_rates, is_payer),
        "fixed_flows": fixed_flows,
    }


def _swap_dv01(
    swap: SwapSpec,
    spot_tenors: np.ndarray,
    spot_rates: np.ndarray,
    is_payer: bool,
    bump: float = 0.0001,
) -> float:
    """Swap DV01 — NPV change for 1bp parallel shift.

    Computes the bumped NPVs inline (no recursive call to price_swap)
    to avoid infinite recursion.
    """
    sign = 1.0 if is_payer else -1.0

    def _npv_from_rates(rates):
        cs = CubicSpline(spot_tenors, rates)
        n_fixed = int(swap.maturity_years * swap.fixed_freq)
        fixed_pv = 0.0
        for k in range(1, n_fixed + 1):
            t = k / swap.fixed_freq
            z = float(cs(t))
            df = discount_factor(z, t)
            fixed_pv += (swap.fixed_rate / swap.fixed_freq) * df
        z_T = float(cs(swap.maturity_years))
        float_pv = 1.0 - discount_factor(z_T, swap.maturity_years)
        return sign * (float_pv - fixed_pv) * swap.notional

    npv_up = _npv_from_rates(spot_rates + bump)
    npv_down = _npv_from_rates(spot_rates - bump)
    return (npv_down - npv_up) / 2


def swap_curve(
    spot_tenors: np.ndarray,
    spot_rates: np.ndarray,
    maturities: list[float] | None = None,
) -> dict[float, float]:
    """Build a par swap rate curve across multiple maturities."""
    if maturities is None:
        maturities = [1, 2, 3, 5, 7, 10, 15, 20, 30]

    # filter maturities that fit within our spot curve range
    max_tenor = spot_tenors[-1]
    maturities = [m for m in maturities if m <= max_tenor]

    curve = {}
    for m in maturities:
        curve[m] = compute_par_swap_rate(spot_tenors, spot_rates, m)
    return curve
