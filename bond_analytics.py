"""
Bond pricing and risk analytics.

Covers:
  - Dirty/clean price from spot curve
  - Macaulay and modified duration
  - Convexity
  - Key rate durations (KRD)
  - DV01 / BPV
"""

import numpy as np
from config import BondSpec


def price_bond(
    bond: BondSpec,
    spot_rates: np.ndarray,
    spot_tenors: np.ndarray,
) -> dict:
    """
    Price a fixed-coupon bond by discounting each cash flow
    at the corresponding interpolated spot rate.
    """
    n_periods = int(bond.maturity_years * bond.freq)
    coupon = bond.face_value * bond.coupon_rate / bond.freq

    pv = 0.0
    cash_flows = []

    for k in range(1, n_periods + 1):
        t = k / bond.freq
        # interpolate spot rate at this tenor
        z = np.interp(t, spot_tenors, spot_rates)

        cf = coupon
        if k == n_periods:
            cf += bond.face_value  # principal at maturity

        df = (1 + z / bond.freq) ** (-k)
        pv_cf = cf * df

        cash_flows.append({"period": k, "time": t, "cf": cf, "df": df, "pv": pv_cf})
        pv += pv_cf

    return {
        "price": pv,
        "cash_flows": cash_flows,
    }


def ytm_from_price(bond: BondSpec, price: float, tol: float = 1e-8) -> float:
    """
    Solve for yield-to-maturity given a bond price.
    Newton-Raphson on the price equation.
    """
    n = int(bond.maturity_years * bond.freq)
    c = bond.face_value * bond.coupon_rate / bond.freq

    # initial guess
    y = bond.coupon_rate

    for _ in range(200):
        px, dpx = 0.0, 0.0
        for k in range(1, n + 1):
            cf = c if k < n else c + bond.face_value
            df = (1 + y / bond.freq) ** (-k)
            px += cf * df
            dpx += -k / bond.freq * cf * df / (1 + y / bond.freq)

        diff = px - price
        if abs(diff) < tol:
            break
        y -= diff / dpx

    return y


def duration_convexity(bond: BondSpec, ytm: float) -> dict:
    """
    Compute Macaulay duration, modified duration, and convexity.
    All from the YTM (flat curve discounting).
    """
    n = int(bond.maturity_years * bond.freq)
    c = bond.face_value * bond.coupon_rate / bond.freq
    y = ytm / bond.freq  # per-period yield

    price = 0.0
    mac_dur_num = 0.0
    conv_num = 0.0

    for k in range(1, n + 1):
        cf = c if k < n else c + bond.face_value
        df = (1 + y) ** (-k)
        pv_cf = cf * df

        price += pv_cf
        mac_dur_num += (k / bond.freq) * pv_cf
        conv_num += k * (k + 1) * pv_cf

    mac_dur = mac_dur_num / price
    mod_dur = mac_dur / (1 + y)
    convexity = conv_num / (price * bond.freq**2 * (1 + y)**2)

    # DV01 = price change for 1bp yield move
    # TODO: add OAS duration for spread-sensitive bonds
    dv01 = mod_dur * price * 0.0001

    return {
        "price": price,
        "ytm": ytm,
        "macaulay_duration": mac_dur,
        "modified_duration": mod_dur,
        "convexity": convexity,
        "dv01": dv01,
    }


def key_rate_durations(
    bond: BondSpec,
    spot_rates: np.ndarray,
    spot_tenors: np.ndarray,
    bump: float = 0.0001,  # 1bp
) -> dict[str, float]:
    """
    Key rate durations — sensitivity of bond price to bumps at each
    individual tenor point on the curve. Shows where the rate risk sits.
    """
    base_price = price_bond(bond, spot_rates, spot_tenors)["price"]
    krds = {}

    for i, tenor in enumerate(spot_tenors):
        # bump up
        rates_up = spot_rates.copy()
        rates_up[i] += bump
        price_up = price_bond(bond, rates_up, spot_tenors)["price"]

        # bump down
        rates_down = spot_rates.copy()
        rates_down[i] -= bump
        price_down = price_bond(bond, rates_down, spot_tenors)["price"]

        # central difference
        krd = -(price_up - price_down) / (2 * bump * base_price)
        label = f"{tenor:.1f}Y" if tenor >= 1 else f"{int(tenor*12)}M"
        krds[label] = krd

    return krds


def price_change_estimate(
    mod_dur: float,
    convexity: float,
    price: float,
    yield_change: float,
) -> dict:
    """
    Estimate price change using duration + convexity approximation.
    Useful to show why convexity matters for large moves.
    """
    dur_effect = -mod_dur * yield_change * price
    conv_effect = 0.5 * convexity * yield_change**2 * price
    total = dur_effect + conv_effect

    return {
        "yield_change_bps": yield_change * 10_000,
        "duration_effect": dur_effect,
        "convexity_effect": conv_effect,
        "total_price_change": total,
        "pct_change": total / price * 100,
    }
