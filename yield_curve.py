"""
Yield curve construction — bootstrapping, forward rates, Nelson-Siegel fitting,
and spline interpolation.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.interpolate import CubicSpline


def bootstrap_spot_rates(
    tenors: np.ndarray,
    par_yields: np.ndarray,
    freq: int = 2,
) -> np.ndarray:
    """
    Bootstrap zero-coupon (spot) rates from par yields.
    Assumes par bonds (price = 100), semi-annual coupons.

    For short tenors (< 1y) we treat par yield as the spot rate directly
    since there's only one cash flow.
    """
    spot_rates = np.zeros_like(par_yields, dtype=float)

    for i, (t, y) in enumerate(zip(tenors, par_yields)):
        if t <= 1.0 / freq:
            # zero-coupon equivalent for short tenors
            spot_rates[i] = y
            continue

        # number of coupon periods
        n_periods = int(t * freq)
        coupon = y / freq  # per-period coupon rate on face=1

        # PV of known coupons using already-bootstrapped spot rates
        pv_coupons = 0.0
        for j in range(1, n_periods):
            tj = j / freq
            # interpolate spot rate for this tenor
            zj = np.interp(tj, tenors[:i+1], spot_rates[:i+1])
            pv_coupons += coupon / (1 + zj / freq) ** j

        # par bond: price = 1 (face value)
        # 1 = pv_coupons + (coupon + 1) / (1 + z_n/freq)^n
        # solve for z_n
        remaining = 1.0 - pv_coupons
        if remaining <= 0:
            spot_rates[i] = par_yields[i]  # fallback
            continue

        spot_rates[i] = freq * ((coupon + 1.0) / remaining) ** (1.0 / n_periods) - freq

    return spot_rates


def compute_forward_rates(
    tenors: np.ndarray,
    spot_rates: np.ndarray,
) -> np.ndarray:
    """
    Compute instantaneous forward rates from spot rates.
    f(t1, t2) = [(1+z2)^t2 / (1+z1)^t1]^(1/(t2-t1)) - 1
    """
    forwards = np.zeros(len(tenors) - 1)
    for i in range(len(tenors) - 1):
        t1, t2 = tenors[i], tenors[i + 1]
        z1, z2 = spot_rates[i], spot_rates[i + 1]

        dt = t2 - t1
        if dt <= 0:
            forwards[i] = z2
            continue

        forwards[i] = ((1 + z2) ** t2 / (1 + z1) ** t1) ** (1 / dt) - 1

    return forwards


def nelson_siegel(
    tenors: np.ndarray,
    par_yields: np.ndarray,
) -> dict:
    """
    Fit the Nelson-Siegel model:
      y(t) = beta0 + beta1 * [(1 - exp(-t/tau)) / (t/tau)]
                    + beta2 * [(1 - exp(-t/tau)) / (t/tau) - exp(-t/tau)]

    Returns fitted params and the fitted curve function.
    """
    def ns_curve(t, beta0, beta1, beta2, tau):
        x = t / tau
        # avoid division by zero
        x = np.maximum(x, 1e-10)
        factor1 = (1 - np.exp(-x)) / x
        factor2 = factor1 - np.exp(-x)
        return beta0 + beta1 * factor1 + beta2 * factor2

    def objective(params):
        b0, b1, b2, tau = params
        fitted = ns_curve(tenors, b0, b1, b2, tau)
        return np.sum((fitted - par_yields) ** 2)

    # initial guess: long rate, slope, curvature, decay
    # TODO: try Svensson (adds second hump term) for better long-end fit
    x0 = [par_yields[-1], par_yields[0] - par_yields[-1], 0.0, 2.0]
    bounds = [(0, 0.2), (-0.2, 0.2), (-0.2, 0.2), (0.1, 30.0)]

    result = minimize(objective, x0, bounds=bounds, method="L-BFGS-B")
    b0, b1, b2, tau = result.x

    fitted_yields = ns_curve(tenors, b0, b1, b2, tau)

    return {
        "beta0": b0,
        "beta1": b1,
        "beta2": b2,
        "tau": tau,
        "fitted_yields": fitted_yields,
        "residuals": par_yields - fitted_yields,
        "rmse": np.sqrt(np.mean((par_yields - fitted_yields) ** 2)),
        "curve_func": lambda t: ns_curve(t, b0, b1, b2, tau),
    }


def interpolate_curve(
    tenors: np.ndarray,
    rates: np.ndarray,
    target_tenors: np.ndarray,
    method: str = "cubic",
) -> np.ndarray:
    """Interpolate the yield curve at arbitrary tenors."""
    if method == "cubic":
        cs = CubicSpline(tenors, rates)
        return cs(target_tenors)
    elif method == "linear":
        return np.interp(target_tenors, tenors, rates)
    else:
        raise ValueError(f"Unknown interpolation method: {method}")


def build_full_curve(curve_df: pd.DataFrame) -> dict:
    """
    Takes the raw curve DataFrame and produces spot rates, forwards, and NS fit.
    Returns everything in a dict for downstream use.
    """
    tenors = curve_df["Years"].values
    pars = curve_df["Yield"].values

    spot = bootstrap_spot_rates(tenors, pars)
    forwards = compute_forward_rates(tenors, spot)
    ns = nelson_siegel(tenors, pars)

    return {
        "tenors": tenors,
        "par_yields": pars,
        "spot_rates": spot,
        "forward_rates": forwards,
        "forward_tenors": tenors[:-1],
        "nelson_siegel": ns,
    }
