"""
Vasicek and CIR short-rate models — calibration, simulation, and
closed-form ZCB pricing.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from dataclasses import dataclass


@dataclass
class VasicekParams:
    kappa: float   # speed of mean reversion
    theta: float   # long-run mean
    sigma: float   # volatility
    r0: float      # current short rate


@dataclass
class CIRParams:
    kappa: float
    theta: float
    sigma: float
    r0: float


# -----------------------------------------------------------------------
# Vasicek
# -----------------------------------------------------------------------

def vasicek_calibrate(rates: pd.Series, dt: float = 1/252) -> VasicekParams:
    """
    MLE calibration of Vasicek from historical short rate data.
    dr = kappa*(theta - r)*dt + sigma*dW
    Discretized: r_{t+1} - r_t = kappa*(theta - r_t)*dt + sigma*sqrt(dt)*eps
    This is just OLS on the AR(1) representation.
    """
    r = rates.values
    dr = np.diff(r)
    r_lag = r[:-1]

    # OLS: dr = a + b*r_lag + eps
    # where a = kappa*theta*dt, b = -kappa*dt
    X = np.column_stack([np.ones(len(r_lag)), r_lag])
    beta = np.linalg.lstsq(X, dr, rcond=None)[0]

    a, b = beta
    kappa = -b / dt
    theta = a / (kappa * dt) if kappa > 0 else r.mean()

    residuals = dr - X @ beta
    sigma = residuals.std() / np.sqrt(dt)

    # sanity bounds
    kappa = max(kappa, 0.01)
    sigma = max(sigma, 1e-6)

    return VasicekParams(kappa=kappa, theta=theta, sigma=sigma, r0=r[-1])


def vasicek_simulate(
    params: VasicekParams,
    T: float,
    n_steps: int = 252,
    n_paths: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """
    Simulate Vasicek paths using Euler-Maruyama.
    Returns array of shape (n_paths, n_steps+1).
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps

    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = params.r0

    for t in range(n_steps):
        dW = rng.normal(0, np.sqrt(dt), n_paths)
        dr = params.kappa * (params.theta - paths[:, t]) * dt + params.sigma * dW
        paths[:, t + 1] = paths[:, t] + dr

    return paths


def vasicek_zcb_price(
    params: VasicekParams,
    T: float,
) -> float:
    """
    Closed-form zero-coupon bond price under Vasicek.
    P(0,T) = A(T) * exp(-B(T)*r0)
    """
    k, th, sig, r0 = params.kappa, params.theta, params.sigma, params.r0

    B = (1 - np.exp(-k * T)) / k
    A = np.exp(
        (th - sig**2 / (2 * k**2)) * (B - T)
        - sig**2 / (4 * k) * B**2
    )
    return A * np.exp(-B * r0)


# -----------------------------------------------------------------------
# CIR
# -----------------------------------------------------------------------

def cir_calibrate(rates: pd.Series, dt: float = 1/252) -> CIRParams:
    """
    MLE calibration of CIR.
    dr = kappa*(theta - r)*dt + sigma*sqrt(r)*dW
    Approximate via conditional MLE.
    """
    r = rates.values
    dr = np.diff(r)
    r_lag = r[:-1]

    # same OLS trick for drift
    X = np.column_stack([np.ones(len(r_lag)), r_lag])
    beta = np.linalg.lstsq(X, dr, rcond=None)[0]

    a, b = beta
    kappa = -b / dt
    theta = a / (kappa * dt) if kappa > 0 else r.mean()

    # sigma from residuals, accounting for sqrt(r) diffusion
    residuals = dr - X @ beta
    # sigma^2 * r_lag * dt ~ Var(residuals | r_lag)
    sigma_sq = np.mean(residuals**2 / (np.maximum(r_lag, 1e-6) * dt))
    sigma = np.sqrt(max(sigma_sq, 1e-10))

    kappa = max(kappa, 0.01)

    # check Feller condition: 2*kappa*theta > sigma^2
    # could try moment matching instead of OLS for better small-sample behavior
    feller = 2 * kappa * theta > sigma**2
    if not feller:
        # adjust theta up to satisfy Feller (ensures rate stays positive)
        theta = sigma**2 / (2 * kappa) * 1.1

    return CIRParams(kappa=kappa, theta=theta, sigma=sigma, r0=max(r[-1], 1e-6))


def cir_simulate(
    params: CIRParams,
    T: float,
    n_steps: int = 252,
    n_paths: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """
    CIR simulation with full truncation scheme (keeps rates positive).
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps

    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = params.r0

    for t in range(n_steps):
        r_pos = np.maximum(paths[:, t], 0)  # truncation
        dW = rng.normal(0, np.sqrt(dt), n_paths)
        dr = params.kappa * (params.theta - r_pos) * dt + params.sigma * np.sqrt(r_pos) * dW
        paths[:, t + 1] = np.maximum(paths[:, t] + dr, 0)

    return paths


def cir_zcb_price(params: CIRParams, T: float) -> float:
    """Closed-form ZCB price under CIR."""
    k, th, sig, r0 = params.kappa, params.theta, params.sigma, params.r0

    h = np.sqrt(k**2 + 2 * sig**2)
    A_num = 2 * h * np.exp((k + h) * T / 2)
    A_den = 2 * h + (k + h) * (np.exp(h * T) - 1)

    A = (A_num / A_den) ** (2 * k * th / sig**2)
    B = 2 * (np.exp(h * T) - 1) / A_den

    return A * np.exp(-B * r0)


# -----------------------------------------------------------------------
# Model comparison helper
# -----------------------------------------------------------------------

def model_implied_curve(
    params: VasicekParams | CIRParams,
    tenors: np.ndarray,
) -> np.ndarray:
    """
    Implied zero rate curve from a calibrated short-rate model.
    z(T) = -ln(P(0,T)) / T
    """
    if isinstance(params, VasicekParams):
        prices = np.array([vasicek_zcb_price(params, t) for t in tenors])
    else:
        prices = np.array([cir_zcb_price(params, t) for t in tenors])

    # avoid log(0)
    prices = np.maximum(prices, 1e-15)
    zero_rates = -np.log(prices) / tenors
    return zero_rates
