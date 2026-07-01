"""
Unit tests for fixed-income-analytics core calculations.
All tests use small hardcoded arrays -- no network calls, no FRED.
"""

import numpy as np

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from yield_curve import bootstrap_spot_rates, compute_forward_rates, nelson_siegel
from bond_analytics import price_bond, duration_convexity
from swap_pricing import compute_par_swap_rate, price_swap, discount_factor
from rate_models import vasicek_zcb_price, VasicekParams
from config import BondSpec, SwapSpec


def test_bootstrap_flat_par_curve():
    """A flat par curve should bootstrap to spot rates equal to par rates."""
    tenors = np.array([0.5, 1.0, 2.0, 3.0, 5.0])
    par_yields = np.array([0.04, 0.04, 0.04, 0.04, 0.04])

    spots = bootstrap_spot_rates(tenors, par_yields, freq=2)

    # for a flat par curve, spot rates should be very close to par rates
    assert np.allclose(spots, par_yields, atol=0.002), (
        f"Spot rates {spots} diverge from flat par rates {par_yields}"
    )


def test_forward_rates_from_known_spots():
    """Forward rate between two tenors should satisfy the no-arbitrage relation."""
    tenors = np.array([1.0, 2.0])
    spots = np.array([0.03, 0.04])

    forwards = compute_forward_rates(tenors, spots)

    # f(1,2) = [(1+z2)^2 / (1+z1)^1]^(1/(2-1)) - 1
    expected = ((1 + 0.04)**2 / (1 + 0.03)**1)**(1.0 / 1.0) - 1

    assert np.isclose(forwards[0], expected, atol=1e-8), (
        f"Forward rate {forwards[0]:.6f} != expected {expected:.6f}"
    )


def test_nelson_siegel_low_rmse():
    """Nelson-Siegel fit to a realistic upward-sloping curve should have low RMSE."""
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0])
    par_yields = np.array([0.042, 0.043, 0.044, 0.042, 0.041,
                           0.040, 0.041, 0.042, 0.045, 0.046])

    result = nelson_siegel(tenors, par_yields)

    assert result["rmse"] < 0.005, (
        f"Nelson-Siegel RMSE {result['rmse']:.6f} too high"
    )
    assert len(result["fitted_yields"]) == len(tenors)


def test_zero_coupon_bond_price():
    """A zero-coupon bond should price as 1/(1+y)^T (discrete compounding)."""
    bond = BondSpec(face_value=100.0, coupon_rate=0.0, maturity_years=5.0, freq=1)
    y = 0.05
    # flat spot curve at 5%
    tenors = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    spots = np.array([y, y, y, y, y])

    result = price_bond(bond, spots, tenors)

    # for a ZCB with annual compounding: price = face / (1+y)^T
    expected_price = 100.0 / (1 + y)**5

    assert np.isclose(result["price"], expected_price, rtol=0.001), (
        f"ZCB price {result['price']:.4f} != expected {expected_price:.4f}"
    )


def test_duration_in_expected_range():
    """Duration of a 10Y 5% coupon bond at 5% YTM should be roughly 7-8 years."""
    bond = BondSpec(face_value=1000.0, coupon_rate=0.05, maturity_years=10.0, freq=2)

    result = duration_convexity(bond, ytm=0.05)

    # Macaulay duration of a 10Y 5% semi-annual bond at par is ~7.8Y
    assert 7.0 < result["macaulay_duration"] < 9.0, (
        f"Duration {result['macaulay_duration']:.2f} outside expected 7-9Y range"
    )
    assert result["modified_duration"] < result["macaulay_duration"], (
        "Modified duration should be less than Macaulay duration"
    )
    assert result["dv01"] > 0, "DV01 should be positive"


def test_par_swap_rate_npv_near_zero():
    """A swap struck at the par rate should have NPV approximately zero."""
    tenors = np.array([0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0])
    spots = np.array([0.035, 0.038, 0.040, 0.041, 0.042, 0.043, 0.044])

    par_rate = compute_par_swap_rate(tenors, spots, maturity=5.0, fixed_freq=2)

    # price a swap at the par rate -- NPV should be ~0
    swap = SwapSpec(
        notional=10_000_000,
        fixed_rate=par_rate,
        maturity_years=5.0,
        fixed_freq=2,
    )
    result = price_swap(swap, tenors, spots, is_payer=True)

    assert abs(result["npv"]) < 100, (
        f"Swap NPV at par rate should be ~0, got {result['npv']:.2f}"
    )


def test_vasicek_zcb_analytical():
    """Vasicek ZCB price should match the known analytical formula."""
    params = VasicekParams(kappa=0.5, theta=0.05, sigma=0.01, r0=0.04)
    T = 5.0

    price = vasicek_zcb_price(params, T)

    # recompute B and A manually
    k, th, sig, r0 = 0.5, 0.05, 0.01, 0.04
    B = (1 - np.exp(-k * T)) / k
    A = np.exp((th - sig**2 / (2 * k**2)) * (B - T) - sig**2 / (4 * k) * B**2)
    expected = A * np.exp(-B * r0)

    assert np.isclose(price, expected, atol=1e-10), (
        f"Vasicek ZCB price {price:.8f} != expected {expected:.8f}"
    )
    # price of a 5Y ZCB should be between 0 and 1
    assert 0.0 < price < 1.0
