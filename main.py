"""
Fixed Income Analytics — main runner.

Fetches live Treasury rates, builds the yield curve (bootstrap + Nelson-Siegel),
prices bonds with full risk analytics, prices interest rate swaps,
and calibrates/simulates short-rate models.

Usage:
    export FRED_API_KEY=your_key_here  # optional, has fallback
    python main.py
"""

import logging
import numpy as np
import pandas as pd

from config import OUTPUT_DIR, BondSpec, SwapSpec
from data_loader import fetch_treasury_rates_fred, fetch_historical_rates_fred
from yield_curve import build_full_curve
from bond_analytics import price_bond, ytm_from_price, duration_convexity, key_rate_durations, price_change_estimate
from swap_pricing import price_swap, swap_curve
from rate_models import (
    vasicek_calibrate, vasicek_simulate, cir_calibrate, cir_simulate,
    model_implied_curve,
)
from visualizations import (
    plot_yield_curves, plot_key_rate_durations,
    plot_rate_model_simulation, plot_swap_curve,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def run():
    logger.info("=" * 60)
    logger.info("FIXED INCOME ANALYTICS TOOLKIT")
    logger.info("=" * 60)

    # --- 1. Fetch yield data ---
    curve_df = fetch_treasury_rates_fred()
    print("\nCurrent US Treasury Rates:")
    for _, row in curve_df.iterrows():
        print(f"  {row['Tenor']:>4s}: {row['Yield']:.4%}")

    # --- 2. Build yield curve ---
    print("\n" + "=" * 60)
    print("YIELD CURVE CONSTRUCTION")
    print("=" * 60)

    curve = build_full_curve(curve_df)

    print("\nBootstrapped Spot Rates:")
    for t, z in zip(curve["tenors"], curve["spot_rates"]):
        label = f"{t:.1f}Y" if t >= 1 else f"{int(t*12)}M"
        print(f"  {label:>4s}: {z:.4%}")

    ns = curve["nelson_siegel"]
    print(f"\nNelson-Siegel fit — RMSE: {ns['rmse']:.6f}")
    print(f"  beta0={ns['beta0']:.5f}, beta1={ns['beta1']:.5f}, "
          f"beta2={ns['beta2']:.5f}, tau={ns['tau']:.2f}")

    # --- 3. Bond analytics ---
    print("\n" + "=" * 60)
    print("BOND PRICING & RISK")
    print("=" * 60)

    bond = BondSpec(face_value=1000, coupon_rate=0.05, maturity_years=10, freq=2)
    bond_result = price_bond(bond, curve["spot_rates"], curve["tenors"])

    ytm = ytm_from_price(bond, bond_result["price"])
    risk = duration_convexity(bond, ytm)

    print(f"\n10Y 5% coupon bond (semi-annual):")
    print(f"  Price:              ${bond_result['price']:.4f}")
    print(f"  YTM:                {ytm:.4%}")
    print(f"  Macaulay Duration:  {risk['macaulay_duration']:.4f} years")
    print(f"  Modified Duration:  {risk['modified_duration']:.4f}")
    print(f"  Convexity:          {risk['convexity']:.4f}")
    print(f"  DV01:               ${risk['dv01']:.4f}")

    # price change estimates for different yield shocks
    print("\n  Price impact estimates:")
    for shock_bps in [-100, -50, 50, 100, 200]:
        shock = shock_bps / 10_000
        est = price_change_estimate(risk["modified_duration"], risk["convexity"],
                                    bond_result["price"], shock)
        print(f"    {shock_bps:+4d}bp: ${est['total_price_change']:+.2f} "
              f"({est['pct_change']:+.2f}%)")

    # key rate durations
    krds = key_rate_durations(bond, curve["spot_rates"], curve["tenors"])
    print("\n  Key Rate Durations:")
    for tenor, krd in krds.items():
        print(f"    {tenor:>4s}: {krd:.4f}")

    # --- 4. Swap pricing ---
    print("\n" + "=" * 60)
    print("INTEREST RATE SWAP")
    print("=" * 60)

    swap = SwapSpec(notional=10_000_000, fixed_rate=0.04, maturity_years=5)
    swap_result = price_swap(swap, curve["tenors"], curve["spot_rates"])

    print(f"\n5Y payer swap (pays {swap.fixed_rate:.2%} fixed, receives float):")
    print(f"  Notional:      ${swap.notional:,.0f}")
    print(f"  Fixed Leg PV:  ${swap_result['fixed_leg_pv']:,.2f}")
    print(f"  Float Leg PV:  ${swap_result['floating_leg_pv']:,.2f}")
    print(f"  NPV:           ${swap_result['npv']:,.2f}")
    print(f"  Par Swap Rate: {swap_result['par_swap_rate']:.4%}")

    # swap curve
    sc = swap_curve(curve["tenors"], curve["spot_rates"])
    print("\n  Par Swap Rate Curve:")
    for m, r in sorted(sc.items()):
        print(f"    {m:>3.0f}Y: {r:.4%}")

    # --- 5. Rate models ---
    print("\n" + "=" * 60)
    print("SHORT-RATE MODEL CALIBRATION")
    print("=" * 60)

    # try to fetch historical data for calibration
    hist_rates = fetch_historical_rates_fred("DGS3MO", "2015-01-01")

    if len(hist_rates) > 100:
        vas_params = vasicek_calibrate(hist_rates)
        cir_params = cir_calibrate(hist_rates)

        print(f"\nVasicek: kappa={vas_params.kappa:.4f}, theta={vas_params.theta:.4%}, "
              f"sigma={vas_params.sigma:.4f}, r0={vas_params.r0:.4%}")
        print(f"CIR:     kappa={cir_params.kappa:.4f}, theta={cir_params.theta:.4%}, "
              f"sigma={cir_params.sigma:.4f}, r0={cir_params.r0:.4%}")

        # simulate forward
        vas_paths = vasicek_simulate(vas_params, T=5.0, n_paths=500)
        cir_paths = cir_simulate(cir_params, T=5.0, n_paths=500)

        # model-implied curves
        vas_curve = model_implied_curve(vas_params, curve["tenors"])
        cir_curve = model_implied_curve(cir_params, curve["tenors"])

        print("\n  Model-implied vs market spot rates:")
        for t, mkt, vas, cir in zip(curve["tenors"], curve["spot_rates"], vas_curve, cir_curve):
            label = f"{t:.0f}Y" if t >= 1 else f"{int(t*12)}M"
            print(f"    {label:>4s}: Market={mkt:.4%}  Vasicek={vas:.4%}  CIR={cir:.4%}")

        # plots
        plot_rate_model_simulation(vas_paths, 5.0, "Vasicek", save_path=OUTPUT_DIR / "vasicek_sim.png")
        plot_rate_model_simulation(cir_paths, 5.0, "CIR", save_path=OUTPUT_DIR / "cir_sim.png")
    else:
        print("\nSkipping rate model calibration (no FRED API key for historical data)")
        print("Set FRED_API_KEY environment variable to enable this section")

    # --- 6. Generate plots ---
    logger.info("Generating plots...")
    plot_yield_curves(
        curve["tenors"], curve["par_yields"], curve["spot_rates"],
        curve["forward_tenors"], curve["forward_rates"],
        ns_fitted=ns["fitted_yields"],
        save_path=OUTPUT_DIR / "yield_curves.png",
    )
    plot_key_rate_durations(krds, save_path=OUTPUT_DIR / "key_rate_durations.png")
    plot_swap_curve(sc, save_path=OUTPUT_DIR / "swap_curve.png")

    logger.info(f"Plots saved to {OUTPUT_DIR}/")
    print(f"\nDone. Outputs saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    run()
