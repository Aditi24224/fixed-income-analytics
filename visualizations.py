"""Plotting for fixed income analytics."""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def plot_yield_curves(
    tenors: np.ndarray,
    par_yields: np.ndarray,
    spot_rates: np.ndarray,
    forward_tenors: np.ndarray,
    forward_rates: np.ndarray,
    ns_fitted: np.ndarray | None = None,
    save_path: str | None = None,
):
    """Par yield, spot, forward, and optionally Nelson-Siegel fitted curve."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(tenors, par_yields * 100, "o-", color="#2c3e50", markersize=5, label="Par Yield")
    ax.plot(tenors, spot_rates * 100, "s--", color="#e07b39", markersize=4, label="Spot (Zero)")
    ax.plot(forward_tenors, forward_rates * 100, "^:", color="#27ae60", markersize=4, label="Forward")

    if ns_fitted is not None:
        fine_t = np.linspace(tenors[0], tenors[-1], 200)
        # need the NS function, but we can just plot the fitted values at original tenors
        ax.plot(tenors, ns_fitted * 100, "x-", color="#8e44ad", markersize=4, label="Nelson-Siegel Fit")

    ax.set_xlabel("Maturity (Years)")
    ax.set_ylabel("Rate (%)")
    ax.set_title("US Treasury Yield Curve")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return fig


def plot_key_rate_durations(
    krds: dict[str, float],
    save_path: str | None = None,
):
    """Bar chart of key rate durations."""
    tenors = list(krds.keys())
    values = list(krds.values())

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#c0392b" if v > 0 else "#3498db" for v in values]
    ax.bar(tenors, values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_ylabel("Key Rate Duration")
    ax.set_title("Key Rate Duration Profile")
    ax.axhline(0, color="black", linewidth=0.5)
    plt.xticks(rotation=45)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return fig


def plot_rate_model_simulation(
    paths: np.ndarray,
    T: float,
    model_name: str,
    save_path: str | None = None,
    n_show: int = 50,
):
    """Plot a subset of simulated rate paths with mean and quantiles."""
    n_steps = paths.shape[1] - 1
    t = np.linspace(0, T, n_steps + 1)

    fig, ax = plt.subplots(figsize=(10, 5))

    # sample paths
    for i in range(min(n_show, paths.shape[0])):
        ax.plot(t, paths[i] * 100, color="#7f8c8d", alpha=0.1, linewidth=0.5)

    # mean and quantiles
    mean = paths.mean(axis=0) * 100
    q5 = np.percentile(paths, 5, axis=0) * 100
    q95 = np.percentile(paths, 95, axis=0) * 100

    ax.plot(t, mean, color="#2c3e50", linewidth=2, label="Mean")
    ax.fill_between(t, q5, q95, color="#3498db", alpha=0.2, label="5th-95th pctile")

    ax.set_xlabel("Time (Years)")
    ax.set_ylabel("Short Rate (%)")
    ax.set_title(f"{model_name} Model — Simulated Rate Paths")
    ax.legend(frameon=False)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return fig


def plot_swap_curve(
    swap_rates: dict[float, float],
    save_path: str | None = None,
):
    """Par swap rate curve."""
    mats = sorted(swap_rates.keys())
    rates = [swap_rates[m] * 100 for m in mats]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(mats, rates, "o-", color="#2980b9", markersize=6)
    ax.set_xlabel("Maturity (Years)")
    ax.set_ylabel("Par Swap Rate (%)")
    ax.set_title("Interest Rate Swap Curve")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return fig
