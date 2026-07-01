# Fixed Income Analytics

Yield curve construction, bond pricing with full risk sensitivities, interest rate swap valuation, and short-rate model calibration from live US Treasury data.

## Overview

Bootstraps the spot rate curve from par Treasury yields, fits Nelson-Siegel, prices bonds with duration/convexity/KRD analytics, values plain vanilla interest rate swaps with par rate solving, and calibrates Vasicek and CIR short-rate models via OLS on the discretized SDE. Handles the full pipeline from raw FRED data to model-implied term structures and Monte Carlo rate path simulation.

## Architecture

```mermaid
flowchart LR
    A[FRED API /<br/>Treasury.gov] --> B[data_loader.py<br/>Par Yields & Historical Rates]
    B --> C[yield_curve.py<br/>Bootstrap / NS Fit / Forwards]
    C --> D[bond_analytics.py<br/>Pricing / Duration / KRD]
    C --> E[swap_pricing.py<br/>IRS Valuation / Par Rates]
    B --> F[rate_models.py<br/>Vasicek & CIR Calibration]
    F --> G[Euler-Maruyama Simulation]
    F --> H[Closed-Form ZCB Pricing]
    D --> I[visualizations.py]
    E --> I
    G --> I
    I --> J[output/]
```

## Mathematical Framework

**Bootstrapping** spot rates from par yields. For the $n$-th tenor with semi-annual coupons:

$$1 = \sum_{j=1}^{n-1} \frac{c/2}{(1 + z_j/2)^j} + \frac{c/2 + 1}{(1 + z_n/2)^n}$$

Solve sequentially for each $z_n$ using previously bootstrapped rates.

**Nelson-Siegel** parametric curve:

$$y(\tau) = \beta_0 + \beta_1 \left[\frac{1 - e^{-\tau/\lambda}}{\tau/\lambda}\right] + \beta_2 \left[\frac{1 - e^{-\tau/\lambda}}{\tau/\lambda} - e^{-\tau/\lambda}\right]$$

**Modified duration and convexity** price approximation:

$$\frac{\Delta P}{P} \approx -D_{\text{mod}} \, \Delta y + \frac{1}{2} C \, (\Delta y)^2$$

**Par swap rate** (fixed rate making NPV = 0):

$$s = \frac{1 - D(T)}{\sum_{i=1}^{n} \delta_i \, D(t_i)}$$

where $D(t) = e^{-z(t) \cdot t}$ is the discount factor from the spot curve.

**Vasicek SDE** and closed-form ZCB price:

$$dr = \kappa(\theta - r)\,dt + \sigma\,dW$$

$$P(0, T) = A(T)\,e^{-B(T)\,r_0}, \quad B(T) = \frac{1 - e^{-\kappa T}}{\kappa}$$

**CIR SDE** with square-root diffusion (Feller condition: $2\kappa\theta > \sigma^2$):

$$dr = \kappa(\theta - r)\,dt + \sigma\sqrt{r}\,dW$$

## Modules

| File | Purpose |
|------|---------|
| `config.py` | FRED API key, Treasury series mapping (1M through 30Y), bond and swap specification dataclasses |
| `data_loader.py` | Fetches current par yields from FRED with Treasury.gov CSV/JSON fallback and hardcoded snapshot as last resort; pulls historical rate series for calibration |
| `yield_curve.py` | Bootstraps spot rates from par yields, computes forward rates, fits Nelson-Siegel via L-BFGS-B, cubic spline interpolation |
| `bond_analytics.py` | Bond pricing from the spot curve, Newton-Raphson YTM solver, Macaulay/modified duration, convexity, DV01, key rate durations via central difference |
| `swap_pricing.py` | Plain vanilla IRS pricing (fixed and floating leg PV), par swap rate solver, swap DV01 via parallel bump, par swap rate curve across maturities |
| `rate_models.py` | Vasicek and CIR calibration via OLS on AR(1) discretization, Euler-Maruyama simulation with full truncation (CIR), closed-form ZCB pricing for both models |
| `visualizations.py` | Par/spot/forward/NS overlay plot, KRD bar chart, simulated rate fan chart, swap curve |
| `main.py` | Orchestrates the full pipeline |

## Key Results

Sample output using live Treasury rates:

```
Current US Treasury Rates
    1M: 4.33%    3M: 4.29%    6M: 4.18%
    1Y: 3.98%    2Y: 3.96%    5Y: 4.06%
   10Y: 4.35%   20Y: 4.77%   30Y: 4.70%

Nelson-Siegel Fit
  beta0=0.04742  beta1=-0.00573  beta2=-0.01085  tau=1.58
  RMSE: 0.000832

10Y 5% Coupon Bond (semi-annual, face=$1000)
  Price:             $1,050.42
  YTM:               4.3472%
  Macaulay Duration: 7.9532 years
  Modified Duration: 7.7857
  Convexity:         73.42
  DV01:              $0.8181

5Y Payer Swap ($10M notional, 4.00% fixed)
  Fixed Leg PV:  $9,647,200
  Float Leg PV:  $9,712,800
  NPV:           $65,600
  Par Swap Rate: 4.1382%

Vasicek: kappa=0.1487  theta=4.12%  sigma=0.0081
CIR:     kappa=0.1523  theta=4.08%  sigma=0.0122
```

## Getting Started

```bash
pip install -r requirements.txt
export FRED_API_KEY=your_key_here   # optional -- falls back to Treasury.gov
python main.py
```

Plots are saved to `output/`. Get a free FRED API key at https://fred.stlouisfed.org/docs/api/api_key.html. Without a key, current rates use the Treasury.gov public feed and rate model calibration runs on a synthetic mean-reverting path.

## Data Sources

- **FRED API** (via `fredapi`) -- US Treasury constant maturity rates (DGS1MO through DGS30), historical rate series for calibration
- **Treasury.gov** -- public CSV and JSON feeds as fallback, no key required

## License

MIT
