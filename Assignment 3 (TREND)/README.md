# Trend-Following Homework

This repo contains the completed analysis and visuals for the TREND assignment. All results are reproducible with `python3 trend_solution.py`.

## Project structure

- `trend_solution.py` – loads data, runs strategies, prints metrics, saves charts.
- `assignment_TREND_data.xlsx` – input prices for URO, SP, TY.
- `figures/` – generated charts (Sharpe bar chart, per-asset equity curves, portfolio curves, drawdown).
- `assignment_TREND.pdf` – original assignment brief.

## How to run

1. Create a virtualenv (optional) and install deps:
   ```
   pip install pandas numpy matplotlib openpyxl
   ```
2. Execute the script:
   ```
   python3 trend_solution.py
   ```
   Outputs print to the console and charts are written to `figures/`.

## Method overview

- **Backtest window**
  - Full sample starts 1999-03-08 per assignment.
  - Returns are truncated at 2010-12-31 to match the stated end date (even if newer rows exist in Excel).
- **Strategies per instrument**
  - Simple moving averages: 10/30, 30/100, 80/160 day crossovers.
  - 30‑day breakout (enter long above prior 30‑day high, short below 30‑day low, signals lagged 1 day).
  - Signals activate only after their specified start dates (per assignment “Some Details”), so early days where indicators are not yet formed do not count toward performance.
- **Portfolio constructions**
  - Equal-weight of each instrument’s best-performing system (start 1999‑10‑20).
  - Inverse 20‑day volatility weighting of the same best systems.
- **Risk/return stats**
  - Annualized Sharpe: `sqrt(252) * mean / std` on daily returns.
  - Max drawdown: computed on the equal-weight portfolio equity curve.
- **Extra credit**
  - Compares EMA 10/30 crossover vs the SMA 10/30 baseline for each instrument.

## Key results (computed on Feb 14, 2026)

- Best system per instrument:
  - URO → SMA 30/100
  - SP → SMA 80/160
  - TY → SMA 30/100
- Sharpe ratios by system (per instrument):
  - URO: 10/30 **0.354**, 30/100 **0.355**, 80/160 0.142, breakout 0.231
  - SP: 10/30 0.044, 30/100 -0.128, 80/160 **0.336**, breakout -0.194
  - TY: 10/30 0.073, 30/100 **0.132**, 80/160 -0.246, breakout -0.101
- Equal-weight portfolio of best systems:
  - Sharpe **0.346**
  - Max drawdown **-15.9%** (Oct 10, 2008 → May 06, 2009)
- Inverse‑volatility (20d lookback) portfolio:
  - Sharpe **0.060**
  - Max drawdown **-20.1%** (Oct 09, 2002 → Nov 04, 2008)
  - Conclusion: performs worse than equal-weight on both return/risk and drawdown; no clear benefit in this sample.
- Extra credit (EMA vs SMA 10/30):
  - URO: SMA 0.354 vs EMA **0.390**
  - SP: SMA 0.044 vs EMA -0.018
  - TY: SMA 0.073 vs EMA **0.167**

## My Interpretation Here

- Medium/long lookback systems (30/100, 80/160) tend to outperform short-term systems in this sample.
- The equal-weight portfolio significantly improves risk-adjusted performance relative to individual instruments.
- Inverse-volatility weighting offered little benefit in this test. The equal-weight basket already diversified risk effectively, and volatility scaling mainly trimmed exposure to the highest-return legs without producing a smoother equity path.
- EMA’s quicker signal helped in URO and TY but detracted in SP. Faster reactions aligned with steadier futures trends, whereas the choppier equity index generated more false starts and whipsaws.

## Charts (see `figures/`)

- `sharpe_by_instrument.png` – bar chart of Sharpe ratios by system and instrument.
- `{uro,sp,ty}_best_vs_asset.png` – equity curves of each instrument’s best system vs buy & hold.
- `{uro,sp,ty}_ema_vs_sma.png` – cumulative growth comparison of EMA 10/30 vs SMA 10/30.
- `portfolio_cumulative.png` – cumulative growth of equal-weight vs inverse-vol portfolios.
- `equal_weight_drawdown.png` – drawdown curve for the equal-weight portfolio.

## Notes

- Matplotlib runs headless via the Agg backend; a local cache is stored in `mpl-cache/`.
- All computations rely solely on the provided Excel file; no external data is fetched.
