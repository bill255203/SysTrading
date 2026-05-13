# Counter-Trend Assignment Report

## Overview (what was built)

- Pure-Python backtest in `counter_trend.py` using the provided S&P 500 futures data (2003‑07‑01 to 2021‑02‑04).
- Long rule: enter intraday if price trades below `L = prior_high - P * avg20_range`; exit same-day close.
- Short (extra credit): mirror rule — enter at `U = prior_low + P * avg20_range`, exit same-day close.
- Extra credit: 2×2 scenario PnL, zero-fill vs blank-day Sharpe, short side, P-sweep for both long and short.

## Answers to the assignment questions

1. **Baseline long, P=2.2 — Sharpe and equity vs buy & hold**
   - Sharpe (long, zero-fill): -0.245; Sharpe (buy & hold): 0.500.
   - Equity curves in `equity_curves.png` (long, short, buy & hold).

2. **Zero vs blank on no-position days**
   - Zero-fill Sharpe (long): -0.245; blank-day Sharpe (long): -0.828.
   - Both reported for short side as well; shown per-P in `sharpe_vs_p.png`.

3. **P-sweep 2.2 → 0.8: does it work at any retracement level?**
   - Long: Sharpe deteriorates; no P in [0.8, 2.2] turns positive.
   - Short: Sharpe stays negative across the same range.
   - `sharpe_vs_p.png` plots long/short Sharpe (zero-fill & blank-day) plus signal counts.

4. **Signal quality degradation as P lowers**
   - Signals rise as P drops; both zero-fill and blank-day Sharpe decline, confirming quality loss. As expected, lowering P increases signal frequency but reduces signal quality.

5. **2×2 matrix (counts) for P=2.2**
   - Market up & strat up: 57; up/down: 6; down/up: 143; down/down: 190.
   - Heatmap `scenario_matrix.png` shows counts + cumulative returns by bucket.

6. **Total returns by scenario (extra credit #1)**
   - mkt_up_strat_up: +0.7579; mkt_up_strat_dn: -0.0354; mkt_dn_strat_up: +0.6727; mkt_dn_strat_dn: -1.6524.
   - Strategy works when intraday selloff rebounds; fails on “falling knife” days.

7. **Sharpe with blank vs zero for all P (extra credit #2)**
   - Both metrics reported in `sharpe_vs_p.png` for long and short sweeps.

8. **Short-side symmetric strategy (extra fun)**
   - Implemented and swept across P; no P in [0.8, 2.2] yields positive Sharpe. Included in equity/Sharpe plots.

## Experiment Setup

- Baseline retracement multiple: `P = 2.2` (per lecture example).
- Sensitivity sweep: `P` from 2.2 down to 0.8 in steps of 0.2.
- Performance metrics: daily returns, equity curve, annualized Sharpe ratio (252 trading days assumption), signal count.
- Comparison: buy‑and‑hold (continuous long) over same period.

## Key Results (Baseline P = 2.2)

- Signals: 396 trade days.
- Sharpe (strategy): **-0.245**.
- Sharpe (buy‑and‑hold): **0.500**.
- Scenario counts on signal days:
  - Market up & strategy up: 57
  - Market up & strategy down: 6
  - Market down & strategy up: 143
  - Market down & strategy down: 190
- Where it loses: heavy losses when signals occur in continuing down moves (market↓, strat↓ totals -1.65 in summed daily % returns).

## Sensitivity to P (long & short)

- Sweep P from 2.2 → 0.8 for **both long and short** sides.
- Lowering P (more aggressive entries) increases signal frequency but **long Sharpe deteriorates steadily**; no P in 0.8–2.2 turns the long strategy positive on this sample.
- Short side also fails to produce positive Sharpe at any P in that range.
- Plot `sharpe_vs_p.png` shows:
  - Long Sharpe (zero-fill & blank-day)
  - Short Sharpe (zero-fill & blank-day)
  - Scaled signal counts (right axis)

## Equity Curves

- `equity_curves.png`: buy‑and‑hold trends upward; counter‑trend drifts down, underscoring poor mean‑reversion edge in this period.

## How to Reproduce

- Run backtest & plots: `python3 counter_trend.py`
- Outputs:
  - `equity_curves.png` (long counter-trend, short counter-trend, buy & hold)
  - `sharpe_vs_p.png` (long/short Sharpe — zero-fill & blank-day — plus signal counts vs P)
  - `scenario_matrix.png` (2×2 heatmap of counts & total returns for P=2.2)
- Inspect code/logic in `counter_trend.py` (all in one file).

## Scenario PnL Interpretation (P = 2.2)

- **mkt_up_strat_up = +0.76**  
  Market finished up; strategy went long and gained. Classic “with-the-wind” day when an intraday selloff reversed successfully.
- **mkt_up_strat_dn = -0.04**  
  Market closed up but the trade lost. Likely triggered on a deep intraday dip that never fully retraced to the entry; rare (6 occurrences).
- **mkt_dn_strat_up = +0.67**  
  Market closed down but the trade won. Strategy bought the intraday plunge and caught a partial rebound before the close—this is the intended counter-trend sweet spot.
- **mkt_dn_strat_dn = -1.65 (problem area)**  
  Market down, strategy long, and it lost. These “falling knife” days dominate losses and are the main reason the overall Sharpe is negative.

## Sharpe conventions used

- **Zero-fill Sharpe**: treats no-position days as 0 return (reflects capital allocation, including idle cash).
- **Blank-day Sharpe**: ignores no-position days (isolates signal quality only). Both are printed for long and short strategies in `counter_trend.py`.
- The gap between the two shows impact of low trade frequency: as P decreases, signals increase but quality (blank-day Sharpe) deteriorates faster than the capital-allocation Sharpe.

## Short-side experiment

- Mirror of the long rule: enter short at `U = prior_low + P*avg20_range` if intraday high reaches U; exit at same-day close.
- Included in `equity_curves.png` and summary Sharpe stats (zero-fill and blank-day).

## Takeaways

- The counter‑trend long rule underperforms in a predominantly trending-up sample; mean‑reversion triggers often coincide with momentum‑driven sell‑offs.
- Tightening the threshold (smaller P) amplifies trade count but worsens return quality—signal quality degrades as expected.
- Buy‑and‑hold remains the superior choice over this horizon; adding filters (e.g., trend regime, volatility state) would be needed before relying on this counter‑trend signal.
