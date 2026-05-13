#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Assignment PAIRS - full solution script (plots + README).

What it does:
- Loads Assignment_PAIRS_data.xlsx (two price series).
- Part I: Dickey-Fuller style regression on first 1000 obs + ADF (if statsmodels exists).
- Part II: Pairs trading strategies for lookback L in {5,10,20}:
    * spread_ret_L = ret_L(asset1) - ret_L(asset2)
    * z-score uses trailing 60-day mean/std (shifted by 1 to avoid lookahead)
    * entry: z >= +1 => SHORT spread, z <= -1 => LONG spread
    * exit: opposite threshold OR max holding days=5
    * sizing: inverse-vol weights using trailing 20-day vol of daily returns (shifted by 1)
- Saves plots:
    * zscore_L.png (with thresholds + entry/exit markers)
    * equity_curves.png
    * drawdowns.png
    * exposure.png
- Writes README.md with results + interpretation text.

Run:
  python3 pairs_full.py
Optional:
  python3 pairs_full.py --file Assignment_PAIRS_data.xlsx --asset1 White --asset2 Black
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd

# matplotlib (no style specified)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------------- helpers ------------------------------------ #

TRADING_DAYS = 252


def safe_name(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(s))


def annualized_return(daily_returns: pd.Series) -> float:
    # geometric annualized return
    daily_returns = daily_returns.dropna()
    if len(daily_returns) == 0:
        return 0.0
    equity = (1.0 + daily_returns).prod()
    years = len(daily_returns) / TRADING_DAYS
    if years <= 0:
        return 0.0
    return equity ** (1.0 / years) - 1.0


def annualized_vol(daily_returns: pd.Series) -> float:
    daily_returns = daily_returns.dropna()
    if len(daily_returns) < 2:
        return 0.0
    return float(daily_returns.std(ddof=1) * math.sqrt(TRADING_DAYS))


def sharpe(daily_returns: pd.Series) -> float:
    vol = annualized_vol(daily_returns)
    if vol == 0:
        return 0.0
    return annualized_return(daily_returns) / vol


def max_drawdown(equity: pd.Series) -> float:
    equity = equity.dropna()
    if len(equity) == 0:
        return 0.0
    roll_max = equity.cummax()
    dd = equity / roll_max - 1.0
    return float(dd.min())


def equity_curve(daily_returns: pd.Series) -> pd.Series:
    daily_returns = daily_returns.fillna(0.0)
    return (1.0 + daily_returns).cumprod()


def compute_drawdown(equity: pd.Series) -> pd.Series:
    roll_max = equity.cummax()
    return equity / roll_max - 1.0


def try_adfuller(x: pd.Series) -> Optional[dict]:
    """
    Optional ADF test (statsmodels). If not installed, return None.
    """
    try:
        from statsmodels.tsa.stattools import adfuller
        x = x.dropna().astype(float)
        res = adfuller(x.values, autolag="AIC")
        # res: (stat, pvalue, usedlag, nobs, critvalues, icbest)
        return {
            "adf_stat": float(res[0]),
            "p_value": float(res[1]),
            "used_lag": int(res[2]),
            "nobs": int(res[3]),
            "crit": {k: float(v) for k, v in res[4].items()},
            "icbest": float(res[5]),
        }
    except Exception:
        return None


def df_regression(spread: pd.Series) -> dict:
    """
    Manual Dickey-Fuller style regression:
      Δspread_t = alpha + beta * spread_{t-1} + eps_t

    Returns alpha, beta, t_stat(beta), p_value(beta) if statsmodels available,
    and half-life approximation based on beta.
    """
    s = spread.dropna().astype(float)
    ds = s.diff().dropna()
    lag = s.shift(1).loc[ds.index]

    X = np.column_stack([np.ones(len(lag)), lag.values])
    y = ds.values

    # OLS
    beta_hat, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    alpha, beta = float(beta_hat[0]), float(beta_hat[1])

    # Estimate standard error and t-stat (basic OLS)
    y_hat = X @ beta_hat
    resid = y - y_hat
    n = len(y)
    k = X.shape[1]
    sigma2 = float((resid @ resid) / max(n - k, 1))
    XtX_inv = np.linalg.pinv(X.T @ X)
    se_beta = math.sqrt(sigma2 * XtX_inv[1, 1]) if n > k else float("nan")
    t_stat = beta / se_beta if se_beta and se_beta > 0 else float("nan")

    # p-value if statsmodels exists (cleaner), else None
    p_value = None
    try:
        import statsmodels.api as sm
        model = sm.OLS(y, X).fit()
        p_value = float(model.pvalues[1])
        t_stat = float(model.tvalues[1])
    except Exception:
        pass

    # Half-life approximation (AR(1) style):
    # If Δs = beta*s_{t-1}, then s_t ≈ (1+beta) s_{t-1}
    # half-life = ln(0.5) / ln(1+beta)  (only if 0 < 1+beta < 1)
    half_life = None
    phi = 1.0 + beta
    if 0 < phi < 1:
        half_life = float(math.log(0.5) / math.log(phi))

    return {
        "alpha": alpha,
        "beta": beta,
        "t_stat_beta": t_stat,
        "p_value_beta": p_value,
        "half_life_days": half_life,
    }


# ----------------------------- strategy ----------------------------------- #

@dataclass
class StrategyResult:
    name: str
    daily_returns: pd.Series
    position: pd.Series
    equity: pd.Series
    drawdown: pd.Series
    trades: int
    exposure: float
    stats: dict


def run_pairs_strategy(
    prices: pd.DataFrame,
    asset1: str,
    asset2: str,
    lookback: int,
    z_window: int = 60,
    entry_z: float = 1.0,
    holding_days: int = 5,
    vol_lookback: int = 20,
) -> Tuple[pd.Series, pd.Series, pd.Series, int]:
    """
    Returns:
      daily_returns, position, zscore, trades
    position is +1 (long spread) / -1 (short spread) / 0 (flat), defined end-of-day.
    daily_returns is realized PnL on day t using position from t-1.
    """

    p1 = prices[asset1].astype(float)
    p2 = prices[asset2].astype(float)

    # daily returns for sizing/PnL
    r1 = p1.pct_change()
    r2 = p2.pct_change()

    # inverse-vol weights (shifted to avoid lookahead)
    vol1 = r1.rolling(vol_lookback).std().shift(1)
    vol2 = r2.rolling(vol_lookback).std().shift(1)
    inv1 = 1.0 / vol1.replace(0, np.nan)
    inv2 = 1.0 / vol2.replace(0, np.nan)
    w1 = inv1 / (inv1 + inv2)
    w2 = inv2 / (inv1 + inv2)

    # lookback returns for signal
    retL_1 = p1.pct_change(lookback)
    retL_2 = p2.pct_change(lookback)
    spread_ret = retL_1 - retL_2

    # z-score of spread_ret (shift mean/std by 1 day to prevent using today's value)
    mu = spread_ret.rolling(z_window).mean().shift(1)
    sd = spread_ret.rolling(z_window).std(ddof=1).shift(1)
    z = (spread_ret - mu) / sd

    idx = prices.index
    pos = pd.Series(0.0, index=idx)
    trades = 0

    in_trade = 0          # 0 = flat, +1 long spread, -1 short spread
    days_in_trade = 0

    for t in range(len(idx)):
        date = idx[t]
        zt = z.iloc[t]

        # if currently in a trade, check exit conditions
        if in_trade != 0:
            days_in_trade += 1

            # profit target = opposite threshold
            if in_trade == -1:  # short spread, want z to go down to -1
                hit_target = (zt <= -entry_z) if pd.notna(zt) else False
            else:               # long spread, want z to go up to +1
                hit_target = (zt >= +entry_z) if pd.notna(zt) else False

            time_stop = (days_in_trade >= holding_days)

            if hit_target or time_stop:
                in_trade = 0
                days_in_trade = 0

        # if flat, check entry (end-of-day signal)
        if in_trade == 0 and pd.notna(zt):
            if zt >= entry_z:
                in_trade = -1  # short spread: short asset1, long asset2
                days_in_trade = 0
                trades += 1
            elif zt <= -entry_z:
                in_trade = +1  # long spread: long asset1, short asset2
                days_in_trade = 0
                trades += 1

        pos.iloc[t] = in_trade

    # realized returns use position from previous day (trade entered end-of-day)
    # pair return for a long-spread position is (w1*r1 - w2*r2)
    pair_ret = (w1 * r1 - w2 * r2).fillna(0.0)
    daily_ret = pos.shift(1).fillna(0.0) * pair_ret
    daily_ret = daily_ret.fillna(0.0)

    return daily_ret, pos, z, trades


def summarize_strategy(name: str, daily_returns: pd.Series, position: pd.Series) -> dict:
    eq = equity_curve(daily_returns)
    dd = compute_drawdown(eq)
    stats = {
        "TotalReturn": float(eq.iloc[-1] - 1.0),
        "CAGR": float(annualized_return(daily_returns)),
        "AnnVol": float(annualized_vol(daily_returns)),
        "Sharpe": float(sharpe(daily_returns)),
        "MaxDD": float(max_drawdown(eq)),
        "Exposure": float((position.abs() > 0).mean()),
    }
    return stats


# ----------------------------- plots -------------------------------------- #

def plot_zscore(
    z: pd.Series,
    position: pd.Series,
    entry_z: float,
    title: str,
    outpath: Path,
):
    # find entry/exit points from position changes
    pos = position.fillna(0.0)
    change = pos.diff().fillna(pos)
    entries = change[change != 0.0].index  # includes both entry and exit changes

    plt.figure(figsize=(14, 5))
    plt.plot(z.index, z.values, linewidth=1, label="z-score")
    plt.axhline(0.0, linestyle=":", linewidth=1)
    plt.axhline(+entry_z, linestyle="--", linewidth=1, label=f"Short entry (+{entry_z}σ)")
    plt.axhline(-entry_z, linestyle="--", linewidth=1, label=f"Long entry (-{entry_z}σ)")

    # mark position changes (entries/exits)
    # green dot for long, red dot for short, black x for exit
    for dt in entries:
        if dt not in z.index:
            continue
        zt = z.loc[dt]
        if pd.isna(zt):
            continue
        if pos.loc[dt] == 1:
            plt.scatter([dt], [zt], marker="^", s=30)  # long entry
        elif pos.loc[dt] == -1:
            plt.scatter([dt], [zt], marker="v", s=30)  # short entry
        else:
            plt.scatter([dt], [zt], marker="x", s=25)  # exit

    plt.title(title)
    plt.ylabel("z-score")
    plt.xlabel("Date")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


def plot_equity_curves(equities: Dict[str, pd.Series], outpath: Path):
    plt.figure(figsize=(14, 6))
    for name, eq in equities.items():
        plt.plot(eq.index, eq.values, linewidth=1.5, label=name)
    plt.title("Pairs Trading Equity Curves")
    plt.ylabel("Growth of $1")
    plt.xlabel("Date")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


def plot_drawdowns(drawdowns: Dict[str, pd.Series], outpath: Path):
    plt.figure(figsize=(14, 6))
    for name, dd in drawdowns.items():
        plt.plot(dd.index, dd.values, linewidth=1.2, label=name)
    plt.title("Drawdowns (from peak)")
    plt.ylabel("Drawdown")
    plt.xlabel("Date")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


def plot_exposure(exposures: Dict[str, float], outpath: Path):
    names = list(exposures.keys())
    vals = [exposures[k] for k in names]
    plt.figure(figsize=(10, 4))
    plt.bar(names, vals)
    plt.title("Strategy Exposure (fraction of days invested)")
    plt.ylabel("Exposure")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


# ----------------------------- README ------------------------------------- #

def make_readme(
    outpath: Path,
    asset1: str,
    asset2: str,
    df_info: dict,
    adf_info: Optional[dict],
    stats_table: pd.DataFrame,
    note_text: str,
    plot_files: List[str],
):
    md = []
    md.append("# Assignment PAIRS — Pairs Trading (Pin-Ray Liao)\n")

    md.append("## What I did\n")
    md.append(f"- Pair: **{asset1} vs {asset2}**\n")
    md.append("- Part I: mean-reversion / stationarity check using a Dickey–Fuller style regression on the first 1000 observations, plus an ADF test (if available).\n")
    md.append("- Part II: trading strategies using lookback **5 / 10 / 20** days and z-score entry at ±1σ, with inverse-vol sizing and a max holding period of 5 days.\n")
    md.append("- Also built an equal-weight **combo** portfolio from the three strategies.\n")

    md.append("\n## Part I — Stationarity / Mean Reversion\n")
    md.append("### Manual Dickey–Fuller style regression\n")
    md.append("Regression form:  \\( \\Delta s_t = \\alpha + \\beta s_{t-1} + \\epsilon_t \\)\n")
    md.append(f"- alpha = {df_info['alpha']:.6f}\n")
    md.append(f"- beta  = {df_info['beta']:.6f}\n")
    md.append(f"- t-stat(beta) = {df_info['t_stat_beta']:.3f}\n")
    if df_info["p_value_beta"] is not None:
        md.append(f"- p-value(beta) = {df_info['p_value_beta']:.4f}\n")
    else:
        md.append("- p-value(beta) = (not available; statsmodels not installed)\n")

    if df_info["half_life_days"] is not None:
        md.append(f"- implied half-life ≈ {df_info['half_life_days']:.1f} days\n")
    else:
        md.append("- implied half-life: not well-defined (beta does not imply stable mean reversion)\n")

    if adf_info is not None:
        md.append("\n### Augmented Dickey–Fuller (ADF)\n")
        md.append(f"- ADF stat = {adf_info['adf_stat']:.3f}\n")
        md.append(f"- p-value  = {adf_info['p_value']:.4f}\n")
        md.append(f"- used lag = {adf_info['used_lag']}\n")
        md.append(f"- critical values = {adf_info['crit']}\n")
    else:
        md.append("\n### Augmented Dickey–Fuller (ADF)\n")
        md.append("- ADF test not available (statsmodels not installed).\n")

    md.append("\n**Interpretation (short):**\n")
    md.append(note_text + "\n")

    md.append("\n## Part II — Strategy Results (daily returns, cash when flat)\n")
    try:
        md.append(stats_table.to_markdown(index=False) + "\n")
    except Exception:
        md.append("```\n")
        md.append(stats_table.to_string(index=False))
        md.append("\n```\n")

    md.append("\n## Plots saved\n")
    for f in plot_files:
        md.append(f"- `{f}`\n")

    outpath.write_text("\n".join(md), encoding="utf-8")


# ----------------------------- main --------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="Assignment_PAIRS_data.xlsx", help="Excel file path")
    ap.add_argument("--asset1", default=None, help="Column name for asset1 (default: first column)")
    ap.add_argument("--asset2", default=None, help="Column name for asset2 (default: second column)")
    ap.add_argument("--lookbacks", default="5,10,20", help="Comma-separated lookbacks")
    ap.add_argument("--zwindow", type=int, default=60, help="z-score rolling window")
    ap.add_argument("--entry", type=float, default=1.0, help="entry threshold in sigma")
    ap.add_argument("--hold", type=int, default=5, help="max holding days")
    args = ap.parse_args()

    file_path = Path(args.file)
    if not file_path.exists():
        raise FileNotFoundError(f"Cannot find file: {file_path.resolve()}")

    # Try default read; if we fail to get two price columns, fall back to the
    # known header row in the provided template (row 6 zero-indexed).
    def load_prices_with_header(header_row: int | None) -> Tuple[pd.DataFrame, pd.Index]:
        tmp = pd.read_excel(file_path, header=header_row)
        cols = tmp.columns
        if "Date" in cols:
            tmp["Date"] = pd.to_datetime(tmp["Date"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
            tmp = tmp.set_index("Date")
        else:
            first = cols[0]
            try:
                maybe_date = pd.to_datetime(tmp[first], format="%Y-%m-%d %H:%M:%S", errors="coerce")
                if maybe_date.notna().mean() > 0.9:
                    tmp[first] = maybe_date
                    tmp = tmp.set_index(first)
            except Exception:
                pass
        return tmp, cols

    df, cols0 = load_prices_with_header(header_row=None)
    prices = df.select_dtypes(include=[np.number]).copy()

    if prices.shape[1] < 2:
        # fallback: the assignment sheet has headers on row 6
        df, cols0 = load_prices_with_header(header_row=6)
        prices = df.select_dtypes(include=[np.number]).copy()

    if prices.shape[1] < 2:
        raise ValueError("Need at least two numeric price columns in the Excel file.")

    # Prefer price columns that contain "close"
    close_cols = [c for c in prices.columns if "close" in str(c).lower()]
    if len(close_cols) >= 2:
        default_a1, default_a2 = close_cols[0], close_cols[1]
    else:
        default_a1, default_a2 = prices.columns[0], prices.columns[1]

    asset1 = args.asset1 or default_a1
    asset2 = args.asset2 or default_a2
    if asset1 not in prices.columns or asset2 not in prices.columns:
        raise ValueError(f"asset1/asset2 not found. Available numeric columns: {list(prices.columns)}")

    prices = prices[[asset1, asset2]].dropna()
    prices = prices.sort_index()

    lookbacks = [int(x.strip()) for x in args.lookbacks.split(",") if x.strip()]
    entry_z = float(args.entry)

    # ---------------- Part I ---------------- #
    spread = prices[asset1] - prices[asset2]
    spread_1000 = spread.iloc[:1000].copy()

    df_info = df_regression(spread_1000)
    adf_info = try_adfuller(spread_1000)

    # quick interpretation text (used in README)
    # rule-of-thumb: if ADF p-value > 0.05 => not strongly stationary
    interp_lines = []
    if adf_info is not None:
        p = adf_info["p_value"]
        if p <= 0.05:
            interp_lines.append(
                f"- The spread looks **stationary at the 5% level** (ADF p={p:.3f}), suggesting mean reversion is fairly convincing."
            )
        elif p <= 0.10:
            interp_lines.append(
                f"- The spread is **borderline mean-reverting** (ADF p={p:.3f}). This is supportive but not super strong at 5%."
            )
        else:
            interp_lines.append(
                f"- The spread is **not strongly stationary** (ADF p={p:.3f}). I would be cautious: mean reversion may be unstable across time."
            )
    else:
        interp_lines.append("- ADF not available, so I rely more on the DF regression beta sign and trading results.")

    if df_info["beta"] < 0:
        interp_lines.append(f"- DF regression beta is negative (beta={df_info['beta']:.4f}), consistent with mean reversion directionally.")
    else:
        interp_lines.append(f"- DF regression beta is not negative (beta={df_info['beta']:.4f}), which is not what we want for mean reversion.")

    if df_info["half_life_days"] is not None:
        interp_lines.append(f"- Estimated half-life is about **{df_info['half_life_days']:.1f} days** (rough approximation).")

    note_text = "\n".join(interp_lines)

    # ---------------- Part II ---------------- #
    results: Dict[str, StrategyResult] = {}
    equities: Dict[str, pd.Series] = {}
    drawdowns: Dict[str, pd.Series] = {}
    exposures: Dict[str, float] = {}

    plot_files: List[str] = []

    for L in lookbacks:
        daily_ret, pos, z, trades = run_pairs_strategy(
            prices=prices,
            asset1=asset1,
            asset2=asset2,
            lookback=L,
            z_window=args.zwindow,
            entry_z=entry_z,
            holding_days=args.hold,
            vol_lookback=20,
        )
        eq = equity_curve(daily_ret)
        dd = compute_drawdown(eq)
        stats = summarize_strategy(f"{L}-day", daily_ret, pos)

        name = f"{L}-day"
        results[name] = StrategyResult(
            name=name,
            daily_returns=daily_ret,
            position=pos,
            equity=eq,
            drawdown=dd,
            trades=trades,
            exposure=stats["Exposure"],
            stats=stats,
        )
        equities[name] = eq
        drawdowns[name] = dd
        exposures[name] = stats["Exposure"]

        z_plot = Path(f"zscore_{L}.png")
        plot_zscore(
            z=z,
            position=pos,
            entry_z=entry_z,
            title=f"Spread z-score (lookback={L}, zwin={args.zwindow})",
            outpath=z_plot,
        )
        plot_files.append(z_plot.name)

    # combo (equal weight of daily returns)
    # align indexes
    rets = [results[f"{L}-day"].daily_returns for L in lookbacks]
    combo_ret = pd.concat(rets, axis=1).mean(axis=1).fillna(0.0)
    combo_pos = pd.concat([results[f"{L}-day"].position for L in lookbacks], axis=1).mean(axis=1)
    # combo exposure: days where any strategy is in a trade
    combo_exposure = float((pd.concat([r.position.abs() for r in results.values()], axis=1).sum(axis=1) > 0).mean())

    combo_eq = equity_curve(combo_ret)
    combo_dd = compute_drawdown(combo_eq)
    combo_stats = {
        "TotalReturn": float(combo_eq.iloc[-1] - 1.0),
        "CAGR": float(annualized_return(combo_ret)),
        "AnnVol": float(annualized_vol(combo_ret)),
        "Sharpe": float(sharpe(combo_ret)),
        "MaxDD": float(max_drawdown(combo_eq)),
        "Exposure": combo_exposure,
    }

    equities["Combo (equal-weight)"] = combo_eq
    drawdowns["Combo (equal-weight)"] = combo_dd
    exposures["Combo"] = combo_exposure

    # plots: equity + drawdown + exposure
    plot_equity_curves(equities, Path("equity_curves.png"))
    plot_files.append("equity_curves.png")

    plot_drawdowns(drawdowns, Path("drawdowns.png"))
    plot_files.append("drawdowns.png")

    plot_exposure(exposures, Path("exposure.png"))
    plot_files.append("exposure.png")

    # table for README (and console)
    rows = []
    for L in lookbacks:
        name = f"{L}-day"
        r = results[name]
        rows.append({
            "Strategy": name,
            "Sharpe": round(r.stats["Sharpe"], 3),
            "TotalReturn": f"{r.stats['TotalReturn']*100:.1f}%",
            "CAGR": f"{r.stats['CAGR']*100:.2f}%",
            "AnnVol": f"{r.stats['AnnVol']*100:.2f}%",
            "MaxDD": f"{r.stats['MaxDD']*100:.2f}%",
            "Trades": int(r.trades),
            "Exposure": f"{r.stats['Exposure']*100:.1f}%",
        })

    rows.append({
        "Strategy": "Combo",
        "Sharpe": round(combo_stats["Sharpe"], 3),
        "TotalReturn": f"{combo_stats['TotalReturn']*100:.1f}%",
        "CAGR": f"{combo_stats['CAGR']*100:.2f}%",
        "AnnVol": f"{combo_stats['AnnVol']*100:.2f}%",
        "MaxDD": f"{combo_stats['MaxDD']*100:.2f}%",
        "Trades": "-",
        "Exposure": f"{combo_stats['Exposure']*100:.1f}%",
    })

    stats_table = pd.DataFrame(rows)

    # print to console
    print("=== Part I: Dickey-Fuller on first 1000 spread observations ===")
    print(f"DF alpha={df_info['alpha']:.6f}, beta={df_info['beta']:.6f}, t(beta)={df_info['t_stat_beta']:.3f}, p(beta)={df_info['p_value_beta']}")
    if df_info["half_life_days"] is not None:
        print(f"Half-life ≈ {df_info['half_life_days']:.1f} days")
    if adf_info is not None:
        print(f"ADF stat={adf_info['adf_stat']:.3f}, p-value={adf_info['p_value']:.4f}, crit(5%)={adf_info['crit'].get('5%', None)}")

    print("\n=== Part II: Strategy performance (daily returns, cash when flat) ===")
    print(stats_table.to_string(index=False))

    # write README
    make_readme(
        outpath=Path("README.md"),
        asset1=asset1,
        asset2=asset2,
        df_info=df_info,
        adf_info=adf_info,
        stats_table=stats_table,
        note_text=note_text,
        plot_files=plot_files,
    )

    print("\nSaved plots:")
    for f in plot_files:
        print(f" - {f}")
    print("Saved: README.md")


if __name__ == "__main__":
    main()
