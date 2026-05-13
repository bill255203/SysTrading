"""
FX assignment solutions.

Two models are reproduced from `ass_CURRENCY.pdf` using the supplied
spreadsheets:

1) **Basic Balance dollar model** (monthly)
   ln(TWI_t) = 4.54 + 0.000871 * BasicBalance_{t-L}
   Trade rule: go long USD when the model value exceeds the observed
   ln(TWI_t); otherwise short.  Positions are held one month.

2) **Carry trade basket** (daily)
   For each currency, go long when its target rate exceeds the US rate
   and short when it is lower.  Funding costs are ignored, so P&L comes
   only from spot moves (the `PC(%)` columns).  Positions can be
   throttled with a rate‑differential threshold.

Both strategies expose small helper functions plus a main section that
prints performance summaries so you can inspect the results quickly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
import matplotlib

# Use a non-interactive backend so figures save correctly in headless runs.
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Shared utilities

ROOT = Path(__file__).resolve().parent
BB_FILE = ROOT / "assignment_basic_balance_data.xlsx"
CR_FILE = ROOT / "assignment_carry_data.xlsx"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def _save_fig(name: str) -> Path:
    """Save current matplotlib figure under outputs/ and return the path."""

    path = OUT_DIR / name
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    return path


def _perf_stats(returns: pd.Series, periods_per_year: int) -> Dict[str, float]:
    """Return simple performance diagnostics for a return series."""

    r = returns.dropna()
    if r.empty:
        return {"cum": np.nan, "ann": np.nan, "sharpe": np.nan, "hit": np.nan}

    cum = (1.0 + r).prod() - 1.0
    ann = (1.0 + r).prod() ** (periods_per_year / len(r)) - 1.0
    vol = r.std()
    sharpe = np.sqrt(periods_per_year) * r.mean() / vol if vol > 0 else np.nan
    hit = (r > 0).mean()
    return {"cum": cum, "ann": ann, "sharpe": sharpe, "hit": hit}


# ---------------------------------------------------------------------------
# Basic Balance model


def load_basic_balance() -> pd.DataFrame:
    """Load and tidy the Basic Balance sheet."""

    df = pd.read_excel(BB_FILE, sheet_name="Basic Balance")
    df = df.rename(
        columns={
            "Unnamed: 0": "Date",
            "Basic Balance ": "BasicBalance",
            "Ln(TWI)": "LnTWI",
        }
    )
    df["Date"] = pd.to_datetime(df["Date"])
    df = df[["Date", "TWI", "LnTWI", "BasicBalance"]].dropna()
    return df.reset_index(drop=True)


def basic_balance_strategy(lag: int = 6, threshold: float = 0.0) -> pd.DataFrame:
    """
    Build the Basic Balance trading series.

    Parameters
    ----------
    lag : int
        Months to lag the Basic Balance input (1–6 as per assignment).
    threshold : float
        Minimum absolute gap between model and actual ln(TWI) required to trade.
        Expressed in ln-units (e.g. 0.02 ≈ ~2% on the index).
    """

    df = load_basic_balance()
    df["BB_lag"] = df["BasicBalance"].shift(lag)
    df["pred_ln"] = 4.54 + 0.000871 * df["BB_lag"]
    df["diff"] = df["pred_ln"] - df["LnTWI"]

    tradable = df["BB_lag"].notna()
    active = tradable & (np.abs(df["diff"]) > threshold)
    df["signal"] = 0.0
    df.loc[active, "signal"] = np.sign(df.loc[active, "diff"])

    # One‑month ahead dollar move
    df["fwd_ret"] = df["TWI"].shift(-1) / df["TWI"] - 1.0
    df["strategy_ret"] = df["signal"] * df["fwd_ret"]
    return df


def run_basic_balance() -> None:
    lags = range(1, 7)
    lag_rows: List[Dict[str, float]] = []
    strat_by_lag: Dict[int, pd.DataFrame] = {}
    for lag in lags:
        strat = basic_balance_strategy(lag=lag, threshold=0.0)
        stats = _perf_stats(strat["strategy_ret"], periods_per_year=12)
        lag_rows.append({"lag": lag, **stats})
        strat_by_lag[lag] = strat

    lag_table = pd.DataFrame(lag_rows).set_index("lag").round(4)
    print("Basic Balance – lag sweep (threshold = 0)")
    print(lag_table)

    best_lag = lag_table["cum"].idxmax()

    # Equity curves for lag 1 and lag 6 (prof asked for these comparisons)
    for lag in (1, 6):
        s = strat_by_lag[lag].set_index("Date")["strategy_ret"].dropna()
        equity = (1 + s).cumprod()
        plt.figure()
        plt.plot(equity.index, equity.values)
        plt.title(f"Equity Curve – Basic Balance (lag = {lag})")
        plt.xlabel("Date")
        plt.ylabel("Equity")
        plt.tight_layout()
        path = _save_fig(f"equity_lag{lag}.png")
        print(f"Saved {path}")

    # Sharpe vs lag chart
    plt.figure()
    lag_table["sharpe"].plot(marker="o")
    plt.title("Sharpe vs Lag")
    plt.xlabel("Lag (months)")
    plt.ylabel("Sharpe")
    plt.tight_layout()
    path = _save_fig("sharpe_vs_lag.png")
    print(f"Saved {path}")

    thresholds = [0, 0.01, 0.02, 0.03, 0.04, 0.05]
    thr_rows: List[Dict[str, float]] = []
    for thr in thresholds:
        strat = basic_balance_strategy(lag=best_lag, threshold=thr)
        stats = _perf_stats(strat["strategy_ret"], periods_per_year=12)
        thr_rows.append({"threshold": thr, **stats})

    thr_table = pd.DataFrame(thr_rows).set_index("threshold").round(4)
    print(f"\nBasic Balance – threshold sweep (lag = {best_lag})")
    print(thr_table)

    # Sharpe vs threshold chart
    plt.figure()
    thr_table["sharpe"].plot(marker="o")
    plt.title(f"Sharpe vs Threshold (lag = {best_lag})")
    plt.xlabel("Threshold (ln units)")
    plt.ylabel("Sharpe")
    plt.tight_layout()
    path = _save_fig("sharpe_vs_threshold.png")
    print(f"Saved {path}")

    # Drawdown for best lag
    best_series = strat_by_lag[best_lag].set_index("Date")["strategy_ret"].dropna()
    equity = (1 + best_series).cumprod()
    peak = equity.cummax()
    drawdown = (equity - peak) / peak
    plt.figure()
    plt.plot(drawdown.index, drawdown.values)
    plt.title(f"Drawdown – Basic Balance (lag = {best_lag})")
    plt.xlabel("Date")
    plt.ylabel("Drawdown")
    plt.tight_layout()
    path = _save_fig("drawdown_bestlag.png")
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Carry trade


def load_carry() -> pd.DataFrame:
    df = pd.read_excel(CR_FILE, header=2)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={"US ": "US", "Japan ": "Japan", "#Date": "Date"})

    def parse_mixed_date(x):
        if pd.isna(x):
            return pd.NaT
        # Excel serial date
        if isinstance(x, (int, float, np.integer, np.floating)):
            # very small / weird numbers are probably not valid Excel dates
            if x < 20000 or x > 60000:
                return pd.NaT
            return pd.to_datetime(x, unit="D", origin="1899-12-30", errors="coerce")
        return pd.to_datetime(x, errors="coerce")

    df["Date"] = df["Date"].apply(parse_mixed_date)

    # Drop invalid dates
    df = df.dropna(subset=["Date"])

    # Keep only a reasonable calendar range
    df = df[(df["Date"] >= "1980-01-01") & (df["Date"] <= "2035-12-31")]

    df = df.sort_values("Date").drop_duplicates(subset="Date").reset_index(drop=True)

    return df


CARRY_RATE_COLS = ["Brit", "Canada", "Euro", "Japan", "Swiss", "Aussie"]
CARRY_RET_COLS = ["PC(%)", "PC(%).1", "PC(%).2", "PC(%).3", "PC(%).4", "PC(%).5"]


def carry_trade_strategy(threshold: float = 0.0) -> pd.DataFrame:
    """
    Build daily carry-trade returns.

    Parameters
    ----------
    threshold : float
        Minimum rate differential (percentage points) required to open a trade.
        Example: 0.50 means ignore pairs unless |r_foreign - r_US| > 0.50.
    """

    df = load_carry()
    signals: Dict[str, np.ndarray] = {}
    pnl: Dict[str, np.ndarray] = {}

    for rate_col, ret_col in zip(CARRY_RATE_COLS, CARRY_RET_COLS):
        diff = df[rate_col] - df["US"]
        sig = np.where(np.abs(diff) > threshold, np.where(diff > 0, 1.0, -1.0), 0.0)
        signals[rate_col] = sig
        pnl[rate_col] = sig * (df[ret_col] / 100.0)  # PC(%) is already percent move

    ret_df = pd.DataFrame(pnl)
    ret_df.index = df["Date"]
    ret_df = ret_df.sort_index()

    # active share needs the same Date index; otherwise alignment makes all NaN
    active = (pd.DataFrame(signals) != 0).sum(axis=1)
    active.index = ret_df.index

    portfolio = ret_df.sum(axis=1)
    portfolio = portfolio.div(active.replace(0, np.nan))
    ret_df["portfolio"] = portfolio.fillna(0.0)
    return ret_df


def run_carry() -> None:
    thresholds = [0, 0.10, 0.25, 0.50]  # percentage points
    rows: List[Dict[str, float]] = []
    equity_plotted = False
    for thr in thresholds:
        ret_df = carry_trade_strategy(threshold=thr)
        stats = _perf_stats(ret_df["portfolio"], periods_per_year=252)
        rows.append({"threshold": thr, **stats})

        # Save one representative equity curve (threshold 0) for the report
        if not equity_plotted and thr == 0:
            equity = (1 + ret_df["portfolio"].dropna()).cumprod()
            plt.figure()
            plt.plot(equity.index, equity.values)
            plt.title("Equity Curve – Carry Trade (threshold = 0)")
            plt.xlabel("Date")
            plt.ylabel("Equity")
            plt.tight_layout()
            path = _save_fig("carry_equity_threshold0.png")
            print(f"Saved {path}")

            equity_plotted = True

    table = pd.DataFrame(rows).set_index("threshold").round(4)
    print("\nCarry Trade – threshold sweep (rate diff in pct points)")
    print(table)


if __name__ == "__main__":
    pd.set_option("display.width", 120)
    pd.set_option("display.max_columns", 12)

    print("Running Basic Balance and Carry Trade analyses…\n")
    run_basic_balance()
    run_carry()
