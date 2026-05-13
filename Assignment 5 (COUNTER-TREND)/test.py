"""
Baseline counter-trend (intraday exit) plus an experimental multi-day exit variant.

Run: python3 test.py
Outputs:
  - equity_curves_experimental.png
  - drawdown_curves_experimental.png
Console summary includes Sharpe, trade counts, and exposure.
Additional sweep plots:
  - sharpe_vs_hold.png
  - equity_vs_hold.png
  - maxdd_vs_hold.png
Default experimental exit: take profit if close >= prior high of entry day; otherwise force exit no later than day 3.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import sys
from glob import glob

# Try normal import; if not available, fall back to local .venv site-packages
try:
    import matplotlib
    import matplotlib.pyplot as plt
except ImportError:
    venv_paths = glob(".venv/lib/python*/site-packages")
    if venv_paths:
        sys.path.insert(0, venv_paths[0])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
else:
    matplotlib.use("Agg")
import xml.etree.ElementTree as ET
import zipfile


# --------------------------- Data loading --------------------------------- #

_NS = {"ns": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _col_to_index(col: str) -> int:
    idx = 0
    for c in col:
        idx = idx * 26 + (ord(c) - 64)
    return idx - 1


def _load_shared_strings(zf: zipfile.ZipFile) -> List[str]:
    xml = zf.read("xl/sharedStrings.xml")
    root = ET.fromstring(xml)
    shared = []
    for si in root.findall("ns:si", _NS):
        text = "".join(t.text or "" for t in si.findall(".//ns:t", _NS))
        shared.append(text)
    return shared


def load_price_data(xlsx_path: Path, sheet: str = "sheet1") -> List[Dict[str, float]]:
    zf = zipfile.ZipFile(xlsx_path)
    shared = _load_shared_strings(zf)
    root = ET.fromstring(zf.read(f"xl/worksheets/{sheet}.xml"))
    rows = root.findall(".//ns:row", _NS)

    def read_row(row_el) -> Dict[int, Optional[str]]:
        out: Dict[int, Optional[str]] = {}
        for c in row_el.findall("ns:c", _NS):
            ref = c.get("r")
            col = "".join(filter(str.isalpha, ref))
            idx = _col_to_index(col)
            t = c.get("t")
            v_el = c.find("ns:v", _NS)
            if v_el is None:
                out[idx] = None
                continue
            raw = v_el.text
            if t == "s":
                out[idx] = shared[int(raw)]
            else:
                try:
                    out[idx] = float(raw)
                except ValueError:
                    out[idx] = raw
        return out

    # header row index 1
    data: List[Dict[str, float]] = []
    for row_el in rows[2:]:
        r = read_row(row_el)
        date_val = r.get(0)
        if not isinstance(date_val, (int, float)):
            break
        data.append(
            {
                "date": int(date_val),
                "open": float(r.get(1)),
                "high": float(r.get(2)),
                "low": float(r.get(3)),
                "close": float(r.get(4)),
            }
        )
    return data


# --------------------------- Metrics helpers ------------------------------ #


def sharpe_ratio(returns: Sequence[float], trading_days: int = 252) -> float:
    rets = [r for r in returns if r is not None]
    if len(rets) < 2:
        return 0.0
    std = statistics.pstdev(rets)
    if std == 0:
        return 0.0
    mean = statistics.mean(rets)
    return math.sqrt(trading_days) * mean / std


def equity_curve(returns: Sequence[float]) -> List[float]:
    eq = [1.0]
    for r in returns:
        eq.append(eq[-1] * (1 + r))
    return eq[1:]


def drawdown_curve(eq: Sequence[float]) -> List[float]:
    dd = []
    peak = eq[0] if eq else 1.0
    for v in eq:
        peak = max(peak, v)
        dd.append((v - peak) / peak)
    return dd


# --------------------------- Baseline strategy ---------------------------- #


@dataclass
class DayResult:
    date: int
    strat_ret: float
    mkt_ret: float
    entry: Optional[float]


def compute_baseline(prices: List[Dict[str, float]], p: float) -> List[DayResult]:
    ranges: List[float] = []
    results: List[DayResult] = []
    for i, row in enumerate(prices):
        high = row["high"]
        low = row["low"]
        close = row["close"]
        day_range = high - low
        ranges.append(day_range)

        strat_ret = 0.0
        entry = None
        if i >= 20:
            avg20 = sum(ranges[i - 20 : i]) / 20.0
            prev_high = prices[i - 1]["high"]
            level_L = prev_high - p * avg20
            if low <= level_L:
                entry = level_L
                strat_ret = (close - entry) / entry

        mkt_ret = 0.0 if i == 0 else (close - prices[i - 1]["close"]) / prices[i - 1]["close"]
        results.append(DayResult(date=row["date"], strat_ret=strat_ret, mkt_ret=mkt_ret, entry=entry))
    return results


# ----------------------- Experimental multi-day strategy ------------------ #


@dataclass
class ExpDay:
    date: int
    daily_ret: float
    mkt_ret: float
    in_pos: int


def compute_experimental(prices: List[Dict[str, float]], p: float, max_hold_days: int = 17):
    ranges: List[float] = []
    daily: List[ExpDay] = []
    trade_returns: List[float] = []

    in_pos = False
    entry_price = None
    entry_prev_high = None
    entry_idx = None

    for i, row in enumerate(prices):
        high = row["high"]
        low = row["low"]
        close = row["close"]
        day_range = high - low
        ranges.append(day_range)

        mkt_ret = 0.0 if i == 0 else (close - prices[i - 1]["close"]) / prices[i - 1]["close"]
        day_ret = 0.0
        pos_flag = 1 if in_pos else 0

        if not in_pos and i >= 20:
            avg20 = sum(ranges[i - 20 : i]) / 20.0
            prev_high = prices[i - 1]["high"]
            level_L = prev_high - p * avg20
            if low <= level_L:
                # enter
                in_pos = True
                entry_price = level_L
                entry_prev_high = prev_high
                entry_idx = i
                pos_flag = 1
                day_ret = (close - entry_price) / entry_price
        elif in_pos:
            prev_close = prices[i - 1]["close"]
            day_ret = (close - prev_close) / prev_close
            holding_days = i - entry_idx + 1
            exit_trigger = (close >= entry_prev_high) or (holding_days >= max_hold_days)
            if exit_trigger:
                trade_returns.append((close - entry_price) / entry_price)
                in_pos = False
                entry_price = None
                entry_prev_high = None
                entry_idx = None
                pos_flag = 0  # exit end of day

        daily.append(ExpDay(date=row["date"], daily_ret=day_ret, mkt_ret=mkt_ret, in_pos=pos_flag))
    return daily, trade_returns


# ------------------------------- Plotting --------------------------------- #


def save_line(series: List[Tuple[str, Sequence[float]]], filename: Path, title: str, xlabel: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    for name, vals in series:
        ax.plot(vals, label=name, linewidth=2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(filename, dpi=160)
    plt.close(fig)


def save_hist(data: Sequence[float], filename: Path, title: str, bins: int = 30, xlabel: str = "Value"):
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    ax.hist(data, bins=bins, edgecolor="white", alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequency")
    ax.grid(True, alpha=0.2)
    fig.savefig(filename, dpi=160)
    plt.close(fig)


# ------------------------------- Main ------------------------------------- #


def main():
    data = load_price_data(Path("COUNTER_TREND_DATA.xlsx"))
    base_p = 2.2

    # Baseline
    base_results = compute_baseline(data, base_p)
    base_rets = [r.strat_ret for r in base_results]
    mkt_rets = [r.mkt_ret for r in base_results]
    base_sharpe = sharpe_ratio(base_rets)
    bh_sharpe = sharpe_ratio(mkt_rets)
    base_trades = sum(1 for r in base_results if r.entry is not None)

    # Experimental
    exp_daily, exp_trades = compute_experimental(data, base_p, max_hold_days=10)
    exp_rets = [d.daily_ret for d in exp_daily]
    exp_sharpe = sharpe_ratio(exp_rets)
    exp_exposure = sum(d.in_pos for d in exp_daily) / len(exp_daily) if exp_daily else 0

    # Equity curves
    eq_base = equity_curve(base_rets)
    eq_exp = equity_curve(exp_rets)
    eq_bh = equity_curve(mkt_rets)

    # Drawdowns
    dd_base = drawdown_curve(eq_base)
    dd_exp = drawdown_curve(eq_exp)
    dd_bh = drawdown_curve(eq_bh)

    # Reporting
    print(f"Baseline P={base_p}: trades={base_trades}, Sharpe(strategy)={base_sharpe:.3f}, Sharpe(buy&hold)={bh_sharpe:.3f}")
    print(f"Experimental P={base_p}: trades={len(exp_trades)}, exposure={exp_exposure:.3f}, Sharpe(strategy)={exp_sharpe:.3f}, Sharpe(buy&hold)={bh_sharpe:.3f}")

    # Plots
    save_line(
        [("Baseline", eq_base), ("Experimental", eq_exp), ("Buy & Hold", eq_bh)],
        Path("equity_curves_experimental.png"),
        title="Equity Curves (Baseline vs Experimental vs Buy&Hold)",
        xlabel="Days",
        ylabel="Equity (start=1.0)",
    )
    save_line(
        [("Baseline DD", dd_base), ("Experimental DD", dd_exp), ("Buy&Hold DD", dd_bh)],
        Path("drawdown_curves_experimental.png"),
        title="Drawdown Curves",
        xlabel="Days",
        ylabel="Drawdown",
    )

    # Parameter sweep for max_hold_days
    hold_list = list(range(1, 21))
    sharpe_vs_hold = []
    equity_vs_hold = []
    maxdd_vs_hold = []
    for h in hold_list:
        dly, _ = compute_experimental(data, base_p, max_hold_days=h)
        rets = [d.daily_ret for d in dly]
        sharpe_vs_hold.append(sharpe_ratio(rets))
        eq = equity_curve(rets)
        equity_vs_hold.append(eq[-1] if eq else 1.0)
        dd = drawdown_curve(eq) if eq else [0]
        maxdd_vs_hold.append(min(dd))

    # Plot sweep results
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    ax.plot(hold_list, sharpe_vs_hold, marker="o")
    ax.set_title("Sharpe vs Max Hold Days")
    ax.set_xlabel("Max Hold Days")
    ax.set_ylabel("Sharpe")
    ax.grid(True, alpha=0.3)
    fig.savefig("sharpe_vs_hold.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    ax.plot(hold_list, equity_vs_hold, marker="o")
    ax.set_title("Final Equity vs Max Hold Days")
    ax.set_xlabel("Max Hold Days")
    ax.set_ylabel("Final equity (start=1.0)")
    ax.grid(True, alpha=0.3)
    fig.savefig("equity_vs_hold.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    ax.plot(hold_list, maxdd_vs_hold, marker="o")
    ax.set_title("Max Drawdown vs Max Hold Days")
    ax.set_xlabel("Max Hold Days")
    ax.set_ylabel("Max drawdown")
    ax.grid(True, alpha=0.3)
    fig.savefig("maxdd_vs_hold.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
