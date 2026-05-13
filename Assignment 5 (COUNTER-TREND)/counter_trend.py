"""
Counter-trend assignment solution.

- Parses the provided Excel file with zipfile + xml.etree.
- Computes counter-trend daily signals, equity curve, Sharpe, and diagnostics.
- Produces matplotlib PNGs: equity curves, Sharpe vs P, and scenario PnL bars.

Run: `python3 counter_trend.py`
Outputs: console summary + PNG plots saved next to the script.
"""

from __future__ import annotations

import math
import os
import statistics
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import zipfile
import sys
from glob import glob
os.environ.setdefault("MPLCONFIGDIR", "/tmp")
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


# --------------------------- Excel loader --------------------------------- #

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
    """
    Returns a list of rows with keys: date, open, high, low, close.
    Stops when the date cell is missing or non-numeric.
    """
    zf = zipfile.ZipFile(xlsx_path)
    shared = _load_shared_strings(zf)
    root = ET.fromstring(zf.read(f"xl/worksheets/{sheet}.xml"))
    rows = root.findall(".//ns:row", _NS)

    # Header is on row index 1 (Excel row 2).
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

    header_row = read_row(rows[1])
    # Map column index to header name.
    headers = {idx: name for idx, name in header_row.items() if name}

    data: List[Dict[str, float]] = []
    for row_el in rows[2:]:
        r = read_row(row_el)
        date_val = r.get(0)
        if not isinstance(date_val, (int, float)):
            break
        open_ = float(r.get(1))
        high = float(r.get(2))
        low = float(r.get(3))
        close = float(r.get(4))
        data.append(
            {
                "date": int(date_val),  # yyyymmdd
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
            }
        )
    return data


# ------------------------ Strategy computation ---------------------------- #


@dataclass
class DayResult:
    date: int
    high: float
    low: float
    close: float
    day_range: float
    avg20: Optional[float]
    level_L: Optional[float]
    entry: Optional[float]
    strat_ret: float
    mkt_ret: float


def compute_strategy(prices: List[Dict[str, float]], p: float) -> List[DayResult]:
    results: List[DayResult] = []
    ranges: List[float] = []

    for i, row in enumerate(prices):
        date = row["date"]
        high = row["high"]
        low = row["low"]
        close = row["close"]
        day_range = high - low
        ranges.append(day_range)

        avg20 = None
        level_L = None
        entry = None
        strat_ret = 0.0

        if i >= 20:
            avg20 = sum(ranges[i - 20 : i]) / 20.0
            prev_high = prices[i - 1]["high"]
            level_L = prev_high - p * avg20
            if low <= level_L:
                entry = level_L
                strat_ret = (close - entry) / entry

        if i == 0:
            mkt_ret = 0.0
        else:
            prev_close = prices[i - 1]["close"]
            mkt_ret = (close - prev_close) / prev_close

        results.append(
            DayResult(
                date=date,
                high=high,
                low=low,
                close=close,
                day_range=day_range,
                avg20=avg20,
                level_L=level_L,
                entry=entry,
                strat_ret=strat_ret,
                mkt_ret=mkt_ret,
            )
        )
    return results


def compute_short_strategy(prices: List[Dict[str, float]], p: float) -> List[DayResult]:
    """
    Symmetric short counter-trend:
    - Compute avg20 range.
    - Upper level U = previous day's LOW + p * avg20 (a retracement above prior low).
    - If high >= U intraday, enter short at U; exit same-day close.
    """
    results: List[DayResult] = []
    ranges: List[float] = []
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
            prev_low = prices[i - 1]["low"]
            level_U = prev_low + p * avg20
            if high >= level_U:
                entry = level_U
                strat_ret = (entry - close) / entry  # short return

        if i == 0:
            mkt_ret = 0.0
        else:
            prev_close = prices[i - 1]["close"]
            mkt_ret = (close - prev_close) / prev_close

        results.append(
            DayResult(
                date=row["date"],
                high=high,
                low=low,
                close=close,
                day_range=day_range,
                avg20=avg20 if i >= 20 else None,
                level_L=None,
                entry=entry,
                strat_ret=strat_ret,
                mkt_ret=mkt_ret,
            )
        )
    return results


def sharpe_ratio(returns: Sequence[float], trading_days: int = 252) -> float:
    rets = [r for r in returns if r is not None]
    if len(rets) < 2 or statistics.pstdev(rets) == 0:
        return 0.0
    mean = statistics.mean(rets)
    std = statistics.pstdev(rets)
    return math.sqrt(trading_days) * mean / std


def sharpe_ratio_blank(returns: Sequence[float], mask: Sequence[bool], trading_days: int = 252) -> float:
    """
    Sharpe treating no-position days as blank (ignored).
    `returns` is full daily series; `mask` True where a position existed.
    """
    sel = [r for r, m in zip(returns, mask) if m and r is not None]
    if len(sel) < 2:
        return 0.0
    std = statistics.pstdev(sel)
    if std == 0:
        return 0.0
    mean = statistics.mean(sel)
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


def save_png_line(series: List[Tuple[str, Sequence[float]]], filename: Path, title: str, xs: Optional[Sequence[float]] = None, xlabel: str = "Index", ylabel: str = "Value"):
    # Matplotlib version (cleaner look now that matplotlib is available).
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    for name, vals in series:
        if xs and len(xs) == len(vals):
            ax.plot(xs, vals, label=name, linewidth=2, marker="o", markersize=4)
        else:
            ax.plot(vals, label=name, linewidth=2)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.savefig(filename, dpi=160)
    plt.close(fig)


def save_bar(labels: Sequence[str], values: Sequence[float], filename: Path, title: str, xlabel: str = "", ylabel: str = ""):
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    ax.bar(labels, values, color="#4f81bd", alpha=0.85)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    for idx, v in enumerate(values):
        ax.text(idx, v, f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    ax.grid(True, axis="y", alpha=0.2)
    fig.savefig(filename, dpi=160)
    plt.close(fig)


def save_matrix(counts: Dict[str, Dict[str, int]], totals: Dict[str, float], filename: Path, title: str):
    """
    Render a 2x2 matrix heatmap for counts, annotating both counts and total returns.
    """
    rows = ["Market Up", "Market Down"]
    cols = ["Strat Up", "Strat Down"]
    matrix_counts = [
        [counts["mkt_up"]["strat_up"], counts["mkt_up"]["strat_dn"]],
        [counts["mkt_dn"]["strat_up"], counts["mkt_dn"]["strat_dn"]],
    ]
    matrix_totals = [
        [totals["mkt_up_strat_up"], totals["mkt_up_strat_dn"]],
        [totals["mkt_dn_strat_up"], totals["mkt_dn_strat_dn"]],
    ]
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    im = ax.imshow(matrix_counts, cmap="Blues")
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(rows)))
    ax.set_xticklabels(cols)
    ax.set_yticklabels(rows)
    ax.set_title(title)
    # annotations: counts + total return
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{matrix_counts[i][j]} cnt\n{matrix_totals[i][j]:+.2f} ret",
                ha="center",
                va="center",
                fontsize=10,
                color="black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Count")
    fig.savefig(filename, dpi=160)
    plt.close(fig)


# --------------------------- Reporting helpers ---------------------------- #


def two_by_two(results: List[DayResult]) -> Dict[str, Dict[str, int]]:
    """
    Counts days (only when a strategy signal exists) across four scenarios:
    market up/down vs strategy up/down.
    """
    counts = {"mkt_up": {"strat_up": 0, "strat_dn": 0},
              "mkt_dn": {"strat_up": 0, "strat_dn": 0}}
    for r in results:
        if r.entry is None:
            continue
        mkt_up = r.mkt_ret >= 0
        strat_up = r.strat_ret >= 0
        counts["mkt_up" if mkt_up else "mkt_dn"]["strat_up" if strat_up else "strat_dn"] += 1
    return counts


def scenario_totals(results: List[DayResult]) -> Dict[str, float]:
    """
    Total strategy return (sum of daily returns) in each of the four scenarios.
    """
    totals = {"mkt_up_strat_up": 0.0, "mkt_up_strat_dn": 0.0, "mkt_dn_strat_up": 0.0, "mkt_dn_strat_dn": 0.0}
    for r in results:
        if r.entry is None:
            continue
        mkt_up = r.mkt_ret >= 0
        strat_up = r.strat_ret >= 0
        key = ("mkt_up_" if mkt_up else "mkt_dn_") + ("strat_up" if strat_up else "strat_dn")
        totals[key] += r.strat_ret
    return totals


# ------------------------------- Main ------------------------------------- #


def main():
    data = load_price_data(Path("COUNTER_TREND_DATA.xlsx"))
    print(f"Loaded {len(data)} rows from COUNTER_TREND_DATA.xlsx "
          f"({data[0]['date']} to {data[-1]['date']}).")

    base_p = 2.2
    base_results = compute_strategy(data, base_p)
    strat_rets = [r.strat_ret for r in base_results]
    mkt_rets = [r.mkt_ret for r in base_results]
    mask_trading = [r.entry is not None for r in base_results]
    # Short strategy summary (same-day exit)
    short_results = compute_short_strategy(data, base_p)
    short_rets = [r.strat_ret for r in short_results]
    short_mask = [r.entry is not None for r in short_results]

    strat_sharpe = sharpe_ratio(strat_rets)
    strat_sharpe_blank = sharpe_ratio_blank(strat_rets, mask_trading)
    bh_sharpe = sharpe_ratio(mkt_rets)
    signal_count = sum(1 for r in base_results if r.entry is not None)

    print(f"P={base_p:.1f}: signals={signal_count}, Sharpe(strategy, zero-fill)={strat_sharpe:.3f}, "
          f"Sharpe(strategy, blank days)={strat_sharpe_blank:.3f}, Sharpe(buy&hold)={bh_sharpe:.3f}")

    # Equity curves
    eq_strat = equity_curve(strat_rets)
    eq_bh = equity_curve(mkt_rets)
    eq_short = equity_curve(short_rets)
    save_png_line(
        [("Long counter-trend", eq_strat), ("Short counter-trend", eq_short), ("Buy & Hold", eq_bh)],
        Path("equity_curves.png"),
        title="Equity Curves (Long, Short, Buy & Hold)",
        xlabel="Days",
        ylabel="Equity (start=1.0)",
    )

    # Sweep P
    sweep_ps = [round(p, 1) for p in [2.2 - 0.2 * i for i in range(0, 8)] if p >= 0.8]
    sharpe_zero_list = []
    sharpe_blank_list = []
    short_sharpe_list = []
    short_sharpe_blank_list = []
    signal_list = []
    for p in sweep_ps:
        res = compute_strategy(data, p)
        rets = [r.strat_ret for r in res]
        mask = [r.entry is not None for r in res]
        sharpe_zero_list.append(sharpe_ratio(rets))
        sharpe_blank_list.append(sharpe_ratio_blank(rets, mask))
        signal_list.append(sum(mask))
        # short side sweep
        short_res = compute_short_strategy(data, p)
        short_rets_p = [r.strat_ret for r in short_res]
        short_mask_p = [r.entry is not None for r in short_res]
        short_sharpe_list.append(sharpe_ratio(short_rets_p))
        short_sharpe_blank_list.append(sharpe_ratio_blank(short_rets_p, short_mask_p))
    scaled_signals = [s / max(signal_list) if max(signal_list) > 0 else 0 for s in signal_list]
    # Sharpe vs P with dual y-axes (signals on right)
    fig, ax1 = plt.subplots(figsize=(12, 6), constrained_layout=True)
    ax1.plot(sweep_ps, sharpe_zero_list, label="Long Sharpe zero-fill", linewidth=2, color="#1b9e77")
    ax1.plot(sweep_ps, sharpe_blank_list, label="Long Sharpe blank-days", linewidth=2, linestyle="--", color="#1b9e77", alpha=0.6)
    ax1.plot(sweep_ps, short_sharpe_list, label="Short Sharpe zero-fill", linewidth=2, color="#d95f02")
    ax1.plot(sweep_ps, short_sharpe_blank_list, label="Short Sharpe blank-days", linewidth=2, linestyle="--", color="#d95f02", alpha=0.6)
    ax1.set_xlabel("P (retracement multiple)")
    ax1.set_ylabel("Sharpe")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(sweep_ps, scaled_signals, label="Signals (scaled)", linewidth=2, color="#4f81bd")
    ax2.set_ylabel("Signals (scaled 0-1)")

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="best")
    ax1.set_title("Sharpe vs P (Long & Short) + Signals (right axis)")
    fig.savefig("sharpe_vs_p.png", dpi=160)
    plt.close(fig)

    # 2x2 matrix for P=2.2 (long strategy)
    matrix = two_by_two(base_results)
    totals = scenario_totals(base_results)
    print("\n2x2 counts (signal days only, P=2.2):")
    print(f"  Market up & Strat up   : {matrix['mkt_up']['strat_up']}")
    print(f"  Market up & Strat down : {matrix['mkt_up']['strat_dn']}")
    print(f"  Market dn & Strat up   : {matrix['mkt_dn']['strat_up']}")
    print(f"  Market dn & Strat down : {matrix['mkt_dn']['strat_dn']}")

    print("\nTotal strategy returns by scenario (sum of daily % returns):")
    for k, v in totals.items():
        print(f"  {k}: {v:.4f}")
    print("\nInterpretation:")
    print("  Works best when market sells off intraday then partially rebounds (mkt_dn_strat_up, mkt_up_strat_up).")
    print("  Fails when selloff continues into the close (mkt_dn_strat_dn = falling knife).")

    # Short strategy summary
    short_sharpe = sharpe_ratio(short_rets)
    short_sharpe_blank = sharpe_ratio_blank(short_rets, short_mask)
    short_trades = sum(short_mask)
    dd_short = drawdown_curve(eq_short)
    print(f"\nShort strategy P={base_p:.1f}: trades={short_trades}, Sharpe(short, zero-fill)={short_sharpe:.3f}, Sharpe(short, blank days)={short_sharpe_blank:.3f}")

    save_matrix(
        counts=matrix,
        totals=totals,
        filename=Path("scenario_matrix.png"),
        title="2x2 Scenario Matrix (counts & total returns)",
    )

    print("\nSaved plots: equity_curves.png, sharpe_vs_p.png, scenario_matrix.png")
    print("Tip: open the PNGs directly or drag into the IDE.")


if __name__ == "__main__":
    main()
