from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


@dataclass
class Perf:
    mean_m: float
    vol_m: float
    sharpe_m: float
    ann_ret: float
    ann_vol: float
    ann_sharpe: float
    max_dd: float


def equity_curve(r: np.ndarray) -> np.ndarray:
    return np.cumprod(1.0 + r)


def max_drawdown(r: np.ndarray) -> float:
    eq = equity_curve(r)
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    return float(dd.min())


def perf_stats(r: np.ndarray) -> Perf:
    r = np.asarray(r, dtype=float)
    mean_m = float(np.mean(r))
    vol_m = float(np.std(r, ddof=1))
    sharpe_m = float(mean_m / vol_m) if vol_m > 0 else float("nan")

    ann_ret = (1.0 + mean_m) ** 12 - 1.0
    ann_vol = vol_m * math.sqrt(12.0)
    ann_sharpe = (mean_m / vol_m) * math.sqrt(12.0) if vol_m > 0 else float("nan")

    mdd = max_drawdown(r)
    return Perf(mean_m, vol_m, sharpe_m, ann_ret, ann_vol, ann_sharpe, mdd)


def optimal_w_for_max_sharpe(
    alpha: np.ndarray,
    hedge: np.ndarray,
    w_min: float = -2.0,
    w_max: float = 2.0,
    step: float = 0.001,
) -> float:
    """
    Grid search for w that maximizes monthly Sharpe of (alpha + w*hedge).
    """
    ws = np.arange(w_min, w_max + step, step)
    best_w = 0.0
    best_sh = -1e18

    for w in ws:
        r = alpha + w * hedge
        m = np.mean(r)
        v = np.std(r, ddof=1)
        if v <= 0:
            continue
        sh = m / v
        if sh > best_sh:
            best_sh = sh
            best_w = float(w)

    return best_w


def save_weight_sweep_plots(
    alpha: np.ndarray,
    hedge: np.ndarray,
    w_opt: float,
    out_dir: Path,
    w_min: float = -0.5,
    w_max: float = 0.5,
    step: float = 0.001,
) -> None:
    """
    Creates and saves 4 plots:
      - Sharpe vs w
      - Mean vs w
      - Vol vs w
      - Max Drawdown vs w
    """
    ws = np.arange(w_min, w_max + step, step)

    means = np.array([np.mean(alpha + w * hedge) for w in ws])
    vols = np.array([np.std(alpha + w * hedge, ddof=1) for w in ws])
    sharpes = means / vols
    mdds = np.array([max_drawdown(alpha + w * hedge) for w in ws])

    # 1) Sharpe vs w
    plt.figure()
    plt.plot(ws, sharpes)
    plt.axvline(w_opt, linestyle="--")
    plt.title("Sharpe vs Hedge Weight (w)")
    plt.xlabel("Hedge weight w (portfolio = Alpha + w * Hedge)")
    plt.ylabel("Monthly Sharpe (mean / vol)")
    plt.tight_layout()
    plt.savefig(out_dir / "sharpe_vs_w.png", dpi=200)
    plt.close()

    # 2) Mean vs w
    plt.figure()
    plt.plot(ws, means)
    plt.axvline(w_opt, linestyle="--")
    plt.title("Monthly Mean Return vs Hedge Weight (w)")
    plt.xlabel("Hedge weight w")
    plt.ylabel("Monthly mean return")
    plt.tight_layout()
    plt.savefig(out_dir / "mean_vs_w.png", dpi=200)
    plt.close()

    # 3) Vol vs w
    plt.figure()
    plt.plot(ws, vols)
    plt.axvline(w_opt, linestyle="--")
    plt.title("Monthly Volatility vs Hedge Weight (w)")
    plt.xlabel("Hedge weight w")
    plt.ylabel("Monthly volatility (std dev)")
    plt.tight_layout()
    plt.savefig(out_dir / "vol_vs_w.png", dpi=200)
    plt.close()

    # 4) Max Drawdown vs w
    plt.figure()
    plt.plot(ws, mdds)
    plt.axvline(w_opt, linestyle="--")
    plt.title("Max Drawdown vs Hedge Weight (w)")
    plt.xlabel("Hedge weight w")
    plt.ylabel("Max drawdown")
    plt.tight_layout()
    plt.savefig(out_dir / "maxdd_vs_w.png", dpi=200)
    plt.close()


def main() -> None:
    # Use current directory (where you run the script) for file lookup & outputs
    cwd = Path.cwd()
    xlsx = cwd / "alpha_strategy_plus_hedge_assignment_exercise.xlsx"
    if not xlsx.exists():
        raise FileNotFoundError(
            f"Could not find {xlsx}. Put the Excel file in the SAME folder where you run this script."
        )

    # Your sheet appears to have headers after 2 lines: Month, Alpha, Hedge
    df = pd.read_excel(xlsx, sheet_name="data", skiprows=2)
    df = df.dropna(subset=["Alpha", "Hedge"]).copy()

    alpha = df["Alpha"].to_numpy(dtype=float)
    hedge = df["Hedge"].to_numpy(dtype=float)

    corr = float(np.corrcoef(alpha, hedge)[0, 1])
    cov = float(np.cov(alpha, hedge, ddof=1)[0, 1])

    # Individual performance
    p_alpha = perf_stats(alpha)
    p_hedge = perf_stats(hedge)

    # Optimal hedge weight for max Sharpe
    w_opt = optimal_w_for_max_sharpe(alpha, hedge)
    combined = alpha + w_opt * hedge
    p_comb = perf_stats(combined)

    # Regression intuition beta = Cov(alpha, hedge) / Var(hedge)
    beta = cov / float(np.var(hedge, ddof=1))

    # Print results
    print("============================================================")
    print("Alpha + Hedge Exercise")
    print("Data window:", len(df), "months")
    print("From:", df['Month'].iloc[0], "To:", df['Month'].iloc[-1])
    print("------------------------------------------------------------")
    print(f"Correlation(Alpha, Hedge): {corr: .3f}")
    print(f"Beta of Alpha on Hedge:    {beta: .3f}")
    print("------------------------------------------------------------")

    def show(name: str, p: Perf) -> None:
        print(f"{name}:")
        print(f"  Mean (monthly):   {p.mean_m: .4%}")
        print(f"  Vol  (monthly):   {p.vol_m: .4%}")
        print(f"  Sharpe (monthly): {p.sharpe_m: .3f}")
        print(f"  Ann return:       {p.ann_ret: .2%}")
        print(f"  Ann vol:          {p.ann_vol: .2%}")
        print(f"  Ann Sharpe:       {p.ann_sharpe: .2f}")
        print(f"  Max Drawdown:     {p.max_dd: .2%}")
        print()

    show("Alpha alone", p_alpha)
    show("Hedge alone", p_hedge)

    print("------------------------------------------------------------")
    print(f"Optimal hedge weight (maximize Sharpe): w* = {w_opt: .3f}")
    show("Alpha + w*Hedge", p_comb)

    print("------------------------------------------------------------")
    print("Decision:")
    if p_comb.ann_sharpe > p_alpha.ann_sharpe and p_comb.max_dd > p_alpha.max_dd:
        print("- Hedge is ADDITIVE: improves Sharpe and reduces max drawdown.")
        print(f"- Suggested overlay weight: w ≈ {w_opt:.3f} (~10–15%).")
    elif p_comb.ann_sharpe > p_alpha.ann_sharpe:
        print("- Hedge improves Sharpe, but drawdown improvement is not clear.")
        print(f"- Suggested small overlay weight: w ≈ {w_opt:.3f}.")
    else:
        print("- Hedge is NOT clearly additive on a Sharpe basis in this sample.")
        print("- Consider w=0 or only a very small hedge for drawdown control.")
    print("============================================================")

    # Save plots
    save_weight_sweep_plots(alpha, hedge, w_opt, out_dir=cwd)
    print("Saved figures:")
    print(" - sharpe_vs_w.png")
    print(" - mean_vs_w.png")
    print(" - vol_vs_w.png")
    print(" - maxdd_vs_w.png")


if __name__ == "__main__":
    main()
