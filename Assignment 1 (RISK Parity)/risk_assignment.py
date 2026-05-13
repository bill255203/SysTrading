"""Analysis script for the RISK assignment.

Reads `Assignment_RISK_data.xlsx` in the current directory and prints:
- Pairwise correlations for A1, A2, A3.
- Performance stats for each series, the equal-weight portfolio, and a 20-day inverse-vol portfolio.
- A simple predictability test of A3 using lagged A1/A2 with a sign-based trading rule.

Run with: `python3 risk_assignment.py`
"""

from __future__ import annotations
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd

TRADING_DAYS = 252
DATA_FILE = "Assignment_RISK_data.xlsx"

def equity_curve(r: pd.Series) -> pd.Series:
    r = r.dropna()
    return (1 + r).cumprod()

def drawdown_series(r: pd.Series) -> pd.Series:
    eq = equity_curve(r)
    peak = eq.cummax()
    return eq / peak - 1.0

def save_equity_plot(series: dict[str, pd.Series], filename: str, title: str, logy: bool = True) -> None:
    plt.figure()
    for name, s in series.items():
        s = s.dropna()
        if len(s) == 0:
            continue
        eq = equity_curve(s)
        plt.plot(eq.values, label=name)
    if logy:
        plt.yscale("log")
    plt.title(title)
    plt.xlabel("Day")
    plt.ylabel("Equity" + (" (log scale)" if logy else ""))
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()

def save_drawdown_plot(r: pd.Series, filename: str, title: str) -> None:
    dd = drawdown_series(r)
    if len(dd) == 0:
        return
    mdd = float(dd.min())
    plt.figure()
    plt.plot(dd.values)
    plt.title(f"{title} (max drawdown {mdd:.2%})")
    plt.xlabel("Day")
    plt.ylabel("Drawdown")
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()

def load_returns() -> pd.DataFrame:
    """Load return series and drop rows with NaNs in A1/A2/A3."""
    df = pd.read_excel(DATA_FILE)[["A1", "A2", "A3"]]
    return df.dropna().reset_index(drop=True)


def perf_stats(r: pd.Series) -> dict[str, float]:
    """Compute key performance statistics for a return series."""
    r = r.to_numpy()
    n = len(r)
    avg = np.nanmean(r)
    vol = np.nanstd(r, ddof=1)
    ann_return = (1 + avg) ** TRADING_DAYS - 1
    ann_vol = vol * np.sqrt(TRADING_DAYS)
    sharpe = (avg / vol) * np.sqrt(TRADING_DAYS) if vol > 0 else np.nan

    wealth = np.cumprod(1 + r)
    cumulative = wealth[-1] - 1
    cagr = (1 + cumulative) ** (TRADING_DAYS / n) - 1
    peak = np.maximum.accumulate(wealth)
    drawdown = (wealth - peak) / peak
    max_drawdown = drawdown.min()

    return {
        "cumulative": cumulative,
        "cagr": cagr,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
    }


def inverse_vol_portfolio(returns: pd.DataFrame, window: int = 20) -> pd.Series:
    """20-day trailing inverse-vol weights, shifted to avoid look-ahead."""
    trailing_vol = returns.rolling(window).std().shift(1)
    inv_vol = 1 / trailing_vol
    weights = inv_vol.div(inv_vol.sum(axis=1), axis=0)
    return (weights * returns).sum(axis=1).dropna()


def predict_a3(returns: pd.DataFrame, lag: int = 1):
    """Predict A3 using lagged A1/A2; returns beta, R2, and strategy stats."""
    X = returns[["A1", "A2"]].shift(lag)
    y = returns["A3"]
    data = pd.concat([X, y], axis=1).dropna()

    split = int(len(data) * 0.7)
    train, test = data.iloc[:split], data.iloc[split:]

    X_train = np.column_stack([np.ones(len(train)), train[["A1", "A2"]].to_numpy()])
    X_test = np.column_stack([np.ones(len(test)), test[["A1", "A2"]].to_numpy()])
    y_train = train["A3"].to_numpy()
    y_test = test["A3"].to_numpy()

    beta, _, _, _ = np.linalg.lstsq(X_train, y_train, rcond=None)
    preds = X_test @ beta

    ss_res = np.sum((y_test - preds) ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

    positions = np.sign(preds)
    strat_returns = positions * y_test
    strat_stats = perf_stats(pd.Series(strat_returns))

    preds_series = pd.Series(preds, index=test.index, name="pred")
    y_test_series = pd.Series(y_test, index=test.index, name="A3")
    baseline_returns = np.sign(preds_series) * y_test_series


    return (
        beta,
        r2,
        strat_stats,
        len(test),
        preds_series,
        y_test_series,
        X_train,
        X_test,
        y_train,
        y_test,
    )


def print_stats(label: str, stats: dict[str, float]) -> None:
    fmt = (
        f"{label:>12} | Cum: {stats['cumulative']*100:6.2f}%"
        f" | CAGR: {stats['cagr']*100:6.2f}%"
        f" | AnnRet: {stats['ann_return']*100:6.2f}%"
        f" | AnnVol: {stats['ann_vol']*100:6.2f}%"
        f" | Sharpe: {stats['sharpe']:5.2f}"
        f" | MaxDD: {stats['max_drawdown']*100:6.2f}%"
    )
    print(fmt)


def main():
    returns = load_returns()

    print("=== Config ===")
    print(f"Data file: {DATA_FILE}")
    print(f"Trading days/year: {TRADING_DAYS}")
    print(f"Rows loaded (after dropna): {len(returns)}")
    print(f"Columns: {list(returns.columns)}")
    print()

    print("=== Pairwise correlations (A1/A2/A3) ===")
    print(returns.corr())
    print()

    print("=== Individual series performance ===")
    for col in returns.columns:
        print_stats(col, perf_stats(returns[col]))
    print()

    eq_port = returns.mean(axis=1)
    print("=== Portfolios ===")
    print("Equal-weight parameters: weights = 1/3 each")
    print_stats("EqualWeight", perf_stats(eq_port))

    window = 20
    print(f"Inverse-vol parameters: window={window} days (trailing, shifted 1 day)")
    iv_port = inverse_vol_portfolio(returns, window=window)
    print_stats("InvVol20d", perf_stats(iv_port))
    print()

    lag = 1
    (
        beta,
        r2,
        strat_stats,
        n_test,
        preds_series,
        y_test_series,
        X_train,
        X_test,
        y_train,
        y_test,
    ) = predict_a3(returns, lag=lag)
    b0, b1, b2 = beta
    print(f"=== Predictability of A3 (lag={lag}, OLS on A1/A2) ===")
    print(f"beta0={b0:.6f}, beta_A1={b1:.6f}, beta_A2={b2:.6f}")
    print(f"Out-of-sample R2: {r2:.3f} (test n={n_test})")
    print("\n=== Baseline Strategy ===")
    print("Baseline: OLS sign(predicted A3)")
    print_stats("Baseline_sign", strat_stats)

    # === A1-only OLS variants ===
    lag_a1 = 1
    X_a1 = returns[["A1"]].shift(lag_a1)
    y_a1 = returns["A3"]
    data_a1 = pd.concat([X_a1, y_a1], axis=1).dropna()
    split_a1 = int(len(data_a1) * 0.7)
    train_a1, test_a1 = data_a1.iloc[:split_a1], data_a1.iloc[split_a1:]
    X_train_a1 = np.column_stack([np.ones(len(train_a1)), train_a1[["A1"]].to_numpy()])
    X_test_a1 = np.column_stack([np.ones(len(test_a1)), test_a1[["A1"]].to_numpy()])
    y_train_a1 = train_a1["A3"].to_numpy()
    y_test_a1 = test_a1["A3"].to_numpy()

    beta_a1, _, _, _ = np.linalg.lstsq(X_train_a1, y_train_a1, rcond=None)
    preds_a1 = X_test_a1 @ beta_a1
    pos_a1 = np.sign(preds_a1)
    ret_a1 = pos_a1 * y_test_a1
    a1_sign_stats = perf_stats(pd.Series(ret_a1))

    thr_a1 = pd.Series(preds_a1).std() * 0.25
    pos_a1_thr = pd.Series(preds_a1).apply(lambda x: 0 if abs(x) < thr_a1 else np.sign(x))
    ret_a1_thr = pos_a1_thr * y_test_a1
    a1_thresh_stats = perf_stats(ret_a1_thr.dropna())

    # === A2-only OLS plus B/D variants (to compare fairness)
    lag_a2 = 1
    X_a2 = returns[["A2"]].shift(lag_a2)
    y_a2 = returns["A3"]
    data_a2 = pd.concat([X_a2, y_a2], axis=1).dropna()
    split_a2 = int(len(data_a2) * 0.7)
    train_a2, test_a2 = data_a2.iloc[:split_a2], data_a2.iloc[split_a2:]
    X_train_a2 = np.column_stack([np.ones(len(train_a2)), train_a2[["A2"]].to_numpy()])
    X_test_a2 = np.column_stack([np.ones(len(test_a2)), test_a2[["A2"]].to_numpy()])
    y_train_a2 = train_a2["A3"].to_numpy()
    y_test_a2 = test_a2["A3"].to_numpy()
    beta_a2, _, _, _ = np.linalg.lstsq(X_train_a2, y_train_a2, rcond=None)
    preds_a2 = X_test_a2 @ beta_a2
    pos_a2 = np.sign(preds_a2)
    ret_a2 = pos_a2 * y_test_a2
    a2_sign_stats = perf_stats(pd.Series(ret_a2))

    thr_a2 = pd.Series(preds_a2).std() * 0.25
    pos_a2_thr = pd.Series(preds_a2).apply(lambda x: 0 if abs(x) < thr_a2 else np.sign(x))
    ret_a2_thr = pos_a2_thr * y_test_a2
    a2_thresh_stats = perf_stats(ret_a2_thr.dropna())

    # Strategy variants for comparison (relabelled order: A=ridge, B=threshold, C=vol-scaled, D=z-score, E=rolling)
    print("\n=== Predictor Ablation: A1 vs A2 ===")
    print_stats("A1_sign", a1_sign_stats)
    print_stats("A1_thresh", a1_thresh_stats)
    print_stats("A2_sign", a2_sign_stats)
    print_stats("A2_thresh", a2_thresh_stats)
    print("\nNote: A2 dominates A1 in isolation, but A1 is retained in later models for potential incremental information.")


    # --- compute all stats (unchanged logic) ---
    # z-score of A2
    mean20 = returns["A2"].rolling(20).mean().shift(1)
    std20 = returns["A2"].rolling(20).std().shift(1)
    z_a2 = (returns["A2"] - mean20) / std20
    pos_a_sign = np.sign(z_a2)
    pos_a_clip = np.clip(z_a2 / 2.0, -1.0, 1.0)  # k=2
    ret_a_sign = (pos_a_sign * returns["A3"]).dropna()
    ret_a_clip = (pos_a_clip * returns["A3"]).dropna()
    a_z_sign_stats = perf_stats(ret_a_sign)
    a_z_clip_stats = perf_stats(ret_a_clip)

    # threshold on static OLS preds
    thr = preds_series.std() * 0.25
    pos_b = preds_series.apply(lambda x: 0 if abs(x) < thr else np.sign(x))
    ret_b = pos_b * y_test_series
    b_thresh_stats = perf_stats(ret_b.dropna())

    # rolling regression (252-day window)
    window = 252
    a1 = returns["A1"].to_numpy()
    a2 = returns["A2"].to_numpy()
    a3 = returns["A3"].to_numpy()
    preds_roll = []
    rets_roll = []
    for t in range(window, len(returns)):
        Xw = np.column_stack([
            np.ones(window),
            a1[t - window : t],
            a2[t - window : t],
        ])
        yw = a3[t - window : t]
        beta_w, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
        x_t = np.array([1.0, a1[t - 1], a2[t - 1]])
        pred_t = x_t @ beta_w
        preds_roll.append(pred_t)
        rets_roll.append(a3[t])
    pos_c_old = np.sign(preds_roll)
    ret_c_old = pd.Series(pos_c_old) * pd.Series(rets_roll)
    c_roll_stats = perf_stats(ret_c_old)

    # volatility-scaled positions using static OLS preds
    target_vol = 0.10  # 10% annual target
    target_daily = target_vol / np.sqrt(TRADING_DAYS)
    vol20_a3 = returns["A3"].rolling(20).std().shift(1)
    scale = target_daily / vol20_a3
    pos_d_old = np.sign(preds_series) * scale.loc[preds_series.index]
    pos_d_old = pos_d_old.clip(-3.0, 3.0)  # cap leverage
    ret_d_old = pos_d_old * y_test_series
    d_vol_stats = perf_stats(ret_d_old.dropna())

    # ridge regression (lambda=10) on same 70/30 split
    lam = 10.0
    I = np.eye(3)
    I[0, 0] = 0.0  # do not regularize intercept
    XtX = X_train.T @ X_train
    XtY = X_train.T @ y_train
    beta_ridge = np.linalg.solve(XtX + lam * I, XtY)
    preds_ridge = X_test @ beta_ridge
    pos_e_old = np.sign(preds_ridge)
    ret_e_old = pos_e_old * y_test
    e_ridge_stats = perf_stats(pd.Series(ret_e_old))

    # ridge variants: tanh scaling (new), plus existing vols
    thr_e = pd.Series(preds_ridge).std() * 0.25
    pos_e_thr_old = pd.Series(preds_ridge).apply(lambda x: 0 if abs(x) < thr_e else np.sign(x))
    ret_e_thr_old = pos_e_thr_old * y_test
    e_ridge_thr_stats = perf_stats(ret_e_thr_old.dropna())

    # tanh-scaled position: pos = tanh(pred / sigma_pred)
    sigma_pred = pd.Series(preds_ridge).std()
    pos_tanh = np.tanh(preds_ridge / sigma_pred)
    ret_tanh = pos_tanh * y_test
    e_ridge_tanh_stats = perf_stats(pd.Series(ret_tanh))

    vol20_series = returns["A3"].rolling(20).std().shift(1)
    vol_for_preds = vol20_series.loc[preds_series.index]
    scale_e = target_daily / vol_for_preds.to_numpy()
    pos_e_vol_old = np.sign(preds_ridge) * scale_e
    pos_e_vol_old = np.clip(pos_e_vol_old, -3.0, 3.0)
    ret_e_vol_old = pos_e_vol_old * y_test
    e_ridge_vol_stats = perf_stats(pd.Series(ret_e_vol_old))

    # --- print in new narrative order ---
    print("\n=== Main Strategy Evolution (Model → Execution → Risk Control) ===")
    print("A) Ridge regression")
    print_stats("A_ridge", e_ridge_stats)

    print(f"B) Thresholded OLS preds (thr={thr:.4f})")
    print_stats("B_thresh", b_thresh_stats)

    print("C) Volatility-scaled OLS signal (target 10% ann, cap 3x)")
    print_stats("C_vol", d_vol_stats)

    print("C+ (extra) Ridge tanh-scaled (pos = tanh(pred/sigma_pred))")
    print_stats("C_tanh", e_ridge_tanh_stats)
    
    print("\n=== Failed / Underperforming Alternatives (for contrast) ===")
    print("D) A2 20d z-score")
    print_stats("D_z_sign", a_z_sign_stats)
    print_stats("D_z_clip", a_z_clip_stats)

    print(f"E) Rolling 252d OLS (train window={window})")
    print_stats("E_roll", c_roll_stats)

    print("\nConclusion: A2 consistently dominates A1 under identical trading rules.")
    
    # =========================
    # Plotting & saving figures
    # =========================
    # 1) Single series equity
    save_equity_plot(
        {
            "A1": returns["A1"],
            "A2": returns["A2"],
            "A3": returns["A3"],
        },
        filename="equity_series.png",
        title="Equity curves of A1 / A2 / A3",
        logy=True,
    )

    # 2) Portfolio equity + baseline strategy equity
    # NOTE: some strategies are out-of-sample (test set only). That's OK: we plot whatever segment exists.

    # baseline strategy returns reconstructed in main()
    baseline_returns = np.sign(preds_series) * y_test_series

    save_equity_plot(
        {
            "EqualWeight": eq_port,
            "InvVol20d": iv_port,
        },
        filename="equity_portfolios_strategy.png",
        title="Equity curves: portfolios",
        logy=True,
    )

    save_drawdown_plot(eq_port, "drawdown_equalweight.png", "EqualWeight drawdown")
    save_drawdown_plot(iv_port, "drawdown_invvol20.png", "InvVol20d drawdown")
    save_drawdown_plot(
        baseline_returns,
        "drawdown_baseline_sign.png",
        "Baseline_sign drawdown",
    )

    # 4) Main strategy evolution plot (keep your research advantage)
    # A) ridge strategy returns were computed as ret_e_old
    # B) thresholded OLS returns ret_b
    # C) vol-scaled OLS returns ret_d_old
    # C+ tanh-scaled returns ret_tanh
    # Baseline_sign included for reference
    save_equity_plot(
        {
            "A_ridge_sign": pd.Series(ret_e_old),
            "B_thresh_OLS": ret_b.dropna(),
            "C_vol_scaled": ret_d_old.dropna(),
            "C_tanh": pd.Series(ret_tanh),
            "Baseline_sign": baseline_returns,
        },
        filename="equity_strategy_evolution.png",
        title="Equity curves: main strategy evolution (A/B/C/C+/Baseline)",
        logy=True,
    )

    print("\nSaved figures:")
    print(" - equity_series.png")
    print(" - equity_portfolios_strategy.png")
    print(" - drawdown_equalweight.png")
    print(" - drawdown_invvol20.png")
    print(" - drawdown_baseline_sign.png")
    print(" - equity_strategy_evolution.png")


if __name__ == "__main__":
    main()
