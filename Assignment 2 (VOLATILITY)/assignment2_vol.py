import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================
# Load data
# =========================
DATA_PATH = "assignment_VOL_data.xlsx"  # put this in the same folder as the script
df0 = pd.read_excel(DATA_PATH)
df0["Date"] = pd.to_datetime(df0["Date"])

# Keep only what we need (assignment gives Date + Close)
df = df0[["Date", "Close"]].copy()

# =========================
# Indicators
# =========================
df["daily_ret"] = df["Close"].pct_change()

# 20-day trailing volatility of daily returns (daily stdev)
df["vol20"] = df["daily_ret"].rolling(20).std()

# 20-day historical return up to today (uses 21 prices)
df["ret20"] = df["Close"] / df["Close"].shift(20) - 1

# 20-day future return from today
df["fret20"] = df["Close"].shift(-20) / df["Close"] - 1


def zscore_trailing_prev(series: pd.Series, n: int = 250) -> pd.Series:
    """
    z_t = (x_t - mean(x_{t-1}...x_{t-n})) / std(x_{t-1}...x_{t-n})
    Uses ONLY the prior n values (excludes today).
    """
    mean_prev = series.shift(1).rolling(n).mean()
    std_prev = series.shift(1).rolling(n).std()
    return (series - mean_prev) / std_prev


df["zvol20"] = zscore_trailing_prev(df["vol20"], 250)
df["zret20"] = zscore_trailing_prev(df["ret20"], 250)
df["zfret20"] = zscore_trailing_prev(df["fret20"], 250)

# Remove rows without ALL required data (burn-in + last 20 days)
df_clean = df.dropna(subset=["zvol20", "zret20", "zfret20"]).copy()

# =========================
# Quintiles by zvol20
# =========================
# qcut makes equal-count quintiles (matches "sort then split into 5 segments")
df_clean["vol_q"] = pd.qcut(df_clean["zvol20"], 5, labels=[1, 2, 3, 4, 5])

grp = (
    df_clean.groupby("vol_q")
    .agg(
        count=("zvol20", "size"),
        avg_zvol=("zvol20", "mean"),
        avg_zret=("zret20", "mean"),
        avg_zfret=("zfret20", "mean"),
        avg_ret20=("ret20", "mean"),
        avg_fret20=("fret20", "mean"),
        avg_vol20=("vol20", "mean"),
    )
    .reset_index()
)

print("\n=== Quintile Summary ===")
print(grp)

# Overall correlations
corr_concurrent = df_clean[["zvol20", "zret20"]].corr().iloc[0, 1]
corr_leadlag = df_clean[["zvol20", "zfret20"]].corr().iloc[0, 1]
print("\nCorrelation(zvol20, zret20) =", corr_concurrent)
print("Correlation(zvol20, zfret20) =", corr_leadlag)

# =========================
# Plots (quintile averages)
# =========================
# 1) Concurrent: zvol20 vs zret20
plt.figure(figsize=(6, 4))
plt.plot(grp["avg_zvol"], grp["avg_zret"], marker="o")
plt.xlabel("Average zvol20 (by quintile)")
plt.ylabel("Average zret20 (by quintile)")
plt.title("Concurrent: Volatility vs Return (normalized)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("vol_quintile_concurrent.png", dpi=200)
plt.close()

# 2) Lead-lag: zvol20 vs zfret20
plt.figure(figsize=(6, 4))
plt.plot(grp["avg_zvol"], grp["avg_zfret"], marker="o")
plt.xlabel("Average zvol20 (by quintile)")
plt.ylabel("Average zfret20 (by quintile)")
plt.title("Lead-Lag: Volatility vs Future Return (normalized)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("vol_quintile_leadlag.png", dpi=200)
plt.close()

print("\nSaved plots:")
print(" - vol_quintile_concurrent.png")
print(" - vol_quintile_leadlag.png")

# =========================
# Extra credit: simple strategy + Information Ratio
# =========================
# Strategy: Long when zvol20 is in top quintile (Q5), else cash.
# Use lagged signal to avoid lookahead.
df_bt = df.dropna(subset=["daily_ret", "zvol20"]).copy()
df_bt["vol_q"] = pd.qcut(df_bt["zvol20"], 5, labels=[1, 2, 3, 4, 5])
df_bt["sig_long_high"] = (df_bt["vol_q"] == 5).astype(int)

df_bt["strat_ret"] = df_bt["sig_long_high"].shift(1) * df_bt["daily_ret"]


def info_ratio(r: pd.Series) -> float:
    r = r.dropna()
    if r.std() == 0:
        return np.nan
    return (r.mean() / r.std()) * np.sqrt(252)


def perf_stats(ret: pd.Series):
    ret = ret.dropna()
    equity = (1 + ret).cumprod()
    ann_ret = equity.iloc[-1] ** (252 / len(ret)) - 1
    ann_vol = ret.std() * np.sqrt(252)
    dd = equity / equity.cummax() - 1
    max_dd = dd.min()
    return ann_ret, ann_vol, max_dd


ir = info_ratio(df_bt["strat_ret"])
ann_ret, ann_vol, max_dd = perf_stats(df_bt["strat_ret"])

print("\n=== Strategy (Long only in Q5 zvol20) ===")
print("Information Ratio:", ir)
print("Annualized Return:", ann_ret)
print("Annualized Vol:", ann_vol)
print("Max Drawdown:", max_dd)
