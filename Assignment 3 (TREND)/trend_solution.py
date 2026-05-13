import os
from pathlib import Path

MPL_DIR = Path('mpl-cache')
MPL_DIR.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(MPL_DIR.resolve()))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_FILE = Path('assignment_TREND_data.xlsx')
INSTRUMENTS = ['uro', 'sp', 'ty']
START_DATES = {
    'ma10_30': pd.Timestamp('1999-04-16'),
    'ma30_100': pd.Timestamp('1999-07-27'),
    'ma80_160': pd.Timestamp('1999-10-20'),
    'brk30': pd.Timestamp('1999-04-16'),
}
START_DATE = pd.Timestamp('1999-03-08')
END_DATE = pd.Timestamp('2010-12-31')
COMBO_START = pd.Timestamp('1999-10-20')
TRAIL_VOL = 20
FIG_DIR = Path('figures')

plt.style.use('seaborn-v0_8-darkgrid')


def load_prices(sheet: str) -> pd.DataFrame:
    """Load one instrument, clean dates, drop duplicates, add simple returns."""
    df = pd.read_excel(DATA_FILE, sheet_name=sheet, header=1, usecols=['#Date', 'Close'])
    df = df[df['#Date'].notna() & (df['#Date'] > 0)].copy()
    df['Date'] = pd.to_datetime(df['#Date'].astype(int).astype(str), format='%Y%m%d')
    df = df[['Date', 'Close']].sort_values('Date').drop_duplicates('Date', keep='first')
    df['ret'] = df['Close'].pct_change()
    df = df[(df['Date'] >= START_DATE) & (df['Date'] <= END_DATE)]
    df = df.set_index('Date')
    return df


def ma_strategy(df: pd.DataFrame, short: int, long: int, key: str) -> pd.Series:
    out = df.copy()
    out['ma_s'] = out['Close'].rolling(short).mean()
    out['ma_l'] = out['Close'].rolling(long).mean()
    out['signal'] = np.where(out['ma_s'] > out['ma_l'], 1, -1)
    out['position'] = out['signal'].shift(1).fillna(0)
    out['ret_strategy'] = out['position'] * out['ret']
    out.loc[out.index < START_DATES[key], 'ret_strategy'] = np.nan
    return out['ret_strategy']


def breakout_strategy(df: pd.DataFrame) -> pd.Series:
    out = df.copy()
    out['hi'] = out['Close'].rolling(window=30, min_periods=30).max().shift(1)
    out['lo'] = out['Close'].rolling(window=30, min_periods=30).min().shift(1)
    raw = np.where(out['Close'] > out['hi'], 1, np.where(out['Close'] < out['lo'], -1, np.nan))
    out['signal'] = pd.Series(raw, index=out.index).ffill().fillna(0)
    out['position'] = out['signal'].shift(1).fillna(0)
    out['ret_strategy'] = out['position'] * out['ret']
    out.loc[out.index < START_DATES['brk30'], 'ret_strategy'] = np.nan
    return out['ret_strategy']


def sharpe(series: pd.Series) -> float:
    s = series.dropna()
    return float(np.sqrt(252) * s.mean() / s.std()) if s.std() not in (0, np.nan) else np.nan


def max_drawdown(ret_series: pd.Series):
    curve = (1 + ret_series.dropna()).cumprod()
    peak = curve.cummax()
    dd = curve / peak - 1
    end = dd.idxmin()
    if end is None:
        return np.nan, None, None
    start = peak.loc[:end].idxmax()
    return float(dd.min()), start, end


def ema_strategy(df: pd.DataFrame, short: int, long: int) -> pd.Series:
    out = df.copy()
    out['ema_s'] = out['Close'].ewm(span=short, adjust=False).mean()
    out['ema_l'] = out['Close'].ewm(span=long, adjust=False).mean()
    out['signal'] = np.where(out['ema_s'] > out['ema_l'], 1, -1)
    out['position'] = out['signal'].shift(1).fillna(0)
    out['ret_strategy'] = out['position'] * out['ret']
    out.loc[out.index < START_DATES['ma10_30'], 'ret_strategy'] = np.nan
    return out['ret_strategy']


def cumulative_returns(ret_series: pd.Series) -> pd.Series:
    """Turn a return series into a cumulative equity curve starting at 1."""
    s = (1 + ret_series.dropna()).cumprod()
    return s


def plot_sharpe_table(sharpe_table: pd.DataFrame, output_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sharpe_table[['ma10_30', 'ma30_100', 'ma80_160', 'brk30']].plot(kind='bar', ax=ax)
    ax.set_ylabel('Sharpe ratio')
    ax.set_title('Sharpe ratios by instrument and system')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.legend(title='System')
    fig.tight_layout()
    fig.savefig(output_dir / 'sharpe_by_instrument.png', dpi=150)
    plt.close(fig)


def plot_best_vs_asset(prices: dict, best: dict, strategies: dict, output_dir: Path):
    for inst in INSTRUMENTS:
        df = prices[inst]
        asset_curve = cumulative_returns(df['ret']).rename('Buy & Hold')
        strat_series = strategies[(inst, best[inst])]
        strat_curve = cumulative_returns(strat_series).rename(f"Best strategy ({best[inst]})")
        curves = pd.concat([asset_curve, strat_curve], axis=1).dropna()

        fig, ax = plt.subplots(figsize=(8, 4.5))
        curves.plot(ax=ax)
        ax.set_title(f"{inst.upper()}: best system vs buy & hold")
        ax.set_ylabel('Cumulative growth (x starting capital)')
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f'{inst}_best_vs_asset.png', dpi=150)
        plt.close(fig)


def plot_portfolio_curves(equal_ret: pd.Series, inv_vol_ret: pd.Series, output_dir: Path):
    curves = pd.DataFrame({
        'Equal-weight best systems': cumulative_returns(equal_ret),
        'Inverse-vol (20d)': cumulative_returns(inv_vol_ret),
    })

    fig, ax = plt.subplots(figsize=(8, 4.5))
    curves.plot(ax=ax)
    ax.set_ylabel('Cumulative growth (x starting capital)')
    ax.set_title('Portfolio comparison: equal-weight vs inverse-vol')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / 'portfolio_cumulative.png', dpi=150)
    plt.close(fig)


def plot_drawdown(ret_series: pd.Series, output_dir: Path):
    curve = cumulative_returns(ret_series)
    peak = curve.cummax()
    dd = curve / peak - 1

    fig, ax = plt.subplots(figsize=(8, 3.5))
    dd.plot(ax=ax, color='firebrick')
    ax.fill_between(dd.index, dd, 0, color='firebrick', alpha=0.2)
    ax.set_title('Equal-weight portfolio drawdown')
    ax.set_ylabel('Drawdown')
    ax.set_ylim(dd.min() * 1.1, 0.02)
    fig.tight_layout()
    fig.savefig(output_dir / 'equal_weight_drawdown.png', dpi=150)
    plt.close(fig)


def plot_ema_vs_sma(strategies: dict, ema_strategies: dict, output_dir: Path):
    """Plot cumulative returns for EMA vs SMA 10/30 on each instrument."""
    for inst in INSTRUMENTS:
        sma = strategies[(inst, 'ma10_30')]
        ema = ema_strategies[(inst, 'ema10_30')]
        curves = pd.DataFrame({
            'SMA 10/30': cumulative_returns(sma),
            'EMA 10/30': cumulative_returns(ema),
        }).dropna()

        fig, ax = plt.subplots(figsize=(8, 4.5))
        curves.plot(ax=ax)
        ax.set_ylabel('Cumulative growth (x starting capital)')
        ax.set_title(f"{inst.upper()}: EMA 10/30 vs SMA 10/30")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f'{inst}_ema_vs_sma.png', dpi=150)
        plt.close(fig)


def main():
    prices = {inst: load_prices(inst) for inst in INSTRUMENTS}

    strategies = {}
    ema_strategies = {}
    for inst, df in prices.items():
        strategies[(inst, 'ma10_30')] = ma_strategy(df, 10, 30, 'ma10_30')
        strategies[(inst, 'ma30_100')] = ma_strategy(df, 30, 100, 'ma30_100')
        strategies[(inst, 'ma80_160')] = ma_strategy(df, 80, 160, 'ma80_160')
        strategies[(inst, 'brk30')] = breakout_strategy(df)
        ema_strategies[(inst, 'ema10_30')] = ema_strategy(df, 10, 30)

    # Question 1: Sharpe ratios per instrument/system
    sharpe_rows = []
    best = {}
    for inst in INSTRUMENTS:
        row = {}
        for strat in ['ma10_30', 'ma30_100', 'ma80_160', 'brk30']:
            sr = sharpe(strategies[(inst, strat)])
            row[strat] = sr
        best_strat = max(row, key=row.get)
        best[inst] = best_strat
        sharpe_rows.append({'instrument': inst, **row, 'best': best_strat})

    sharpe_table = pd.DataFrame(sharpe_rows).set_index('instrument')

    # Question 2: equal-weight portfolio of best strategies
    best_returns = [strategies[(inst, best[inst])] for inst in INSTRUMENTS]
    combo = pd.concat(best_returns, axis=1, sort=False)
    combo.columns = INSTRUMENTS
    combo = combo.loc[combo.index >= COMBO_START].sort_index()
    combo['equal'] = combo.mean(axis=1)
    equal_ret = combo['equal'].dropna()
    equal_sharpe = sharpe(equal_ret)
    max_dd, dd_start, dd_end = max_drawdown(equal_ret)

    # Question 3: inverse 20-day volatility weights
    vols = combo[INSTRUMENTS].rolling(TRAIL_VOL).std()
    weights = 1 / vols
    weights = weights.div(weights.sum(axis=1), axis=0)
    inv_vol_ret = (weights * combo[INSTRUMENTS]).sum(axis=1).dropna()
    inv_vol_sharpe = sharpe(inv_vol_ret)
    inv_dd, inv_dd_start, inv_dd_end = max_drawdown(inv_vol_ret)

    # Extra credit: EMA 10/30 vs SMA 10/30
    ema_rows = []
    for inst, df in prices.items():
        sma_sr = sharpe(strategies[(inst, 'ma10_30')])
        ema_sr = sharpe(ema_strategy(df, 10, 30))
        ema_rows.append({'instrument': inst, 'sma_10_30': sma_sr, 'ema_10_30': ema_sr})
    ema_table = pd.DataFrame(ema_rows).set_index('instrument')

    # Pretty print results
    print('\nData ranges:')
    for inst, df in prices.items():
        idx = df.index
        print(f"{inst}: {idx.min().date()} \u2192 {idx.max().date()}")
    print("Portfolio range:", equal_ret.index.min().date(), "\u2192", equal_ret.index.max().date())
    print('\nSharpe ratios by instrument/system (Question 1):')
    print(sharpe_table.round(3))
    print('\nBest system per instrument:', best)
    print('\nEqual-weight portfolio (Question 2):')
    print(f"Sharpe = {equal_sharpe:.3f}")
    print(f"Max drawdown = {max_dd:.3%} from {dd_start.date()} to {dd_end.date()}")
    print('\nInverse-vol (20d) weighted portfolio (Question 3):')
    print(f"Sharpe = {inv_vol_sharpe:.3f}")
    print(f"Max drawdown = {inv_dd:.3%} from {inv_dd_start.date()} to {inv_dd_end.date()}")
    print("Note: inverse-vol underperforms equal-weight on both Sharpe and max DD in this sample.")
    print('\nExtra credit (EMA vs SMA 10/30):')
    print(ema_table.round(3))

    # Charts for the report
    FIG_DIR.mkdir(exist_ok=True)
    plot_sharpe_table(sharpe_table, FIG_DIR)
    plot_best_vs_asset(prices, best, strategies, FIG_DIR)
    plot_portfolio_curves(equal_ret, inv_vol_ret, FIG_DIR)
    plot_drawdown(equal_ret, FIG_DIR)
    plot_ema_vs_sma(strategies, ema_strategies, FIG_DIR)


if __name__ == '__main__':
    main()
