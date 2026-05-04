"""
Walk-Forward Analysis (WFA) for HYPE Basis Mean-Reversion Strategy
===================================================================
Method    : Rolling WFA (fixed IS window, step = OOS window)
IS window : 60 days = 1440 bars (1h)
OOS window: 30 days = 720 bars (1h)
Optimise  : Sharpe Ratio on IS  (score penalised if IS total return < 0)

Improvements vs original hype_basis.py grid-search:
  [1] Trade guard  : IS params rejected if trades < MIN_IS_TRADES or > MAX_IS_TRADES
  [2] Threshold min: removed 0.0001 (too tight → over-trades); minimum is now 0.00025
  [3] Funding signal: block LONG when 24h rolling funding mean > FUNDING_LONG_BLOCK
                      block SHORT when 24h rolling funding mean < FUNDING_SHORT_BLOCK
"""

import os
import itertools

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ──────────────────────────────────────────────
# 1. DATA LOADING
# ──────────────────────────────────────────────
DATA_DIR = os.path.dirname(os.path.abspath(__file__))

perp_df    = pd.read_csv(os.path.join(DATA_DIR, 'HYPE_1h_full.csv'))
spot_df    = pd.read_csv(os.path.join(DATA_DIR, '@107_1h_full.csv'))
funding_df = pd.read_csv(os.path.join(DATA_DIR, 'HYPE_funding.csv'),
                         parse_dates=['date_time'])

merged = pd.merge(perp_df, spot_df, on='t', suffixes=('_perp', '_spot'))
merged['date_time'] = pd.to_datetime(merged['t'])
merged = merged.iloc[:-1].reset_index(drop=True)

merged['basis'] = (merged['c_perp'] / merged['c_spot'] - 1).ffill()

df = merged[['date_time', 'c_perp', 'basis']].copy()
df.rename(columns={'c_perp': 'c', 'basis': 'premium'}, inplace=True)
df['returns'] = df['c'].pct_change()

# [3] Merge funding onto 1h bars (nearest match, forward-fill)
funding_df = funding_df.sort_values('date_time').drop_duplicates('date_time')
funding_df['date_time_hour'] = funding_df['date_time'].dt.floor('h')
funding_hourly = (funding_df.groupby('date_time_hour')['funding_rate']
                  .mean().reset_index()
                  .rename(columns={'date_time_hour': 'date_time'}))

df = pd.merge_asof(df.sort_values('date_time'),
                   funding_hourly.sort_values('date_time'),
                   on='date_time', direction='backward')
df['funding_rate'] = df['funding_rate'].ffill().fillna(0)
df = df.reset_index(drop=True)

print(f"Data loaded : {len(df)} bars  "
      f"[{df['date_time'].iloc[0].date()} → {df['date_time'].iloc[-1].date()}]")
print(f"Funding rate range: {df['funding_rate'].min():.6f} → {df['funding_rate'].max():.6f}  "
      f"(mean={df['funding_rate'].mean():.6f})")

# ──────────────────────────────────────────────
# 2. WFA CONFIGURATION
# ──────────────────────────────────────────────
IS_BARS  = 60 * 24     # 1440 bars
OOS_BARS = 30 * 24     # 720 bars
TRANSACTION_COST = 4e-4

# [1] Trade guard
MIN_IS_TRADES = 10
MAX_IS_TRADES = 300    # 150 trades/30d → prorated to 60d IS = 300

# [2] Threshold minimum raised to 0.00025 (removed 0.0001)
ROLLING_WINDOWS = [6, 12, 24, 48, 96]
THRESHOLDS      = [0.00025, 0.0005, 0.001]   # ← 0.0001 removed
STRATEGY_TYPES  = ['combined', 'long_only', 'short_only']

# [3] Funding signal thresholds
FUNDING_WINDOW      = 24    # rolling bars for funding mean
FUNDING_LONG_BLOCK  =  0.0001   # block long  when funding_ma > this
FUNDING_SHORT_BLOCK = -0.0001   # block short when funding_ma < this (rarely triggered)

PARAM_GRID = list(itertools.product(ROLLING_WINDOWS, THRESHOLDS, STRATEGY_TYPES))
print(f"Parameter combinations per fold: {len(PARAM_GRID)}  "
      f"(original: 60, after removing 0.0001 threshold: {len(PARAM_GRID)})")


# ──────────────────────────────────────────────
# 3. CORE BACKTEST FUNCTION
# ──────────────────────────────────────────────
def _backtest(sub_df: pd.DataFrame,
              rolling_window: int,
              threshold: float,
              strategy_type: str) -> tuple[dict, pd.DataFrame]:
    d = sub_df.copy()

    # Basis signal
    d['ma_premium'] = d['premium'].rolling(window=rolling_window).mean()
    d['deviation']  = d['premium'] - d['ma_premium']

    lt = -threshold
    st =  threshold

    if strategy_type == 'long_only':
        conditions = [d['deviation'] < lt]
        choices    = [1]
    elif strategy_type == 'short_only':
        conditions = [d['deviation'] > st]
        choices    = [-1]
    else:
        conditions = [d['deviation'] < lt, d['deviation'] > st]
        choices    = [1, -1]

    d['basis_signal'] = np.select(conditions, choices, default=0)

    # [3] Funding filter: suppress signal when carry cost is extreme
    d['funding_ma'] = d['funding_rate'].rolling(window=FUNDING_WINDOW).mean()
    d['signal'] = d['basis_signal'].copy()
    # Block long when funding is very high (expensive carry)
    d.loc[(d['signal'] == 1)  & (d['funding_ma'] > FUNDING_LONG_BLOCK),  'signal'] = 0
    # Block short when funding is very negative (expensive carry the other way)
    d.loc[(d['signal'] == -1) & (d['funding_ma'] < FUNDING_SHORT_BLOCK), 'signal'] = 0

    d['position'] = d['signal'].shift(1)
    d['trade']    = d['position'].diff().abs()
    d['tc']       = d['trade'] * TRANSACTION_COST
    d['strat_ret'] = d['position'] * d['returns'] - d['tc']

    cum = (1 + d['strat_ret']).cumprod()
    d['cum_strat'] = cum - 1
    d['cum_bh']    = (1 + d['returns']).cumprod() - 1

    total_ret = d['cum_strat'].iloc[-1]
    std       = d['strat_ret'].std()
    sharpe    = (d['strat_ret'].mean() / std * np.sqrt(252 * 24)) if std != 0 else 0.0

    roll_max = cum.cummax()
    max_dd   = ((cum - roll_max) / roll_max).min()
    num_trades = int(d['trade'].sum())

    metrics = {
        'total_return': total_ret,
        'sharpe':       sharpe,
        'max_dd':       max_dd,
        'num_trades':   num_trades,
    }
    return metrics, d


def _is_score(metrics: dict) -> float:
    """
    IS optimisation score.
    [1] Reject params with too few or too many trades.
    Penalise if IS total return is negative.
    """
    if metrics['num_trades'] < MIN_IS_TRADES:
        return -np.inf   # [1] too few trades → likely no signal
    if metrics['num_trades'] > MAX_IS_TRADES:
        return -np.inf   # [1] over-trades → transaction cost will kill OOS
    s = metrics['sharpe']
    return s if metrics['total_return'] >= 0 else s * 0.5


# ──────────────────────────────────────────────
# 4. ROLLING WFA LOOP
# ──────────────────────────────────────────────
def run_wfa(verbose: bool = True) -> list[dict]:
    n      = len(df)
    folds  = []
    start  = 0
    fold_n = 0

    while start + IS_BARS + OOS_BARS <= n:
        is_end  = start + IS_BARS
        oos_end = min(is_end + OOS_BARS, n)

        is_df  = df.iloc[start:is_end ].reset_index(drop=True)
        oos_df = df.iloc[is_end:oos_end].reset_index(drop=True)

        fold_n += 1

        # Grid search on IS
        best_score  = -np.inf
        best_params = None

        for rw, thresh, stype in PARAM_GRID:
            m, _ = _backtest(is_df, rw, thresh, stype)
            score = _is_score(m)
            if score > best_score:
                best_score  = score
                best_params = {'rolling_window': rw,
                               'threshold':      thresh,
                               'strategy_type':  stype}

        if best_params is None:
            if verbose:
                print(f"\nFold {fold_n}: no valid IS params found — skipping.")
            start += OOS_BARS
            continue

        oos_m, oos_df_result = _backtest(oos_df, **best_params)

        if verbose:
            print(
                f"\nFold {fold_n}  "
                f"IS [{is_df['date_time'].iloc[0].date()} → {is_df['date_time'].iloc[-1].date()}]  "
                f"OOS [{oos_df['date_time'].iloc[0].date()} → {oos_df['date_time'].iloc[-1].date()}]"
            )
            print(
                f"  Best IS params : rw={best_params['rolling_window']:>3}  "
                f"thresh={best_params['threshold']:.5f}  type={best_params['strategy_type']:<12}  "
                f"IS Sharpe={best_score:.3f}"
            )
            print(
                f"  OOS metrics    : Return={oos_m['total_return']*100:+.2f}%  "
                f"Sharpe={oos_m['sharpe']:.3f}  "
                f"MaxDD={oos_m['max_dd']*100:.2f}%  "
                f"Trades={oos_m['num_trades']}"
            )

        folds.append({
            'fold':           fold_n,
            'is_start':       is_df['date_time'].iloc[0],
            'is_end':         is_df['date_time'].iloc[-1],
            'oos_start':      oos_df['date_time'].iloc[0],
            'oos_end':        oos_df['date_time'].iloc[-1],
            'rw':             best_params['rolling_window'],
            'threshold':      best_params['threshold'],
            'strategy_type':  best_params['strategy_type'],
            'is_sharpe':      best_score,
            'oos_return':     oos_m['total_return'],
            'oos_sharpe':     oos_m['sharpe'],
            'oos_max_dd':     oos_m['max_dd'],
            'oos_num_trades': oos_m['num_trades'],
            '_oos_df':        oos_df_result,
        })

        start += OOS_BARS

    return folds


# ──────────────────────────────────────────────
# 5. SUMMARY
# ──────────────────────────────────────────────
def print_summary(folds: list[dict]) -> pd.DataFrame:
    rows = []
    for f in folds:
        rows.append({
            'Fold':         f['fold'],
            'OOS Start':    f['oos_start'].date(),
            'OOS End':      f['oos_end'].date(),
            'Rw':           f['rw'],
            'Thresh':       f['threshold'],
            'Strategy':     f['strategy_type'],
            'IS Sharpe':    round(f['is_sharpe'],   3),
            'OOS Return %': round(f['oos_return'] * 100, 2),
            'OOS Sharpe':   round(f['oos_sharpe'],  3),
            'OOS MaxDD %':  round(f['oos_max_dd'] * 100, 2),
            'OOS Trades':   f['oos_num_trades'],
        })
    summary = pd.DataFrame(rows)

    print('\n' + '='*80)
    print('WALK-FORWARD ANALYSIS SUMMARY  (w/ all improvements)')
    print('='*80)
    print(summary.to_string(index=False))

    oos_ret  = np.prod([1 + f['oos_return'] for f in folds]) - 1
    all_oos  = pd.concat([f['_oos_df']['strat_ret'] for f in folds], ignore_index=True)
    std_all  = all_oos.std()
    agg_sharpe = (all_oos.mean() / std_all * np.sqrt(252 * 24)) if std_all != 0 else 0

    print(f"\nAggregated OOS  → Total Return: {oos_ret*100:+.2f}%  |  Sharpe: {agg_sharpe:.3f}")
    print('='*80)
    return summary


# ──────────────────────────────────────────────
# 6. COMPARISON TABLE (original vs improved)
# ──────────────────────────────────────────────
ORIGINAL_RESULTS = {
    'folds': [
        {'fold':1, 'oos_return':-0.6438, 'oos_sharpe':-6.132, 'oos_max_dd':-0.6592, 'oos_num_trades':545,
         'rw':12, 'threshold':0.0001, 'strategy_type':'combined'},
        {'fold':2, 'oos_return': 0.0694, 'oos_sharpe': 3.296, 'oos_max_dd':-0.0365, 'oos_num_trades':62,
         'rw': 6, 'threshold':0.001,  'strategy_type':'long_only'},
        {'fold':3, 'oos_return': 0.1657, 'oos_sharpe': 3.327, 'oos_max_dd':-0.0796, 'oos_num_trades':174,
         'rw': 6, 'threshold':0.0005, 'strategy_type':'long_only'},
        {'fold':4, 'oos_return':-0.0063, 'oos_sharpe':-0.019, 'oos_max_dd':-0.0899, 'oos_num_trades':106,
         'rw': 6, 'threshold':0.0005, 'strategy_type':'long_only'},
    ],
    'total_return': -0.5587,
    'sharpe': -2.116,
}

def print_comparison(improved_folds: list[dict]) -> None:
    orig = ORIGINAL_RESULTS['folds']
    print('\n' + '='*80)
    print('COMPARISON: Original vs Improved')
    print('='*80)

    header = f"{'':>8} | {'Original':^42} | {'Improved':^42}"
    subhdr = f"{'Fold':>8} | {'Return%':>8} {'Sharpe':>7} {'MaxDD%':>7} {'Trades':>6} {'Params':>11} | " \
             f"{'Return%':>8} {'Sharpe':>7} {'MaxDD%':>7} {'Trades':>6} {'Params':>11}"
    print(header)
    print(subhdr)
    print('-'*97)

    for i, imp in enumerate(improved_folds):
        if i < len(orig):
            o = orig[i]
            o_params = f"rw{o['rw']}/t{o['threshold']:.4f}"
            i_params = f"rw{imp['rw']}/t{imp['threshold']:.4f}"
            print(
                f"{'Fold '+str(imp['fold']):>8} | "
                f"{o['oos_return']*100:>+8.2f}% {o['oos_sharpe']:>7.3f} {o['oos_max_dd']*100:>7.2f}% "
                f"{o['oos_num_trades']:>6} {o_params:>11} | "
                f"{imp['oos_return']*100:>+8.2f}% {imp['oos_sharpe']:>7.3f} {imp['oos_max_dd']*100:>7.2f}% "
                f"{imp['oos_num_trades']:>6} {i_params:>11}"
            )

    imp_total = np.prod([1 + f['oos_return'] for f in improved_folds]) - 1
    all_oos   = pd.concat([f['_oos_df']['strat_ret'] for f in improved_folds], ignore_index=True)
    std_all   = all_oos.std()
    imp_sharpe = (all_oos.mean() / std_all * np.sqrt(252 * 24)) if std_all != 0 else 0

    print('-'*97)
    print(
        f"{'TOTAL':>8} | "
        f"{ORIGINAL_RESULTS['total_return']*100:>+8.2f}% {ORIGINAL_RESULTS['sharpe']:>7.3f} "
        f"{'':>16} {'':>11} | "
        f"{imp_total*100:>+8.2f}% {imp_sharpe:>7.3f}"
    )
    print('='*80)


# ──────────────────────────────────────────────
# 7. PLOTS
# ──────────────────────────────────────────────
def plot_wfa(folds: list[dict]) -> None:
    fig = plt.figure(figsize=(18, 16))
    gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.5, wspace=0.35)

    # ── 1. Stitched OOS equity curve ──
    ax1 = fig.add_subplot(gs[0, :])
    cum_strat, cum_bh = 1.0, 1.0
    strat_series, bh_series, dates = [], [], []

    for f in folds:
        for _, row in f['_oos_df'].iterrows():
            cum_strat *= (1 + (row['strat_ret'] if not np.isnan(row['strat_ret']) else 0))
            cum_bh    *= (1 + (row['returns']   if not np.isnan(row['returns'])   else 0))
            strat_series.append(cum_strat - 1)
            bh_series.append(cum_bh - 1)
            dates.append(row['date_time'])

    ax1.plot(dates, [v * 100 for v in strat_series],
             label='WFA Strategy (OOS) — Improved', color='steelblue', linewidth=1.5)
    ax1.plot(dates, [v * 100 for v in bh_series],
             label='Buy & Hold', color='orange', linewidth=1.5, alpha=0.8)
    ax1.axhline(0, color='grey', linewidth=0.7, linestyle='--')

    colours = ['#e8f4f8', '#f8f0e8']
    for i, f in enumerate(folds):
        ax1.axvspan(f['oos_start'], f['oos_end'],
                    alpha=0.3, color=colours[i % 2])

    ax1.set_title('Stitched OOS Equity Curve vs Buy & Hold  (Improved)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Cumulative Return (%)')
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3)

    fold_labels  = [f'Fold {f["fold"]}' for f in folds]
    oos_returns  = [f['oos_return'] * 100 for f in folds]
    oos_sharpes  = [f['oos_sharpe'] for f in folds]

    # ── 2. OOS Return per fold — Before vs After ──
    ax2 = fig.add_subplot(gs[1, 0])
    orig_ret = [r['oos_return']*100 for r in ORIGINAL_RESULTS['folds']]
    x = np.arange(len(fold_labels))
    w = 0.35
    ax2.bar(x - w/2, orig_ret,    w, label='Original', color='#f28b82', edgecolor='white')
    ax2.bar(x + w/2, oos_returns, w, label='Improved', color='steelblue', edgecolor='white')
    ax2.axhline(0, color='grey', linewidth=0.8)
    ax2.set_title('OOS Return by Fold (%) — Before vs After', fontweight='bold')
    ax2.set_xticks(x); ax2.set_xticklabels(fold_labels)
    ax2.set_ylabel('Return (%)')
    ax2.legend(fontsize=9)
    ax2.grid(axis='y', alpha=0.3)

    # ── 3. OOS Sharpe per fold — Before vs After ──
    ax3 = fig.add_subplot(gs[1, 1])
    orig_sharpe = [r['oos_sharpe'] for r in ORIGINAL_RESULTS['folds']]
    ax3.bar(x - w/2, orig_sharpe, w, label='Original', color='#f28b82', edgecolor='white')
    ax3.bar(x + w/2, oos_sharpes, w, label='Improved', color='steelblue', edgecolor='white')
    ax3.axhline(0, color='grey', linewidth=0.8)
    ax3.set_title('OOS Sharpe by Fold — Before vs After', fontweight='bold')
    ax3.set_xticks(x); ax3.set_xticklabels(fold_labels)
    ax3.set_ylabel('Sharpe Ratio')
    ax3.legend(fontsize=9)
    ax3.grid(axis='y', alpha=0.3)

    # ── 4. OOS Trades — Before vs After ──
    ax4 = fig.add_subplot(gs[2, 0])
    orig_trades = [r['oos_num_trades'] for r in ORIGINAL_RESULTS['folds']]
    imp_trades  = [f['oos_num_trades'] for f in folds]
    ax4.bar(x - w/2, orig_trades, w, label='Original', color='#f28b82', edgecolor='white')
    ax4.bar(x + w/2, imp_trades,  w, label='Improved', color='steelblue', edgecolor='white')
    ax4.axhline(MAX_IS_TRADES // 2, color='tomato', linewidth=1, linestyle='--',
                label=f'Max OOS limit ({MAX_IS_TRADES//2})')
    ax4.set_title('OOS Trade Count — Before vs After', fontweight='bold')
    ax4.set_xticks(x); ax4.set_xticklabels(fold_labels)
    ax4.set_ylabel('# Trades')
    ax4.legend(fontsize=9)
    ax4.grid(axis='y', alpha=0.3)

    # ── 5. Funding rate over time ──
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.plot(df['date_time'], df['funding_rate'] * 100, color='teal', linewidth=0.8, alpha=0.7)
    ax5.axhline(FUNDING_LONG_BLOCK * 100,  color='tomato', linewidth=1, linestyle='--',
                label=f'Long block ({FUNDING_LONG_BLOCK:.4f})')
    ax5.axhline(FUNDING_SHORT_BLOCK * 100, color='royalblue', linewidth=1, linestyle='--',
                label=f'Short block ({FUNDING_SHORT_BLOCK:.4f})')
    ax5.set_title('HYPE Hourly Funding Rate (%)', fontweight='bold')
    ax5.set_ylabel('Funding Rate (%)')
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.3)

    # ── 6. Parameter stability ──
    ax6 = fig.add_subplot(gs[3, 0])
    rw_counts = pd.Series([f['rw'] for f in folds]).value_counts().sort_index()
    ax6.bar([str(x) for x in rw_counts.index], rw_counts.values, color='mediumpurple', edgecolor='white')
    ax6.set_title('Selected Rolling Window (# folds)', fontweight='bold')
    ax6.set_xlabel('Rolling Window (bars)')
    ax6.set_ylabel('Count')
    ax6.grid(axis='y', alpha=0.3)

    ax7 = fig.add_subplot(gs[3, 1])
    st_counts = pd.Series([f['strategy_type'] for f in folds]).value_counts()
    ax7.bar(st_counts.index, st_counts.values, color='teal', edgecolor='white')
    ax7.set_title('Selected Strategy Type (# folds)', fontweight='bold')
    ax7.set_ylabel('Count')
    ax7.grid(axis='y', alpha=0.3)

    imp_total = np.prod([1 + f['oos_return'] for f in folds]) - 1
    all_oos   = pd.concat([f['_oos_df']['strat_ret'] for f in folds], ignore_index=True)
    std_all   = all_oos.std()
    imp_sharpe = (all_oos.mean() / std_all * np.sqrt(252 * 24)) if std_all != 0 else 0

    fig.suptitle(
        f'HYPE Basis Mean-Reversion  |  Rolling WFA  (IS=60d / OOS=30d)\n'
        f'Improved OOS: Total Return {imp_total*100:+.2f}%  |  Sharpe {imp_sharpe:.3f}  '
        f'vs  Original: -55.87% | Sharpe -2.116',
        fontsize=12, fontweight='bold', y=1.01
    )

    out = os.path.join(DATA_DIR, 'wfa_improved_results.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"\nChart saved → {out}")
    plt.show()


def save_results(folds: list[dict], summary: pd.DataFrame) -> None:
    out = os.path.join(DATA_DIR, 'wfa_improved_fold_results.csv')
    summary.to_csv(out, index=False)
    print(f"Fold results saved → {out}")


# ──────────────────────────────────────────────
# 8. MAIN
# ──────────────────────────────────────────────
if __name__ == '__main__':
    folds   = run_wfa(verbose=True)
    summary = print_summary(folds)
    print_comparison(folds)
    save_results(folds, summary)
    plot_wfa(folds)
