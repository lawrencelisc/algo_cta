"""
Walk-Forward Analysis v2 — Kalman + Z-score + Trend Filter
==========================================================
Strategy logic:
  • Estimate dynamic basis mean with a 1-D Kalman filter (random-walk state).
  • Compute residual z-score: z = (basis - μ_kalman) / σ_residual_rolling.
  • Trend filter: only allow LONG entries when perp price > EMA(trend_ema).
  • LONG-ONLY mean reversion (no short-side mean reversion).
       Entry: z <= -entry_z  AND  uptrend
       Exit : z >= -exit_z

WFA: Rolling, IS = 60 d (1440 bars), OOS = 30 d (720 bars)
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

# Funding (kept for reference / future use, NOT used as filter in v2)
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


# ──────────────────────────────────────────────
# 2. KALMAN FILTER (1-D random-walk state)
# ──────────────────────────────────────────────
def kalman_mean(values: np.ndarray, lam: float) -> np.ndarray:
    """
    1-D Kalman filter:
        State eq.       : x_t = x_{t-1} + w,  w ~ N(0, Q)
        Observation eq. : y_t = x_t + v,      v ~ N(0, R)
    `lam` = Q / R  (signal-to-noise ratio).
    Larger `lam` → faster tracking; smaller → smoother.
    Returns posterior mean estimate per bar.
    """
    n  = len(values)
    mu = np.full(n, np.nan)
    Q  = lam
    R  = 1.0
    p_post = 1.0

    first = 0
    while first < n and np.isnan(values[first]):
        first += 1
    if first >= n:
        return mu

    mu[first] = values[first]
    for t in range(first + 1, n):
        mu_pred = mu[t - 1]
        p_pred  = p_post + Q
        if np.isnan(values[t]):
            mu[t]   = mu_pred
            p_post  = p_pred
        else:
            K       = p_pred / (p_pred + R)
            mu[t]   = mu_pred + K * (values[t] - mu_pred)
            p_post  = (1 - K) * p_pred
    return mu


# ──────────────────────────────────────────────
# 3. WFA CONFIGURATION
# ──────────────────────────────────────────────
IS_BARS  = 60 * 24
OOS_BARS = 30 * 24
TRANSACTION_COST = 4e-4

MIN_IS_TRADES = 5
MAX_IS_TRADES = 300

# Parameter grid
LAMBDAS    = [1e-3, 1e-2, 1e-1]      # Kalman Q/R ratio (slow → fast)
Z_WINDOWS  = [48, 96]                # rolling window for residual std
ENTRY_ZS   = [1.5, 2.0, 2.5]
EXIT_ZS    = [0.0, 0.5]
TREND_EMAS = [50, 100, 200]

PARAM_GRID = list(itertools.product(LAMBDAS, Z_WINDOWS, ENTRY_ZS, EXIT_ZS, TREND_EMAS))
print(f"Parameter combinations per fold: {len(PARAM_GRID)}")


# ──────────────────────────────────────────────
# 4. CORE BACKTEST FUNCTION
# ──────────────────────────────────────────────
def _backtest(sub_df: pd.DataFrame,
              lam: float,
              z_window: int,
              entry_z: float,
              exit_z: float,
              trend_ema: int) -> tuple[dict, pd.DataFrame]:

    d = sub_df.copy().reset_index(drop=True)

    # Kalman dynamic mean of basis
    d['kf_mean'] = kalman_mean(d['premium'].values, lam=lam)

    # Residual + z-score
    d['residual']    = d['premium'] - d['kf_mean']
    d['resid_std']   = d['residual'].rolling(window=z_window, min_periods=z_window).std()
    d['z']           = d['residual'] / d['resid_std']

    # Trend filter (uptrend = perp price > EMA)
    d['ema']     = d['c'].ewm(span=trend_ema, adjust=False).mean()
    d['uptrend'] = d['c'] > d['ema']

    # ── Long-only mean-reversion with state machine ──
    pos = 0
    positions = np.zeros(len(d))
    for t in range(len(d)):
        z = d['z'].iat[t]
        up = bool(d['uptrend'].iat[t])
        if pd.isna(z):
            positions[t] = pos
            continue
        if pos == 0:
            if z <= -entry_z and up:
                pos = 1
        else:  # pos == 1
            if z >= -exit_z:
                pos = 0
        positions[t] = pos

    d['signal']   = positions
    d['position'] = d['signal'].shift(1).fillna(0)
    d['trade']    = d['position'].diff().abs().fillna(0)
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
    if metrics['num_trades'] < MIN_IS_TRADES:
        return -np.inf
    if metrics['num_trades'] > MAX_IS_TRADES:
        return -np.inf
    s = metrics['sharpe']
    return s if metrics['total_return'] >= 0 else s * 0.5


# ──────────────────────────────────────────────
# 5. ROLLING WFA LOOP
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

        best_score  = -np.inf
        best_params = None

        for lam, zw, ez, xz, te in PARAM_GRID:
            params = dict(lam=lam, z_window=zw, entry_z=ez, exit_z=xz, trend_ema=te)
            m, _   = _backtest(is_df, **params)
            score  = _is_score(m)
            if score > best_score:
                best_score  = score
                best_params = params

        if best_params is None:
            if verbose:
                print(f"\nFold {fold_n}: no valid IS params — skipping.")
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
                f"  Best IS params : λ={best_params['lam']:<6}  zw={best_params['z_window']:<3}  "
                f"entry={best_params['entry_z']:<4}  exit={best_params['exit_z']:<4}  "
                f"ema={best_params['trend_ema']:<3}  IS Sharpe={best_score:.3f}"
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
            **best_params,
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
# 6. SUMMARY & COMPARISON
# ──────────────────────────────────────────────
def print_summary(folds: list[dict]) -> pd.DataFrame:
    rows = []
    for f in folds:
        rows.append({
            'Fold':         f['fold'],
            'OOS Start':    f['oos_start'].date(),
            'OOS End':      f['oos_end'].date(),
            'λ':            f['lam'],
            'Zwin':         f['z_window'],
            'Entry':        f['entry_z'],
            'Exit':         f['exit_z'],
            'EMA':          f['trend_ema'],
            'IS Sharpe':    round(f['is_sharpe'], 3),
            'OOS Ret %':    round(f['oos_return'] * 100, 2),
            'OOS Sharpe':   round(f['oos_sharpe'], 3),
            'OOS MaxDD %':  round(f['oos_max_dd'] * 100, 2),
            'OOS Trades':   f['oos_num_trades'],
        })
    summary = pd.DataFrame(rows)

    print('\n' + '=' * 90)
    print('WFA v2 SUMMARY  (Kalman + Z-score + Trend filter, LONG-only reversion)')
    print('=' * 90)
    print(summary.to_string(index=False))

    oos_ret    = np.prod([1 + f['oos_return'] for f in folds]) - 1
    all_oos    = pd.concat([f['_oos_df']['strat_ret'] for f in folds], ignore_index=True)
    std_all    = all_oos.std()
    agg_sharpe = (all_oos.mean() / std_all * np.sqrt(252 * 24)) if std_all != 0 else 0
    print(f"\nAggregated OOS  →  Total Return: {oos_ret*100:+.2f}%  |  Sharpe: {agg_sharpe:.3f}")
    print('=' * 90)

    return summary


# Hard-coded baselines for 3-way comparison
ORIGINAL_FOLDS = [
    {'oos_return':-0.6438, 'oos_sharpe':-6.132, 'oos_max_dd':-0.6592, 'oos_num_trades':545},
    {'oos_return': 0.0694, 'oos_sharpe': 3.296, 'oos_max_dd':-0.0365, 'oos_num_trades':62 },
    {'oos_return': 0.1657, 'oos_sharpe': 3.327, 'oos_max_dd':-0.0796, 'oos_num_trades':174},
    {'oos_return':-0.0063, 'oos_sharpe':-0.019, 'oos_max_dd':-0.0899, 'oos_num_trades':106},
]
ORIGINAL_TOTAL  = (-0.5587, -2.116)

V1_FOLDS = [
    {'oos_return':-0.0843, 'oos_sharpe':-2.393, 'oos_max_dd':-0.1598, 'oos_num_trades':54 },
    {'oos_return': 0.0694, 'oos_sharpe': 3.296, 'oos_max_dd':-0.0365, 'oos_num_trades':62 },
    {'oos_return':-0.0150, 'oos_sharpe':-1.134, 'oos_max_dd':-0.0363, 'oos_num_trades':32 },
    {'oos_return': 0.0301, 'oos_sharpe': 3.714, 'oos_max_dd':-0.0097, 'oos_num_trades':14 },
]
V1_TOTAL = (-0.0063, 0.018)


def print_three_way(folds_v2: list[dict]) -> None:
    print('\n' + '=' * 110)
    print('3-WAY COMPARISON: Original  vs  v1 (trade-guard + funding)  vs  v2 (Kalman + z + trend)')
    print('=' * 110)

    print(f"{'Fold':>5} | {'Original':^32} | {'v1 Improved':^32} | {'v2 Kalman+Trend':^32}")
    print(f"{'':>5} | {'Ret%':>7} {'SR':>6} {'DD%':>7} {'Tr':>6} | "
          f"{'Ret%':>7} {'SR':>6} {'DD%':>7} {'Tr':>6} | "
          f"{'Ret%':>7} {'SR':>6} {'DD%':>7} {'Tr':>6}")
    print('-' * 110)

    for i, fv2 in enumerate(folds_v2):
        if i < len(ORIGINAL_FOLDS):
            o  = ORIGINAL_FOLDS[i]
            v1 = V1_FOLDS[i]
            print(
                f"{i+1:>5} | "
                f"{o['oos_return']*100:>+7.2f} {o['oos_sharpe']:>6.2f} "
                f"{o['oos_max_dd']*100:>+7.2f} {o['oos_num_trades']:>6} | "
                f"{v1['oos_return']*100:>+7.2f} {v1['oos_sharpe']:>6.2f} "
                f"{v1['oos_max_dd']*100:>+7.2f} {v1['oos_num_trades']:>6} | "
                f"{fv2['oos_return']*100:>+7.2f} {fv2['oos_sharpe']:>6.2f} "
                f"{fv2['oos_max_dd']*100:>+7.2f} {fv2['oos_num_trades']:>6}"
            )

    v2_total  = np.prod([1 + f['oos_return'] for f in folds_v2]) - 1
    all_oos   = pd.concat([f['_oos_df']['strat_ret'] for f in folds_v2], ignore_index=True)
    std_all   = all_oos.std()
    v2_sharpe = (all_oos.mean() / std_all * np.sqrt(252 * 24)) if std_all != 0 else 0

    print('-' * 110)
    print(
        f"{'TOTAL':>5} | "
        f"{ORIGINAL_TOTAL[0]*100:>+7.2f} {ORIGINAL_TOTAL[1]:>6.2f} {'':>15} | "
        f"{V1_TOTAL[0]*100:>+7.2f} {V1_TOTAL[1]:>6.2f} {'':>15} | "
        f"{v2_total*100:>+7.2f} {v2_sharpe:>6.2f}"
    )
    print('=' * 110)


# ──────────────────────────────────────────────
# 7. PLOTS
# ──────────────────────────────────────────────
def plot_v2(folds: list[dict]) -> None:
    fig = plt.figure(figsize=(18, 16))
    gs  = gridspec.GridSpec(4, 2, figure=fig, hspace=0.55, wspace=0.32)

    # 1. Stitched OOS equity curve (3-way)
    ax1 = fig.add_subplot(gs[0, :])

    def stitch(folds_data, key='_oos_df'):
        cum = 1.0
        out_dates, out_eq = [], []
        for f in folds_data:
            for _, row in f[key].iterrows():
                cum *= (1 + (row['strat_ret'] if not np.isnan(row['strat_ret']) else 0))
                out_dates.append(row['date_time'])
                out_eq.append(cum - 1)
        return out_dates, out_eq

    dates_v2, eq_v2 = stitch(folds)

    cum_bh = 1.0; bh_dates = []; bh_eq = []
    for f in folds:
        for _, row in f['_oos_df'].iterrows():
            cum_bh *= (1 + (row['returns'] if not np.isnan(row['returns']) else 0))
            bh_dates.append(row['date_time'])
            bh_eq.append(cum_bh - 1)

    ax1.plot(dates_v2, [v*100 for v in eq_v2], label='v2 Kalman+Z+Trend', color='steelblue', linewidth=1.7)
    ax1.plot(bh_dates,  [v*100 for v in bh_eq],  label='Buy & Hold',         color='orange',    linewidth=1.5, alpha=0.8)
    ax1.axhline(0, color='grey', linewidth=0.7, linestyle='--')
    for i, f in enumerate(folds):
        ax1.axvspan(f['oos_start'], f['oos_end'], alpha=0.25,
                    color=['#e8f4f8', '#f8f0e8'][i % 2])
    ax1.set_title('Stitched OOS Equity Curve  (v2 vs Buy & Hold)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Cumulative Return (%)')
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(True, alpha=0.3)

    fold_labels = [f'Fold {f["fold"]}' for f in folds]
    n_folds     = len(folds)
    x           = np.arange(n_folds)
    w           = 0.27

    # 2. OOS Return — 3-way
    ax2 = fig.add_subplot(gs[1, 0])
    ret_o  = [r['oos_return']*100 for r in ORIGINAL_FOLDS[:n_folds]]
    ret_v1 = [r['oos_return']*100 for r in V1_FOLDS[:n_folds]]
    ret_v2 = [f['oos_return']*100 for f in folds]
    ax2.bar(x - w, ret_o,  w, label='Original', color='#f28b82', edgecolor='white')
    ax2.bar(x,     ret_v1, w, label='v1',       color='#fbbc04', edgecolor='white')
    ax2.bar(x + w, ret_v2, w, label='v2',       color='steelblue', edgecolor='white')
    ax2.axhline(0, color='grey', linewidth=0.8)
    ax2.set_title('OOS Return by Fold (%)', fontweight='bold')
    ax2.set_xticks(x); ax2.set_xticklabels(fold_labels)
    ax2.set_ylabel('Return (%)'); ax2.legend(fontsize=9)
    ax2.grid(axis='y', alpha=0.3)

    # 3. OOS Sharpe — 3-way
    ax3 = fig.add_subplot(gs[1, 1])
    sr_o  = [r['oos_sharpe'] for r in ORIGINAL_FOLDS[:n_folds]]
    sr_v1 = [r['oos_sharpe'] for r in V1_FOLDS[:n_folds]]
    sr_v2 = [f['oos_sharpe'] for f in folds]
    ax3.bar(x - w, sr_o,  w, label='Original', color='#f28b82', edgecolor='white')
    ax3.bar(x,     sr_v1, w, label='v1',       color='#fbbc04', edgecolor='white')
    ax3.bar(x + w, sr_v2, w, label='v2',       color='steelblue', edgecolor='white')
    ax3.axhline(0, color='grey', linewidth=0.8)
    ax3.set_title('OOS Sharpe by Fold', fontweight='bold')
    ax3.set_xticks(x); ax3.set_xticklabels(fold_labels)
    ax3.set_ylabel('Sharpe Ratio'); ax3.legend(fontsize=9)
    ax3.grid(axis='y', alpha=0.3)

    # 4. OOS MaxDD — 3-way
    ax4 = fig.add_subplot(gs[2, 0])
    dd_o  = [r['oos_max_dd']*100 for r in ORIGINAL_FOLDS[:n_folds]]
    dd_v1 = [r['oos_max_dd']*100 for r in V1_FOLDS[:n_folds]]
    dd_v2 = [f['oos_max_dd']*100 for f in folds]
    ax4.bar(x - w, dd_o,  w, label='Original', color='#f28b82', edgecolor='white')
    ax4.bar(x,     dd_v1, w, label='v1',       color='#fbbc04', edgecolor='white')
    ax4.bar(x + w, dd_v2, w, label='v2',       color='steelblue', edgecolor='white')
    ax4.set_title('OOS Max Drawdown (%)', fontweight='bold')
    ax4.set_xticks(x); ax4.set_xticklabels(fold_labels)
    ax4.set_ylabel('MaxDD (%)'); ax4.legend(fontsize=9)
    ax4.grid(axis='y', alpha=0.3)

    # 5. Trade count — 3-way
    ax5 = fig.add_subplot(gs[2, 1])
    tr_o  = [r['oos_num_trades'] for r in ORIGINAL_FOLDS[:n_folds]]
    tr_v1 = [r['oos_num_trades'] for r in V1_FOLDS[:n_folds]]
    tr_v2 = [f['oos_num_trades'] for f in folds]
    ax5.bar(x - w, tr_o,  w, label='Original', color='#f28b82', edgecolor='white')
    ax5.bar(x,     tr_v1, w, label='v1',       color='#fbbc04', edgecolor='white')
    ax5.bar(x + w, tr_v2, w, label='v2',       color='steelblue', edgecolor='white')
    ax5.set_title('OOS Trade Count', fontweight='bold')
    ax5.set_xticks(x); ax5.set_xticklabels(fold_labels)
    ax5.set_ylabel('# Trades'); ax5.legend(fontsize=9)
    ax5.grid(axis='y', alpha=0.3)

    # 6. Example fold: Kalman vs raw basis
    last = folds[-1]
    ax6 = fig.add_subplot(gs[3, 0])
    od = last['_oos_df']
    ax6.plot(od['date_time'], od['premium'] * 100, label='Basis (raw)', color='lightcoral', linewidth=0.8)
    ax6.plot(od['date_time'], od['kf_mean'] * 100, label='Kalman mean', color='steelblue', linewidth=1.5)
    ax6.set_title(f'Fold {last["fold"]}: Basis vs Kalman estimate', fontweight='bold')
    ax6.set_ylabel('Basis (%)'); ax6.legend(fontsize=9)
    ax6.grid(True, alpha=0.3)

    # 7. Example fold: z-score with entry/exit thresholds
    ax7 = fig.add_subplot(gs[3, 1])
    ax7.plot(od['date_time'], od['z'], color='steelblue', linewidth=1, label='z-score')
    ax7.axhline(-last['entry_z'], color='green',  linewidth=1, linestyle='--',
                label=f'Entry  z=-{last["entry_z"]}')
    ax7.axhline(-last['exit_z'],  color='tomato', linewidth=1, linestyle='--',
                label=f'Exit   z=-{last["exit_z"]}')
    ax7.axhline(0, color='grey', linewidth=0.6)
    # shade in-trade periods
    in_trade = od['position'] > 0
    ax7.fill_between(od['date_time'], od['z'].min(), od['z'].max(),
                     where=in_trade, alpha=0.15, color='green', label='In long')
    ax7.set_title(f'Fold {last["fold"]}: z-score & entries', fontweight='bold')
    ax7.set_ylabel('z-score'); ax7.legend(fontsize=8, loc='upper right')
    ax7.grid(True, alpha=0.3)

    v2_total  = np.prod([1 + f['oos_return'] for f in folds]) - 1
    all_oos   = pd.concat([f['_oos_df']['strat_ret'] for f in folds], ignore_index=True)
    std_all   = all_oos.std()
    v2_sharpe = (all_oos.mean() / std_all * np.sqrt(252 * 24)) if std_all != 0 else 0

    fig.suptitle(
        f'HYPE Basis Mean-Reversion v2  |  Kalman + Z-score + Trend Filter (long-only)\n'
        f'v2 OOS: Total {v2_total*100:+.2f}%, Sharpe {v2_sharpe:.3f}   |   '
        f'v1: -0.63%, 0.018   |   Original: -55.87%, -2.116',
        fontsize=12, fontweight='bold', y=1.005
    )
    out = os.path.join(DATA_DIR, 'wfa_v2_results.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"\nChart saved → {out}")
    plt.show()


def save_results(folds: list[dict], summary: pd.DataFrame) -> None:
    out = os.path.join(DATA_DIR, 'wfa_v2_fold_results.csv')
    summary.to_csv(out, index=False)
    print(f"Fold results saved → {out}")


# ──────────────────────────────────────────────
# 8. MAIN
# ──────────────────────────────────────────────
if __name__ == '__main__':
    folds   = run_wfa(verbose=True)
    summary = print_summary(folds)
    print_three_way(folds)
    save_results(folds, summary)
    plot_v2(folds)
