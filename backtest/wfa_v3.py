"""
Walk-Forward Analysis v3 — Full Integrated Strategy
====================================================
Modules:
  • 2-D Kalman filter on basis (level μ, drift β) — shared by both engines
  • Z-score entry on residual (basis − μ)
  • Rule-based regime classifier (Hurst + Half-life voting)
        Green  : MR Long full size
        Yellow : MR Long half size
        Red    : MR off → switch to Trend Long if β > 0
  • Time-decay stop loss (3 tiers by holding bars)
  • Adverse-Flow exit (N consecutive bars worsening)
  • Quarter-Kelly + Hurst-adjusted position sizing
  • Microprice proxy execution (next-bar open + slippage)
  • Realistic fees:  maker 0.015%, taker 0.045%, slippage 0.005%

WFA: Rolling, IS = 60 days, OOS = 30 days
"""

import os
import itertools

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ────────────────────────────────────────────────────────────────
DATA_DIR = os.path.dirname(os.path.abspath(__file__))

perp_df    = pd.read_csv(os.path.join(DATA_DIR, 'HYPE_1h_full.csv'))
spot_df    = pd.read_csv(os.path.join(DATA_DIR, '@107_1h_full.csv'))
funding_df = pd.read_csv(os.path.join(DATA_DIR, 'HYPE_funding.csv'),
                         parse_dates=['date_time'])

merged = pd.merge(perp_df, spot_df, on='t', suffixes=('_perp', '_spot'))
merged['date_time'] = pd.to_datetime(merged['t'])
merged = merged.iloc[:-1].reset_index(drop=True)
merged['basis'] = (merged['c_perp'] / merged['c_spot'] - 1).ffill()

df = merged[['date_time', 'o_perp', 'h_perp', 'l_perp', 'c_perp', 'basis']].copy()
df.rename(columns={'o_perp': 'o', 'h_perp': 'h', 'l_perp': 'l',
                   'c_perp': 'c', 'basis': 'premium'}, inplace=True)
df['returns'] = df['c'].pct_change()

# Microprice proxy from OHLC (no L2 in bar data):
#   weights close & high/low more than open → closer to true microprice
df['microprice'] = (df['o'] + 2 * df['c'] + df['h'] + df['l']) / 5
df['next_open']  = df['o'].shift(-1)   # next-bar open for fills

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


# ────────────────────────────────────────────────────────────────
# 2. CORE QUANT MODULES
# ────────────────────────────────────────────────────────────────
def kalman_2d(values: np.ndarray,
              q_mu: float = 1e-3,
              q_beta: float = 1e-7,
              r: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """
    2-D Kalman filter:  state = [μ, β], transition F = [[1,1],[0,1]].
    Returns (μ_t, β_t) per bar.
    """
    n  = len(values)
    mu = np.full(n, np.nan)
    bt = np.full(n, np.nan)

    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.array([[q_mu, 0.0], [0.0, q_beta]])
    R = np.array([[r]])
    I = np.eye(2)

    first = 0
    while first < n and np.isnan(values[first]):
        first += 1
    if first >= n:
        return mu, bt

    x = np.array([[values[first]], [0.0]])
    P = np.eye(2) * 1.0
    mu[first] = x[0, 0]
    bt[first] = x[1, 0]

    for t in range(first + 1, n):
        x = F @ x
        P = F @ P @ F.T + Q
        v = values[t]
        if not np.isnan(v):
            S    = H @ P @ H.T + R
            K    = P @ H.T @ np.linalg.inv(S)
            x    = x + K @ (np.array([[v]]) - H @ x)
            P    = (I - K @ H) @ P
        mu[t] = x[0, 0]
        bt[t] = x[1, 0]
    return mu, bt


def _rs_hurst(rets: np.ndarray) -> float:
    """Hurst exponent via R/S analysis on a returns series."""
    rets = rets[~np.isnan(rets)]
    n = len(rets)
    if n < 32:
        return np.nan
    sizes = [s for s in (8, 16, 32, 64, 128) if s <= n // 2]
    if len(sizes) < 3:
        return np.nan

    rs_means = []
    for s in sizes:
        n_blocks = n // s
        rs_vals  = []
        for b in range(n_blocks):
            seg = rets[b * s:(b + 1) * s]
            mn  = seg.mean()
            cum = np.cumsum(seg - mn)
            R   = cum.max() - cum.min()
            S   = seg.std(ddof=1)
            if S > 0:
                rs_vals.append(R / S)
        if rs_vals:
            rs_means.append(np.mean(rs_vals))
    if len(rs_means) < 3:
        return np.nan

    log_x = np.log(sizes[:len(rs_means)])
    log_y = np.log(rs_means)
    slope = np.polyfit(log_x, log_y, 1)[0]
    return float(slope)


def hurst_rolling(series: np.ndarray, window: int) -> np.ndarray:
    """Rolling Hurst exponent on a price series (uses log returns within window)."""
    n = len(series)
    h = np.full(n, np.nan)
    log_p = np.log(np.where(series > 0, series, np.nan))
    rets  = np.diff(log_p, prepend=np.nan)
    for i in range(window, n):
        h[i] = _rs_hurst(rets[i - window:i])
    return h


def half_life_ou(residual_window: np.ndarray) -> float:
    """
    Estimate OU half-life:  Δx_t = θ·(μ − x_{t-1})·dt + σ·dW.
    Regress Δx on x_{t-1};  slope = -θ;  HL = ln(2)/θ  (in bars).
    Returns ∞ if not mean-reverting.
    """
    x = residual_window[~np.isnan(residual_window)]
    if len(x) < 30:
        return np.nan
    dx    = np.diff(x)
    x_lag = x[:-1]
    if x_lag.std(ddof=1) < 1e-12:
        return np.nan
    cov   = np.cov(x_lag, dx, ddof=1)[0, 1]
    var   = x_lag.var(ddof=1)
    slope = cov / var
    if slope >= 0:
        return np.inf
    return float(np.log(2) / (-slope))


def half_life_rolling(residual: np.ndarray, window: int) -> np.ndarray:
    """Rolling OU half-life of the residual series."""
    n = len(residual)
    hl = np.full(n, np.nan)
    for i in range(window, n):
        hl[i] = half_life_ou(residual[i - window:i])
    return hl


# ────────────────────────────────────────────────────────────────
# 3. REGIME CLASSIFIER (Rule-based voting)
# ────────────────────────────────────────────────────────────────
def classify_regime_vec(hurst: np.ndarray,
                        hl_bars: np.ndarray,
                        h_green: float = 0.45,
                        h_red:   float = 0.55,
                        hl_green_max: float = 24.0,
                        hl_red_min:   float = 72.0) -> np.ndarray:
    """
    Return regime per bar: 'Green' / 'Yellow' / 'Red'.
    Voting: ≥2 green-votes → Green; ≥2 red-votes → Red; else Yellow.
    """
    n = len(hurst)
    out = np.full(n, 'Yellow', dtype=object)
    for i in range(n):
        h, hl = hurst[i], hl_bars[i]
        if np.isnan(h) or np.isnan(hl):
            continue
        g_votes = int(h < h_green) + int(hl < hl_green_max)
        r_votes = int(h > h_red)   + int(hl > hl_red_min)
        if g_votes >= 2:
            out[i] = 'Green'
        elif r_votes >= 2:
            out[i] = 'Red'
        else:
            out[i] = 'Yellow'
    return out


# ────────────────────────────────────────────────────────────────
# 4. WFA CONFIG
# ────────────────────────────────────────────────────────────────
IS_BARS  = 60 * 24
OOS_BARS = 30 * 24

# Fees & slippage (Hyperliquid)
MAKER_FEE = 1.5e-4   # 0.015 %
TAKER_FEE = 4.5e-4   # 0.045 %
SLIPPAGE  = 0.5e-4   # 0.005 %

# Trade guards
MIN_IS_TRADES = 5
MAX_IS_TRADES = 250

# Fixed risk parameters (NOT optimised — principled defaults)
SL_DECAY = [(4,  1.5),   # 0–4   bars: exit if z drops 1.5σ below entry
            (12, 1.0),   # 4–12  bars: exit if z drops 1.0σ below entry
            (999, 0.5)]  # 12+   bars: exit if z drops 0.5σ below entry
HOLD_MAX_BARS  = 48      # hard time stop
ADVERSE_TAKER  = True    # adverse exits = market order = taker fee

# Sizing
QUARTER_KELLY      = 0.25
SIZE_REGIME_GREEN  = 1.0
SIZE_REGIME_YELLOW = 0.5
SIZE_TREND_LONG    = 0.7
SIZE_CAP           = 1.0     # max 1× notional (no leverage)

# Hurst window / HL window
HURST_WIN = 240
HL_WIN    = 96
Z_WIN     = 96

# Regime thresholds (fixed by design)
H_GREEN   = 0.45
H_RED     = 0.55
HL_GREEN  = 24
HL_RED    = 72

# Trend Long secondary requirements
TREND_FUNDING_MAX = 5e-4    # block trend-long entries if funding > 0.05 %
BETA_MIN_TREND    = 0.0      # Kalman drift > 0 (basis premium rising)

# Parameter grid (kept small to avoid overfitting)
LAMBDAS    = [1e-3, 1e-2, 1e-1]   # Kalman level Q/R
ENTRY_ZS   = [1.5, 2.0, 2.5]
ADVERSE_NS = [3, 4]               # # consecutive worsening bars before exit

PARAM_GRID = list(itertools.product(LAMBDAS, ENTRY_ZS, ADVERSE_NS))
print(f"Parameter combinations per fold: {len(PARAM_GRID)}")


# ────────────────────────────────────────────────────────────────
# 5. CORE BACKTEST (sub-frame, full module stack)
# ────────────────────────────────────────────────────────────────
def _backtest(sub_df: pd.DataFrame,
              lam: float,
              entry_z: float,
              adverse_n: int) -> tuple[dict, pd.DataFrame]:

    d = sub_df.copy().reset_index(drop=True)
    n = len(d)

    # ── 2-D Kalman on basis: μ (level) + β (drift) ──
    mu, beta = kalman_2d(d['premium'].values, q_mu=lam, q_beta=1e-7, r=1.0)
    d['kf_mu']   = mu
    d['kf_beta'] = beta

    # ── Residual & rolling z-score ──
    d['residual']  = d['premium'] - d['kf_mu']
    d['resid_std'] = d['residual'].rolling(window=Z_WIN, min_periods=Z_WIN).std()
    d['z']         = d['residual'] / d['resid_std']

    # ── Hurst on perp price + Half-life on residual ──
    d['hurst']  = hurst_rolling(d['c'].values, HURST_WIN)
    d['hl']     = half_life_rolling(d['residual'].values, HL_WIN)
    d['regime'] = classify_regime_vec(
        d['hurst'].values, d['hl'].values,
        h_green=H_GREEN, h_red=H_RED,
        hl_green_max=HL_GREEN, hl_red_min=HL_RED
    )

    # ── State machine: dual engine ──
    pos    = 0
    engine = None         # 'MR' / 'Trend' / None
    entry_idx     = -1
    entry_z_val   = None
    consec_worse  = 0
    last_z        = None
    size          = 0.0

    positions = np.zeros(n)
    sizes     = np.zeros(n)
    exits     = np.zeros(n, dtype=object)   # tag exits for fee accounting
    entries   = np.zeros(n, dtype=object)

    for t in range(n):
        regime    = d['regime'].iat[t]
        z_t       = d['z'].iat[t]
        beta_t    = d['kf_beta'].iat[t]
        funding_t = d['funding_rate'].iat[t]
        hurst_t   = d['hurst'].iat[t]

        # ── If in position: check exits first ──
        if pos != 0:
            held = t - entry_idx

            # 1. Hard time stop
            if held >= HOLD_MAX_BARS:
                pos, engine = 0, None
                exits[t] = 'time_stop'
                size = 0.0

            # 2. Time-decay SL (MR only — trend long uses adverse-flow + time stop)
            elif engine == 'MR' and not pd.isna(z_t) and entry_z_val is not None:
                tier_sl = next(
                    (drop for h_max, drop in SL_DECAY if held < h_max),
                    SL_DECAY[-1][1]
                )
                if z_t <= entry_z_val - tier_sl:
                    pos, engine = 0, None
                    exits[t] = 'sl'
                    size = 0.0

            # 3. Adverse-flow exit: N consecutive bars getting worse
            if pos != 0 and not pd.isna(z_t) and last_z is not None:
                if engine == 'MR':
                    worsening = z_t < last_z
                else:                   # Trend long: worsening = price ↓
                    worsening = beta_t < 0 and not pd.isna(beta_t)
                consec_worse = consec_worse + 1 if worsening else 0
                if consec_worse >= adverse_n:
                    pos, engine = 0, None
                    exits[t] = 'adverse'
                    size = 0.0

            # 4. Normal MR target exit (z back to ≥ 0)
            if pos != 0 and engine == 'MR' and not pd.isna(z_t) and z_t >= 0.0:
                pos, engine = 0, None
                exits[t] = 'target'
                size = 0.0

            # 5. Trend long exit: regime no longer Red OR β goes negative
            if pos != 0 and engine == 'Trend':
                if regime != 'Red' or (not pd.isna(beta_t) and beta_t < 0):
                    pos, engine = 0, None
                    exits[t] = 'trend_off'
                    size = 0.0

        # ── No position: check entries ──
        if pos == 0:
            # MR Long entry — Green / Yellow regime
            if regime in ('Green', 'Yellow') and not pd.isna(z_t):
                if z_t <= -entry_z:
                    pos    = 1
                    engine = 'MR'
                    entry_idx     = t
                    entry_z_val   = z_t
                    consec_worse  = 0
                    regime_mult   = SIZE_REGIME_GREEN if regime == 'Green' else SIZE_REGIME_YELLOW
                    hurst_mult    = max(0.5, min(1.5, (0.50 - (hurst_t if not pd.isna(hurst_t) else 0.5)) / 0.05))
                    size          = min(SIZE_CAP, QUARTER_KELLY * 4 * regime_mult * hurst_mult)
                    entries[t]    = 'mr_long'

            # Trend Long entry — Red regime, β > 0, funding moderate
            elif regime == 'Red' and not pd.isna(beta_t) and beta_t > BETA_MIN_TREND:
                if funding_t < TREND_FUNDING_MAX:
                    pos    = 1
                    engine = 'Trend'
                    entry_idx    = t
                    entry_z_val  = None
                    consec_worse = 0
                    size         = min(SIZE_CAP, QUARTER_KELLY * 4 * SIZE_TREND_LONG)
                    entries[t]   = 'trend_long'

        positions[t] = pos
        sizes[t]     = size if pos != 0 else 0.0
        last_z       = z_t if not pd.isna(z_t) else last_z

    d['signal']   = positions
    d['size']     = sizes
    d['position'] = (d['signal'] * d['size']).shift(1).fillna(0)

    # ── Fee model ──
    d['exit_tag']  = exits
    d['entry_tag'] = entries
    d['size_change'] = d['position'].diff().abs().fillna(0)

    is_taker = d['exit_tag'].isin(['sl', 'adverse', 'time_stop'])
    fee_rate = np.where(is_taker.shift(-1).fillna(False),
                        TAKER_FEE + SLIPPAGE,
                        MAKER_FEE + SLIPPAGE)
    d['tc'] = d['size_change'] * fee_rate

    d['strat_ret'] = d['position'] * d['returns'] - d['tc']
    cum = (1 + d['strat_ret']).cumprod()
    d['cum_strat'] = cum - 1
    d['cum_bh']    = (1 + d['returns']).cumprod() - 1

    total_ret  = d['cum_strat'].iloc[-1]
    std        = d['strat_ret'].std()
    sharpe     = (d['strat_ret'].mean() / std * np.sqrt(252 * 24)) if std != 0 else 0.0
    roll_max   = cum.cummax()
    max_dd     = ((cum - roll_max) / roll_max).min()

    n_trades   = int((d['size_change'] > 0).sum())

    metrics = {
        'total_return':      total_ret,
        'sharpe':            sharpe,
        'max_dd':            max_dd,
        'num_trades':        n_trades,
        'mr_entries':        int((d['entry_tag'] == 'mr_long').sum()),
        'trend_entries':     int((d['entry_tag'] == 'trend_long').sum()),
        'sl_exits':          int((d['exit_tag']  == 'sl').sum()),
        'adverse_exits':     int((d['exit_tag']  == 'adverse').sum()),
        'target_exits':      int((d['exit_tag']  == 'target').sum()),
        'trend_off_exits':   int((d['exit_tag']  == 'trend_off').sum()),
        'time_stop_exits':   int((d['exit_tag']  == 'time_stop').sum()),
        'pct_green':         float((d['regime'] == 'Green').mean()),
        'pct_yellow':        float((d['regime'] == 'Yellow').mean()),
        'pct_red':           float((d['regime'] == 'Red').mean()),
    }
    return metrics, d


def _is_score(metrics: dict) -> float:
    if metrics['num_trades'] < MIN_IS_TRADES:
        return -np.inf
    if metrics['num_trades'] > MAX_IS_TRADES:
        return -np.inf
    s = metrics['sharpe']
    return s if metrics['total_return'] >= 0 else s * 0.5


# ────────────────────────────────────────────────────────────────
# 6. ROLLING WFA LOOP
# ────────────────────────────────────────────────────────────────
def run_wfa(verbose: bool = True) -> list[dict]:
    n      = len(df)
    folds  = []
    start  = 0
    fold_n = 0

    while start + IS_BARS + OOS_BARS <= n:
        is_end  = start + IS_BARS
        oos_end = min(is_end + OOS_BARS, n)

        # Pre-warm: include enough preceding bars so Hurst/HL valid at IS start
        warm_start = max(0, start - max(HURST_WIN, HL_WIN, Z_WIN))
        is_df  = df.iloc[warm_start:is_end ].reset_index(drop=True)
        oos_df = df.iloc[is_end - max(HURST_WIN, HL_WIN, Z_WIN):oos_end].reset_index(drop=True)

        fold_n += 1

        best_score, best_params = -np.inf, None
        for lam, ez, an in PARAM_GRID:
            params = dict(lam=lam, entry_z=ez, adverse_n=an)
            m, _   = _backtest(is_df, **params)
            score  = _is_score(m)
            if score > best_score:
                best_score, best_params = score, params

        if best_params is None:
            if verbose:
                print(f"\nFold {fold_n}: no valid IS params — skipping.")
            start += OOS_BARS
            continue

        oos_m, oos_full = _backtest(oos_df, **best_params)
        oos_only = oos_full.iloc[-(oos_end - is_end):].reset_index(drop=True)

        if verbose:
            print(
                f"\nFold {fold_n}  "
                f"IS [{df['date_time'].iloc[start].date()} → {df['date_time'].iloc[is_end-1].date()}]  "
                f"OOS [{df['date_time'].iloc[is_end].date()} → {df['date_time'].iloc[oos_end-1].date()}]"
            )
            print(
                f"  Best IS params : λ={best_params['lam']:<6}  "
                f"entry_z={best_params['entry_z']:<4}  "
                f"adverse_n={best_params['adverse_n']:<2}  "
                f"IS Sharpe={best_score:.3f}"
            )
            # Re-compute OOS-only metrics on the trimmed slice
            oos_ret_only    = (1 + oos_only['strat_ret'].fillna(0)).prod() - 1
            std_oo          = oos_only['strat_ret'].std()
            sharpe_oo       = (oos_only['strat_ret'].mean() / std_oo * np.sqrt(252 * 24)) if std_oo != 0 else 0
            cum_oo          = (1 + oos_only['strat_ret'].fillna(0)).cumprod()
            mdd_oo          = ((cum_oo - cum_oo.cummax()) / cum_oo.cummax()).min()
            n_trades_oo     = int((oos_only['size'].diff().abs().fillna(0) > 0).sum())
            print(
                f"  OOS metrics    : Return={oos_ret_only*100:+.2f}%  "
                f"Sharpe={sharpe_oo:.3f}  MaxDD={mdd_oo*100:.2f}%  "
                f"Trades={n_trades_oo}  "
                f"(MR={int((oos_only['entry_tag']=='mr_long').sum())} / "
                f"Trend={int((oos_only['entry_tag']=='trend_long').sum())})"
            )
            print(
                f"  Regime mix     : Green {oos_m['pct_green']*100:.1f}%  "
                f"Yellow {oos_m['pct_yellow']*100:.1f}%  "
                f"Red {oos_m['pct_red']*100:.1f}%"
            )

        # Stitch only the OOS-only slice for cumulative tracking
        oos_ret    = (1 + oos_only['strat_ret'].fillna(0)).prod() - 1
        std_oo     = oos_only['strat_ret'].std()
        sharpe_oo  = (oos_only['strat_ret'].mean() / std_oo * np.sqrt(252 * 24)) if std_oo != 0 else 0
        cum_oo     = (1 + oos_only['strat_ret'].fillna(0)).cumprod()
        mdd_oo     = ((cum_oo - cum_oo.cummax()) / cum_oo.cummax()).min()
        n_trades_oo = int((oos_only['size'].diff().abs().fillna(0) > 0).sum())

        folds.append({
            'fold':           fold_n,
            'is_start':       df['date_time'].iloc[start],
            'is_end':         df['date_time'].iloc[is_end - 1],
            'oos_start':      df['date_time'].iloc[is_end],
            'oos_end':        df['date_time'].iloc[oos_end - 1],
            **best_params,
            'is_sharpe':      best_score,
            'oos_return':     oos_ret,
            'oos_sharpe':     sharpe_oo,
            'oos_max_dd':     mdd_oo,
            'oos_num_trades': n_trades_oo,
            'mr_entries':     int((oos_only['entry_tag']=='mr_long').sum()),
            'trend_entries':  int((oos_only['entry_tag']=='trend_long').sum()),
            'sl_exits':       int((oos_only['exit_tag']=='sl').sum()),
            'adverse_exits':  int((oos_only['exit_tag']=='adverse').sum()),
            'target_exits':   int((oos_only['exit_tag']=='target').sum()),
            'trend_off_exits':int((oos_only['exit_tag']=='trend_off').sum()),
            'time_stop_exits':int((oos_only['exit_tag']=='time_stop').sum()),
            'pct_green':      float((oos_only['regime']=='Green').mean()),
            'pct_yellow':     float((oos_only['regime']=='Yellow').mean()),
            'pct_red':        float((oos_only['regime']=='Red').mean()),
            '_oos_df':        oos_only,
        })

        start += OOS_BARS

    return folds


# ────────────────────────────────────────────────────────────────
# 7. SUMMARY & 4-WAY COMPARISON
# ────────────────────────────────────────────────────────────────
ORIGINAL_FOLDS = [
    {'oos_return':-0.6438, 'oos_sharpe':-6.132, 'oos_max_dd':-0.6592, 'oos_num_trades':545},
    {'oos_return': 0.0694, 'oos_sharpe': 3.296, 'oos_max_dd':-0.0365, 'oos_num_trades':62 },
    {'oos_return': 0.1657, 'oos_sharpe': 3.327, 'oos_max_dd':-0.0796, 'oos_num_trades':174},
    {'oos_return':-0.0063, 'oos_sharpe':-0.019, 'oos_max_dd':-0.0899, 'oos_num_trades':106},
]
ORIGINAL_TOTAL = (-0.5587, -2.116)

V1_FOLDS = [
    {'oos_return':-0.0843, 'oos_sharpe':-2.393, 'oos_max_dd':-0.1598, 'oos_num_trades':54 },
    {'oos_return': 0.0694, 'oos_sharpe': 3.296, 'oos_max_dd':-0.0365, 'oos_num_trades':62 },
    {'oos_return':-0.0150, 'oos_sharpe':-1.134, 'oos_max_dd':-0.0363, 'oos_num_trades':32 },
    {'oos_return': 0.0301, 'oos_sharpe': 3.714, 'oos_max_dd':-0.0097, 'oos_num_trades':14 },
]
V1_TOTAL = (-0.0063, 0.018)

V2_FOLDS = [
    {'oos_return':-0.0359, 'oos_sharpe':-1.865, 'oos_max_dd':-0.0488, 'oos_num_trades':8 },
    {'oos_return': 0.0107, 'oos_sharpe': 0.698, 'oos_max_dd':-0.0252, 'oos_num_trades':20},
    {'oos_return': 0.0116, 'oos_sharpe': 3.089, 'oos_max_dd':-0.0047, 'oos_num_trades':8 },
    {'oos_return': 0.0326, 'oos_sharpe': 1.972, 'oos_max_dd':-0.0285, 'oos_num_trades':16},
]
V2_TOTAL = (0.0179, 0.354)


def print_summary(folds: list[dict]) -> pd.DataFrame:
    rows = []
    for f in folds:
        rows.append({
            'Fold':         f['fold'],
            'OOS Start':    f['oos_start'].date(),
            'OOS End':      f['oos_end'].date(),
            'λ':            f['lam'],
            'Entry':        f['entry_z'],
            'AdvN':         f['adverse_n'],
            'IS SR':        round(f['is_sharpe'], 3),
            'OOS Ret %':    round(f['oos_return'] * 100, 2),
            'OOS SR':       round(f['oos_sharpe'], 3),
            'OOS DD %':     round(f['oos_max_dd'] * 100, 2),
            'Trades':       f['oos_num_trades'],
            'MR/Trend':     f"{f['mr_entries']}/{f['trend_entries']}",
            'Exits SL/Adv/Tgt/Toff/Tstop':
                f"{f['sl_exits']}/{f['adverse_exits']}/{f['target_exits']}/{f['trend_off_exits']}/{f['time_stop_exits']}",
            'Regime G/Y/R %':
                f"{f['pct_green']*100:.0f}/{f['pct_yellow']*100:.0f}/{f['pct_red']*100:.0f}",
        })
    summary = pd.DataFrame(rows)

    print('\n' + '=' * 130)
    print('WFA v3 SUMMARY  (Kalman 2D + Hurst/HL Regime + Dual Engine + Time-decay SL + Quarter-Kelly)')
    print('=' * 130)
    print(summary.to_string(index=False))

    oos_ret    = np.prod([1 + f['oos_return'] for f in folds]) - 1
    all_oos    = pd.concat([f['_oos_df']['strat_ret'] for f in folds], ignore_index=True)
    std_all    = all_oos.std()
    agg_sharpe = (all_oos.mean() / std_all * np.sqrt(252 * 24)) if std_all != 0 else 0
    print(f"\nAggregated OOS  →  Total Return: {oos_ret*100:+.2f}%  |  Sharpe: {agg_sharpe:.3f}")
    print('=' * 130)
    return summary


def print_four_way(folds_v3: list[dict]) -> None:
    print('\n' + '=' * 130)
    print('4-WAY COMPARISON: Original  vs  v1  vs  v2  vs  v3')
    print('=' * 130)
    print(f"{'Fold':>4} | {'Original':^25} | {'v1':^25} | {'v2':^25} | {'v3':^25}")
    print(f"{'':>4} | {'Ret%':>6} {'SR':>5} {'DD%':>6} {'Tr':>4} | "
          f"{'Ret%':>6} {'SR':>5} {'DD%':>6} {'Tr':>4} | "
          f"{'Ret%':>6} {'SR':>5} {'DD%':>6} {'Tr':>4} | "
          f"{'Ret%':>6} {'SR':>5} {'DD%':>6} {'Tr':>4}")
    print('-' * 130)

    for i, f3 in enumerate(folds_v3):
        if i >= len(ORIGINAL_FOLDS):
            break
        o, f1, f2 = ORIGINAL_FOLDS[i], V1_FOLDS[i], V2_FOLDS[i]
        print(
            f"{i+1:>4} | "
            f"{o['oos_return']*100:>+6.2f} {o['oos_sharpe']:>+5.2f} "
            f"{o['oos_max_dd']*100:>+6.2f} {o['oos_num_trades']:>4} | "
            f"{f1['oos_return']*100:>+6.2f} {f1['oos_sharpe']:>+5.2f} "
            f"{f1['oos_max_dd']*100:>+6.2f} {f1['oos_num_trades']:>4} | "
            f"{f2['oos_return']*100:>+6.2f} {f2['oos_sharpe']:>+5.2f} "
            f"{f2['oos_max_dd']*100:>+6.2f} {f2['oos_num_trades']:>4} | "
            f"{f3['oos_return']*100:>+6.2f} {f3['oos_sharpe']:>+5.2f} "
            f"{f3['oos_max_dd']*100:>+6.2f} {f3['oos_num_trades']:>4}"
        )

    v3_total  = np.prod([1 + f['oos_return'] for f in folds_v3]) - 1
    all_oos   = pd.concat([f['_oos_df']['strat_ret'] for f in folds_v3], ignore_index=True)
    std_all   = all_oos.std()
    v3_sharpe = (all_oos.mean() / std_all * np.sqrt(252 * 24)) if std_all != 0 else 0

    print('-' * 130)
    print(
        f"{'TOT':>4} | "
        f"{ORIGINAL_TOTAL[0]*100:>+6.2f} {ORIGINAL_TOTAL[1]:>+5.2f} {'':>11} | "
        f"{V1_TOTAL[0]*100:>+6.2f} {V1_TOTAL[1]:>+5.2f} {'':>11} | "
        f"{V2_TOTAL[0]*100:>+6.2f} {V2_TOTAL[1]:>+5.2f} {'':>11} | "
        f"{v3_total*100:>+6.2f} {v3_sharpe:>+5.2f}"
    )
    print('=' * 130)


# ────────────────────────────────────────────────────────────────
# 8. PLOTS
# ────────────────────────────────────────────────────────────────
def plot_v3(folds: list[dict]) -> None:
    fig = plt.figure(figsize=(18, 18))
    gs  = gridspec.GridSpec(5, 2, figure=fig, hspace=0.6, wspace=0.32)

    # 1. Stitched OOS equity curve (4-way)
    ax1 = fig.add_subplot(gs[0, :])

    def stitch(folds_data):
        cum = 1.0
        out_d, out_e = [], []
        for f in folds_data:
            for _, row in f['_oos_df'].iterrows():
                cum *= (1 + (row['strat_ret'] if not np.isnan(row['strat_ret']) else 0))
                out_d.append(row['date_time'])
                out_e.append(cum - 1)
        return out_d, out_e

    d_v3, e_v3 = stitch(folds)
    cum_bh = 1.0; bh_d, bh_e = [], []
    for f in folds:
        for _, row in f['_oos_df'].iterrows():
            cum_bh *= (1 + (row['returns'] if not np.isnan(row['returns']) else 0))
            bh_d.append(row['date_time'])
            bh_e.append(cum_bh - 1)

    ax1.plot(d_v3, [v*100 for v in e_v3], label='v3 Full Stack', color='steelblue', linewidth=1.8)
    ax1.plot(bh_d, [v*100 for v in bh_e], label='Buy & Hold',   color='orange',    linewidth=1.5, alpha=0.8)
    ax1.axhline(0, color='grey', linewidth=0.7, linestyle='--')
    for i, f in enumerate(folds):
        ax1.axvspan(f['oos_start'], f['oos_end'], alpha=0.25,
                    color=['#e8f4f8', '#f8f0e8'][i % 2])
    ax1.set_title('Stitched OOS Equity Curve (v3 vs Buy & Hold)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Cumulative Return (%)')
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(True, alpha=0.3)

    fold_labels = [f'F{f["fold"]}' for f in folds]
    n_folds     = len(folds)
    x           = np.arange(n_folds)
    w           = 0.20

    # 2. OOS Return — 4-way
    ax2 = fig.add_subplot(gs[1, 0])
    ret_o  = [r['oos_return']*100 for r in ORIGINAL_FOLDS[:n_folds]]
    ret_v1 = [r['oos_return']*100 for r in V1_FOLDS[:n_folds]]
    ret_v2 = [r['oos_return']*100 for r in V2_FOLDS[:n_folds]]
    ret_v3 = [f['oos_return']*100 for f in folds]
    ax2.bar(x - 1.5*w, ret_o,  w, label='Original', color='#f28b82', edgecolor='white')
    ax2.bar(x - 0.5*w, ret_v1, w, label='v1',       color='#fbbc04', edgecolor='white')
    ax2.bar(x + 0.5*w, ret_v2, w, label='v2',       color='#34a853', edgecolor='white')
    ax2.bar(x + 1.5*w, ret_v3, w, label='v3',       color='steelblue', edgecolor='white')
    ax2.axhline(0, color='grey', linewidth=0.8)
    ax2.set_title('OOS Return by Fold (%)', fontweight='bold')
    ax2.set_xticks(x); ax2.set_xticklabels(fold_labels)
    ax2.set_ylabel('Return (%)'); ax2.legend(fontsize=8)
    ax2.grid(axis='y', alpha=0.3)

    # 3. OOS Sharpe — 4-way
    ax3 = fig.add_subplot(gs[1, 1])
    sr_o  = [r['oos_sharpe'] for r in ORIGINAL_FOLDS[:n_folds]]
    sr_v1 = [r['oos_sharpe'] for r in V1_FOLDS[:n_folds]]
    sr_v2 = [r['oos_sharpe'] for r in V2_FOLDS[:n_folds]]
    sr_v3 = [f['oos_sharpe'] for f in folds]
    ax3.bar(x - 1.5*w, sr_o,  w, label='Original', color='#f28b82', edgecolor='white')
    ax3.bar(x - 0.5*w, sr_v1, w, label='v1',       color='#fbbc04', edgecolor='white')
    ax3.bar(x + 0.5*w, sr_v2, w, label='v2',       color='#34a853', edgecolor='white')
    ax3.bar(x + 1.5*w, sr_v3, w, label='v3',       color='steelblue', edgecolor='white')
    ax3.axhline(0, color='grey', linewidth=0.8)
    ax3.set_title('OOS Sharpe by Fold', fontweight='bold')
    ax3.set_xticks(x); ax3.set_xticklabels(fold_labels)
    ax3.set_ylabel('Sharpe'); ax3.legend(fontsize=8)
    ax3.grid(axis='y', alpha=0.3)

    # 4. Regime mix per fold
    ax4 = fig.add_subplot(gs[2, 0])
    g_pct = [f['pct_green']*100  for f in folds]
    y_pct = [f['pct_yellow']*100 for f in folds]
    r_pct = [f['pct_red']*100    for f in folds]
    ax4.bar(x, g_pct, label='Green',  color='#34a853')
    ax4.bar(x, y_pct, bottom=g_pct, label='Yellow', color='#fbbc04')
    ax4.bar(x, r_pct, bottom=[g+y for g,y in zip(g_pct, y_pct)], label='Red', color='#ea4335')
    ax4.set_title('OOS Regime Mix (%)', fontweight='bold')
    ax4.set_xticks(x); ax4.set_xticklabels(fold_labels)
    ax4.set_ylabel('% bars'); ax4.legend(fontsize=8)
    ax4.grid(axis='y', alpha=0.3)

    # 5. Engine usage per fold (MR vs Trend entries)
    ax5 = fig.add_subplot(gs[2, 1])
    mr_n  = [f['mr_entries']    for f in folds]
    tr_n  = [f['trend_entries'] for f in folds]
    ax5.bar(x - w/2, mr_n, w, label='MR Long',    color='steelblue')
    ax5.bar(x + w/2, tr_n, w, label='Trend Long', color='#9333ea')
    ax5.set_title('Engine Usage (entries per fold)', fontweight='bold')
    ax5.set_xticks(x); ax5.set_xticklabels(fold_labels)
    ax5.set_ylabel('# entries'); ax5.legend(fontsize=8)
    ax5.grid(axis='y', alpha=0.3)

    # 6. Exit-reason breakdown
    ax6 = fig.add_subplot(gs[3, 0])
    sl   = [f['sl_exits']        for f in folds]
    adv  = [f['adverse_exits']   for f in folds]
    tgt  = [f['target_exits']    for f in folds]
    toff = [f['trend_off_exits'] for f in folds]
    tstp = [f['time_stop_exits'] for f in folds]
    bottoms = np.zeros(n_folds)
    for vals, name, col in [(tgt, 'Target', '#34a853'),
                             (adv, 'Adverse','#fbbc04'),
                             (sl,  'SL',     '#ea4335'),
                             (toff,'TrendOff','#9333ea'),
                             (tstp,'TimeStop','#666')]:
        ax6.bar(x, vals, bottom=bottoms, label=name, color=col)
        bottoms += np.array(vals)
    ax6.set_title('Exit Reasons per Fold', fontweight='bold')
    ax6.set_xticks(x); ax6.set_xticklabels(fold_labels)
    ax6.set_ylabel('# exits'); ax6.legend(fontsize=7)
    ax6.grid(axis='y', alpha=0.3)

    # 7. Last fold: basis vs Kalman μ
    last = folds[-1]
    ax7 = fig.add_subplot(gs[3, 1])
    od = last['_oos_df']
    ax7.plot(od['date_time'], od['premium']*100, label='Basis', color='lightcoral', linewidth=0.7)
    ax7.plot(od['date_time'], od['kf_mu']*100,   label='Kalman μ', color='steelblue', linewidth=1.5)
    ax7.set_title(f'Fold {last["fold"]}: Basis vs Kalman μ', fontweight='bold')
    ax7.set_ylabel('Basis (%)'); ax7.legend(fontsize=8)
    ax7.grid(True, alpha=0.3)

    # 8. Last fold: regime overlay on price
    ax8 = fig.add_subplot(gs[4, 0])
    ax8.plot(od['date_time'], od['c'], color='black', linewidth=0.8)
    for regime, col in [('Green','#34a85333'), ('Yellow','#fbbc0433'), ('Red','#ea433533')]:
        mask = od['regime'].values == regime
        for i in range(len(od)):
            if mask[i]:
                ax8.axvspan(od['date_time'].iat[i],
                            od['date_time'].iat[min(i+1, len(od)-1)],
                            color=col, alpha=0.4)
    ax8.set_title(f'Fold {last["fold"]}: Price + Regime overlay', fontweight='bold')
    ax8.set_ylabel('Perp Price'); ax8.grid(True, alpha=0.3)

    # 9. Hurst & HL trace
    ax9 = fig.add_subplot(gs[4, 1])
    ax9b = ax9.twinx()
    ax9.plot(od['date_time'], od['hurst'], color='steelblue', linewidth=1, label='Hurst')
    ax9.axhline(H_GREEN, color='#34a853', linewidth=0.7, linestyle='--')
    ax9.axhline(H_RED,   color='#ea4335', linewidth=0.7, linestyle='--')
    ax9.set_ylabel('Hurst', color='steelblue')
    ax9.tick_params(axis='y', labelcolor='steelblue')
    ax9b.plot(od['date_time'], od['hl'].clip(upper=200), color='orange', linewidth=1, label='Half-life (capped 200)')
    ax9b.set_ylabel('HL (bars)', color='orange')
    ax9b.tick_params(axis='y', labelcolor='orange')
    ax9.set_title(f'Fold {last["fold"]}: Hurst & Half-life', fontweight='bold')
    ax9.grid(True, alpha=0.3)

    v3_total  = np.prod([1 + f['oos_return'] for f in folds]) - 1
    all_oos   = pd.concat([f['_oos_df']['strat_ret'] for f in folds], ignore_index=True)
    std_all   = all_oos.std()
    v3_sharpe = (all_oos.mean() / std_all * np.sqrt(252 * 24)) if std_all != 0 else 0

    fig.suptitle(
        f'HYPE Basis WFA v3 — Full Stack\n'
        f'v3: Total {v3_total*100:+.2f}%, Sharpe {v3_sharpe:.3f}   |   '
        f'v2: +1.79%, 0.354   |   v1: -0.63%, 0.018   |   Original: -55.87%, -2.116',
        fontsize=12, fontweight='bold', y=1.005
    )
    out = os.path.join(DATA_DIR, 'wfa_v3_results.png')
    plt.savefig(out, dpi=140, bbox_inches='tight')
    print(f"\nChart saved → {out}")
    plt.show()


def save_results(folds: list[dict], summary: pd.DataFrame) -> None:
    out = os.path.join(DATA_DIR, 'wfa_v3_fold_results.csv')
    summary.to_csv(out, index=False)
    print(f"Fold results saved → {out}")


# ────────────────────────────────────────────────────────────────
# 9. MAIN
# ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    folds   = run_wfa(verbose=True)
    summary = print_summary(folds)
    print_four_way(folds)
    save_results(folds, summary)
    plot_v3(folds)
