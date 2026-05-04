"""
Walk-Forward Analysis v4
========================
Changes from v3:
  [1] Regime OR-voting  : Green = Hurst<0.45 OR HL<24h (was AND)
                          Red   = Hurst>0.55 OR HL>72h
                          → Trend Long engine finally activates in strong-trend folds

  [2] Half-Kelly sizing : KELLY_FRACTION 0.25 → 0.50; SIZE_CAP 1.0 → 2.0
                          Yellow sizing floor raised to 0.70× (was 0.50×)

  [3] Fold 5 (partial)  : Loop allows OOS ≥ 360 bars (~15 days) to include
                          the Jul–Aug 2025 data window

  [4] Robustness test   : For each fold, run 27 perturbed-param variants
                          (entry_z ±0.5, lam ×{0.1,1,10}, adverse_n ±1)
                          and report Sharpe degradation distribution

Architecture (unchanged from v3):
  2-D Kalman · Z-score entry · Hurst/HL Regime · Dual Engine (MR + Trend)
  Time-decay SL · Adverse-flow exit · Quarter-Kelly sizing · Realistic fees
"""

import os, itertools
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
df.rename(columns={'o_perp':'o','h_perp':'h','l_perp':'l','c_perp':'c','basis':'premium'},
          inplace=True)
df['returns']    = df['c'].pct_change()
df['microprice'] = (df['o'] + 2*df['c'] + df['h'] + df['l']) / 5

funding_df = funding_df.sort_values('date_time').drop_duplicates('date_time')
funding_df['date_time_hour'] = funding_df['date_time'].dt.floor('h')
fh = (funding_df.groupby('date_time_hour')['funding_rate']
      .mean().reset_index()
      .rename(columns={'date_time_hour':'date_time'}))
df = pd.merge_asof(df.sort_values('date_time'), fh.sort_values('date_time'),
                   on='date_time', direction='backward')
df['funding_rate'] = df['funding_rate'].ffill().fillna(0)
df = df.reset_index(drop=True)

print(f"Data loaded : {len(df)} bars  "
      f"[{df['date_time'].iloc[0].date()} -> {df['date_time'].iloc[-1].date()}]")


# ────────────────────────────────────────────────────────────────
# 2. QUANT MODULES  (identical to v3)
# ────────────────────────────────────────────────────────────────
def kalman_2d(values, q_mu=1e-3, q_beta=1e-7, r=1.0):
    n  = len(values)
    mu = np.full(n, np.nan); bt = np.full(n, np.nan)
    F  = np.array([[1.,1.],[0.,1.]])
    H  = np.array([[1.,0.]])
    Q  = np.array([[q_mu,0.],[0.,q_beta]])
    R  = np.array([[r]]); I = np.eye(2)
    first = next((i for i,v in enumerate(values) if not np.isnan(v)), None)
    if first is None: return mu, bt
    x = np.array([[values[first]],[0.]]); P = np.eye(2)
    mu[first] = x[0,0]; bt[first] = x[1,0]
    for t in range(first+1, n):
        x = F@x; P = F@P@F.T+Q
        if not np.isnan(values[t]):
            S=H@P@H.T+R; K=P@H.T@np.linalg.inv(S)
            x=x+K@(np.array([[values[t]]])-H@x); P=(I-K@H)@P
        mu[t]=x[0,0]; bt[t]=x[1,0]
    return mu, bt


def _rs_hurst(rets):
    rets = rets[~np.isnan(rets)]; n = len(rets)
    if n < 32: return np.nan
    sizes = [s for s in (8,16,32,64,128) if s <= n//2]
    if len(sizes) < 3: return np.nan
    rs_means = []
    for s in sizes:
        vals = []
        for b in range(n//s):
            seg = rets[b*s:(b+1)*s]; mn = seg.mean()
            cum = np.cumsum(seg-mn); S = seg.std(ddof=1)
            if S > 0: vals.append((cum.max()-cum.min())/S)
        if vals: rs_means.append(np.mean(vals))
    if len(rs_means) < 3: return np.nan
    return float(np.polyfit(np.log(sizes[:len(rs_means)]),
                            np.log(rs_means), 1)[0])


def hurst_rolling(series, window):
    n = len(series); h = np.full(n, np.nan)
    lp = np.log(np.where(series>0, series, np.nan))
    rets = np.diff(lp, prepend=np.nan)
    for i in range(window, n): h[i] = _rs_hurst(rets[i-window:i])
    return h


def half_life_rolling(residual, window):
    n = len(residual); hl = np.full(n, np.nan)
    for i in range(window, n):
        x = residual[i-window:i]; x = x[~np.isnan(x)]
        if len(x) < 30: continue
        dx=np.diff(x); xl=x[:-1]
        if xl.std(ddof=1) < 1e-12: continue
        sl = np.cov(xl,dx,ddof=1)[0,1] / xl.var(ddof=1)
        hl[i] = np.log(2)/(-sl) if sl < 0 else np.inf
    return hl


# ────────────────────────────────────────────────────────────────
# 3. REGIME CLASSIFIER  [1] OR-voting
# ────────────────────────────────────────────────────────────────
def classify_regime_or(hurst, hl_bars,
                       h_green=0.45, h_red=0.55,
                       hl_green_max=24.0, hl_red_min=72.0):
    """
    [1] OR logic (looser than v3's AND):
        green_signal = Hurst < h_green  OR  HL < hl_green_max
        red_signal   = Hurst > h_red    OR  HL > hl_red_min
        if green and not red  → Green
        if red   and not green → Red
        else                   → Yellow  (conflict / neutral / NaN)
    """
    n   = len(hurst)
    out = np.full(n, 'Yellow', dtype=object)
    for i in range(n):
        H, hl = hurst[i], hl_bars[i]
        if np.isnan(H) or np.isnan(hl): continue
        green = (H < h_green) or (hl < hl_green_max and hl > 0)
        red   = (H > h_red)   or (hl > hl_red_min)
        if   green and not red: out[i] = 'Green'
        elif red   and not green: out[i] = 'Red'
        # else Yellow (both or neither)
    return out


# ────────────────────────────────────────────────────────────────
# 4. WFA CONFIGURATION
# ────────────────────────────────────────────────────────────────
IS_BARS  = 60 * 24
OOS_BARS = 30 * 24
OOS_MIN  = 15 * 24    # [3] allow partial final fold >= 15 days

MAKER_FEE = 1.5e-4
TAKER_FEE = 4.5e-4
SLIPPAGE  = 0.5e-4

MIN_IS_TRADES = 5
MAX_IS_TRADES = 250

SL_DECAY = [(4,1.5),(12,1.0),(999,0.5)]
HOLD_MAX_BARS = 48

# [2] Half-Kelly sizing
KELLY_FRACTION     = 0.50    # was 0.25
SIZE_CAP           = 2.0     # was 1.0
SIZE_REGIME_GREEN  = 1.0
SIZE_REGIME_YELLOW = 0.70    # raised from 0.50 — Yellow now meaningful
SIZE_TREND_LONG    = 0.70

HURST_WIN = 240; HL_WIN = 96; Z_WIN = 96
H_GREEN = 0.45; H_RED = 0.55
HL_GREEN = 24;  HL_RED = 72
TREND_FUNDING_MAX = 5e-4

LAMBDAS    = [1e-3, 1e-2, 1e-1]
ENTRY_ZS   = [1.5, 2.0, 2.5]
ADVERSE_NS = [3, 4]
PARAM_GRID = list(itertools.product(LAMBDAS, ENTRY_ZS, ADVERSE_NS))
print(f"Parameter combinations per fold: {len(PARAM_GRID)}")

# [4] Perturbation grid (multiplicative / additive variants)
def _perturb_grid(best):
    lam_variants = [max(1e-4, best['lam']*f) for f in (0.1, 1.0, 10.0)]
    ez_variants  = [max(1.0, best['entry_z']+d) for d in (-0.5, 0.0, 0.5)]
    an_variants  = [max(2, min(6, best['adverse_n']+d)) for d in (-1, 0, 1)]
    return list(itertools.product(
        sorted(set(lam_variants)),
        sorted(set(ez_variants)),
        sorted(set(an_variants))
    ))


# ────────────────────────────────────────────────────────────────
# 5. CORE BACKTEST
# ────────────────────────────────────────────────────────────────
def _backtest(sub_df, lam, entry_z, adverse_n):
    d = sub_df.copy().reset_index(drop=True)
    n = len(d)

    mu, beta = kalman_2d(d['premium'].values, q_mu=lam, q_beta=1e-7, r=1.0)
    d['kf_mu']   = mu
    d['kf_beta'] = beta
    d['residual']  = d['premium'] - mu
    d['resid_std'] = d['residual'].rolling(Z_WIN, min_periods=Z_WIN).std()
    d['z']         = d['residual'] / d['resid_std']

    d['hurst'] = hurst_rolling(d['c'].values, HURST_WIN)
    d['hl']    = half_life_rolling(d['residual'].values, HL_WIN)
    d['regime'] = classify_regime_or(
        d['hurst'].values, d['hl'].values,
        H_GREEN, H_RED, HL_GREEN, HL_RED)

    pos = 0; engine = None; entry_idx = -1
    entry_z_val = None; consec_worse = 0; last_z = None; size = 0.0

    positions = np.zeros(n); sizes = np.zeros(n)
    exits = np.empty(n, dtype=object); entries = np.empty(n, dtype=object)
    exits[:] = ''; entries[:] = ''

    for t in range(n):
        regime = d['regime'].iat[t]
        z_t    = d['z'].iat[t]
        beta_t = d['kf_beta'].iat[t]
        fund_t = d['funding_rate'].iat[t]
        hurst_t = d['hurst'].iat[t]

        if pos != 0:
            held = t - entry_idx
            if held >= HOLD_MAX_BARS:
                pos=0; engine=None; exits[t]='time_stop'; size=0.0

            elif engine=='MR' and not np.isnan(z_t) and entry_z_val is not None:
                tier_sl = next((d2 for hm,d2 in SL_DECAY if held<hm), SL_DECAY[-1][1])
                if z_t <= entry_z_val - tier_sl:
                    pos=0; engine=None; exits[t]='sl'; size=0.0

            if pos!=0 and not np.isnan(z_t) and last_z is not None:
                worsening = (z_t < last_z) if engine=='MR' else (not np.isnan(beta_t) and beta_t < 0)
                consec_worse = consec_worse+1 if worsening else 0
                if consec_worse >= adverse_n:
                    pos=0; engine=None; exits[t]='adverse'; size=0.0

            if pos!=0 and engine=='MR' and not np.isnan(z_t) and z_t >= 0.0:
                pos=0; engine=None; exits[t]='target'; size=0.0

            if pos!=0 and engine=='Trend':
                if regime!='Red' or (not np.isnan(beta_t) and beta_t < 0):
                    pos=0; engine=None; exits[t]='trend_off'; size=0.0

        if pos == 0:
            # MR Long — Green or Yellow
            if regime in ('Green','Yellow') and not np.isnan(z_t) and z_t <= -entry_z:
                pos=1; engine='MR'; entry_idx=t; entry_z_val=z_t; consec_worse=0
                rm = SIZE_REGIME_GREEN if regime=='Green' else SIZE_REGIME_YELLOW
                hm = max(0.5, min(1.5, (0.50-(hurst_t if not np.isnan(hurst_t) else 0.5))/0.05))
                size = min(SIZE_CAP, KELLY_FRACTION * 4 * rm * hm)
                entries[t] = 'mr_long'
            # Trend Long — Red, beta>0, funding ok
            elif regime=='Red' and not np.isnan(beta_t) and beta_t > 0 and fund_t < TREND_FUNDING_MAX:
                pos=1; engine='Trend'; entry_idx=t; entry_z_val=None; consec_worse=0
                size = min(SIZE_CAP, KELLY_FRACTION * 4 * SIZE_TREND_LONG)
                entries[t] = 'trend_long'

        positions[t] = pos
        sizes[t]     = size if pos!=0 else 0.0
        last_z       = z_t if not np.isnan(z_t) else last_z

    d['signal']   = positions
    d['size']     = sizes
    d['position'] = (d['signal']*d['size']).shift(1).fillna(0)
    d['exit_tag'] = exits; d['entry_tag'] = entries

    d['size_change'] = d['position'].diff().abs().fillna(0)
    is_taker = pd.Series(exits=='adverse', index=d.index) | \
               pd.Series(exits=='sl',     index=d.index) | \
               pd.Series(exits=='time_stop', index=d.index)
    fee_rate = np.where(is_taker.shift(-1).fillna(False).values,
                        TAKER_FEE+SLIPPAGE, MAKER_FEE+SLIPPAGE)
    d['tc']        = d['size_change'] * fee_rate
    d['strat_ret'] = d['position'] * d['returns'] - d['tc']

    cum = (1+d['strat_ret']).cumprod()
    d['cum_strat'] = cum-1
    d['cum_bh']    = (1+d['returns']).cumprod()-1

    total_ret = d['cum_strat'].iloc[-1]
    std       = d['strat_ret'].std()
    sharpe    = (d['strat_ret'].mean()/std*np.sqrt(252*24)) if std!=0 else 0.
    roll_max  = cum.cummax()
    max_dd    = ((cum-roll_max)/roll_max).min()

    metrics = {
        'total_return':   total_ret,
        'sharpe':         sharpe,
        'max_dd':         max_dd,
        'num_trades':     int((d['size_change']>0).sum()),
        'mr_entries':     int((d['entry_tag']=='mr_long').sum()),
        'trend_entries':  int((d['entry_tag']=='trend_long').sum()),
        'sl_exits':       int((d['exit_tag']=='sl').sum()),
        'adverse_exits':  int((d['exit_tag']=='adverse').sum()),
        'target_exits':   int((d['exit_tag']=='target').sum()),
        'trend_off_exits':int((d['exit_tag']=='trend_off').sum()),
        'time_stop_exits':int((d['exit_tag']=='time_stop').sum()),
        'pct_green':      float((d['regime']=='Green').mean()),
        'pct_yellow':     float((d['regime']=='Yellow').mean()),
        'pct_red':        float((d['regime']=='Red').mean()),
    }
    return metrics, d


def _oos_metrics(oos_only):
    sr = oos_only['strat_ret'].fillna(0)
    ret  = (1+sr).prod()-1
    std  = sr.std()
    shp  = (sr.mean()/std*np.sqrt(252*24)) if std!=0 else 0.
    cum  = (1+sr).cumprod()
    mdd  = ((cum-cum.cummax())/cum.cummax()).min()
    tr   = int((oos_only['size'].diff().abs().fillna(0) > 0).sum())
    return ret, shp, mdd, tr


def _is_score(m):
    if m['num_trades'] < MIN_IS_TRADES or m['num_trades'] > MAX_IS_TRADES:
        return -np.inf
    s = m['sharpe']
    return s if m['total_return'] >= 0 else s*0.5


# ────────────────────────────────────────────────────────────────
# 6. ROLLING WFA  [3] partial final fold
# ────────────────────────────────────────────────────────────────
WARM = max(HURST_WIN, HL_WIN, Z_WIN)

def run_wfa(verbose=True):
    n = len(df); folds = []; start = 0; fold_n = 0

    while start + IS_BARS < n:
        is_end  = start + IS_BARS
        oos_end = min(is_end + OOS_BARS, n)
        oos_len = oos_end - is_end
        if oos_len < OOS_MIN:      # [3] skip if remainder too small
            break

        warm_s = max(0, start - WARM)
        is_df  = df.iloc[warm_s:is_end].reset_index(drop=True)
        oos_raw = df.iloc[is_end - WARM:oos_end].reset_index(drop=True)

        fold_n += 1

        # Grid search on IS
        best_score, best_params = -np.inf, None
        for lam, ez, an in PARAM_GRID:
            m, _ = _backtest(is_df, lam, ez, an)
            sc   = _is_score(m)
            if sc > best_score:
                best_score, best_params = sc, dict(lam=lam, entry_z=ez, adverse_n=an)

        if best_params is None:
            if verbose: print(f"\nFold {fold_n}: no valid IS params — skip.")
            start += OOS_BARS; continue

        _, oos_full = _backtest(oos_raw, **best_params)
        oos_only   = oos_full.iloc[-oos_len:].reset_index(drop=True)
        ret, shp, mdd, tr = _oos_metrics(oos_only)

        # [4] Perturbation test on this fold
        pert_sharpes = []
        for lam_p, ez_p, an_p in _perturb_grid(best_params):
            _, pf = _backtest(oos_raw, lam_p, ez_p, an_p)
            po    = pf.iloc[-oos_len:].reset_index(drop=True)
            _, ps, _, _ = _oos_metrics(po)
            pert_sharpes.append(ps)
        pert_arr = np.array(pert_sharpes)

        if verbose:
            oos_date_s = df['date_time'].iloc[is_end]
            oos_date_e = df['date_time'].iloc[oos_end-1]
            is_date_s  = df['date_time'].iloc[start]
            is_date_e  = df['date_time'].iloc[is_end-1]
            print(
                f"\nFold {fold_n}  "
                f"IS [{is_date_s.date()} -> {is_date_e.date()}]  "
                f"OOS [{oos_date_s.date()} -> {oos_date_e.date()}]  "
                f"({oos_len} bars)"
            )
            print(
                f"  Best IS params : lam={best_params['lam']:<7}  "
                f"entry_z={best_params['entry_z']:<4}  "
                f"adverse_n={best_params['adverse_n']}  "
                f"IS Sharpe={best_score:.3f}"
            )
            mr_n  = int((oos_only['entry_tag']=='mr_long').sum())
            tr_n  = int((oos_only['entry_tag']=='trend_long').sum())
            g_pct = float((oos_only['regime']=='Green').mean())*100
            y_pct = float((oos_only['regime']=='Yellow').mean())*100
            r_pct = float((oos_only['regime']=='Red').mean())*100
            print(
                f"  OOS metrics    : Return={ret*100:+.2f}%  "
                f"Sharpe={shp:.3f}  MaxDD={mdd*100:.2f}%  "
                f"Trades={tr}  (MR={mr_n} / Trend={tr_n})"
            )
            print(
                f"  Regime mix     : Green {g_pct:.1f}%  "
                f"Yellow {y_pct:.1f}%  Red {r_pct:.1f}%"
            )
            print(
                f"  Perturbation   : "
                f"Sharpe mean={pert_arr.mean():.3f}  "
                f"std={pert_arr.std():.3f}  "
                f"min={pert_arr.min():.3f}  "
                f"max={pert_arr.max():.3f}  "
                f"pct_positive={np.mean(pert_arr>0)*100:.1f}%"
            )

        folds.append({
            'fold':           fold_n,
            'is_start':       df['date_time'].iloc[start],
            'is_end':         df['date_time'].iloc[is_end-1],
            'oos_start':      df['date_time'].iloc[is_end],
            'oos_end':        df['date_time'].iloc[oos_end-1],
            'oos_len':        oos_len,
            **best_params,
            'is_sharpe':      best_score,
            'oos_return':     ret,
            'oos_sharpe':     shp,
            'oos_max_dd':     mdd,
            'oos_num_trades': tr,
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
            'pert_sharpes':   pert_arr,
            '_oos_df':        oos_only,
        })
        start += OOS_BARS
    return folds


# ────────────────────────────────────────────────────────────────
# 7. SUMMARY & 4-WAY COMPARISON
# ────────────────────────────────────────────────────────────────
V3_FOLDS = [
    {'oos_return':-0.0103,'oos_sharpe':-1.814,'oos_max_dd':-0.0205,'oos_num_trades':12},
    {'oos_return': 0.0393,'oos_sharpe': 5.174,'oos_max_dd':-0.0065,'oos_num_trades':32},
    {'oos_return': 0.0074,'oos_sharpe': 2.518,'oos_max_dd':-0.0071,'oos_num_trades':14},
    {'oos_return': 0.0186,'oos_sharpe': 3.070,'oos_max_dd':-0.0098,'oos_num_trades':16},
]
V3_TOTAL = (0.0555, 2.364)
V2_TOTAL = (0.0179, 0.354)
V1_TOTAL = (-0.0063, 0.018)
ORIG_TOTAL = (-0.5587, -2.116)


def print_summary(folds):
    rows = []
    for f in folds:
        pa = f['pert_sharpes']
        rows.append({
            'Fold':         f['fold'],
            'OOS Start':    f['oos_start'].date(),
            'OOS End':      f['oos_end'].date(),
            'OOS d':        round(f['oos_len']/24, 0),
            'lam':          f['lam'],
            'entry_z':      f['entry_z'],
            'adv_n':        f['adverse_n'],
            'IS SR':        round(f['is_sharpe'],3),
            'OOS Ret %':    round(f['oos_return']*100,2),
            'OOS SR':       round(f['oos_sharpe'],3),
            'OOS DD %':     round(f['oos_max_dd']*100,2),
            'Trades':       f['oos_num_trades'],
            'MR/Trend':     f"{f['mr_entries']}/{f['trend_entries']}",
            'Regime G/Y/R': f"{f['pct_green']*100:.0f}/{f['pct_yellow']*100:.0f}/{f['pct_red']*100:.0f}",
            'Pert SR mean': round(pa.mean(),3),
            'Pert SR std':  round(pa.std(),3),
            'Pert +%':      round(np.mean(pa>0)*100,1),
        })
    summary = pd.DataFrame(rows)

    print('\n'+'='*150)
    print('WFA v4 SUMMARY  (OR-regime + Half-Kelly + 5 folds + Perturbation)')
    print('='*150)
    print(summary.to_string(index=False))

    oos_ret = np.prod([1+f['oos_return'] for f in folds])-1
    all_oos = pd.concat([f['_oos_df']['strat_ret'] for f in folds], ignore_index=True)
    std_all = all_oos.std()
    agg_shp = (all_oos.mean()/std_all*np.sqrt(252*24)) if std_all!=0 else 0
    print(f"\nAggregated OOS  -> Total Return: {oos_ret*100:+.2f}%  |  Sharpe: {agg_shp:.3f}")
    print('='*150)
    return summary


def print_four_way(folds_v4):
    n_folds = min(len(folds_v4), len(V3_FOLDS))
    v4_total  = np.prod([1+f['oos_return'] for f in folds_v4])-1
    all_oos   = pd.concat([f['_oos_df']['strat_ret'] for f in folds_v4], ignore_index=True)
    std_all   = all_oos.std()
    v4_sharpe = (all_oos.mean()/std_all*np.sqrt(252*24)) if std_all!=0 else 0

    print('\n'+'='*120)
    print('4-WAY COMPARISON (folds 1-4)  +  v4 aggregate over all folds')
    print('='*120)
    print(f"{'Fold':>4} | {'v3 (baseline)':^26} | {'v4 (folds 1-4)':^26}")
    print(f"{'':>4} | {'Ret%':>6} {'SR':>5} {'DD%':>7} {'Tr':>4} | "
          f"{'Ret%':>6} {'SR':>5} {'DD%':>7} {'Tr':>4}")
    print('-'*70)
    for i in range(n_folds):
        v3 = V3_FOLDS[i]; v4 = folds_v4[i]
        print(
            f"{i+1:>4} | "
            f"{v3['oos_return']*100:>+6.2f} {v3['oos_sharpe']:>+5.2f} "
            f"{v3['oos_max_dd']*100:>+7.2f} {v3['oos_num_trades']:>4} | "
            f"{v4['oos_return']*100:>+6.2f} {v4['oos_sharpe']:>+5.2f} "
            f"{v4['oos_max_dd']*100:>+7.2f} {v4['oos_num_trades']:>4}"
        )
    if len(folds_v4) > n_folds:
        for i in range(n_folds, len(folds_v4)):
            v4 = folds_v4[i]
            print(
                f"{v4['fold']:>4} | {'(new fold)':^26} | "
                f"{v4['oos_return']*100:>+6.2f} {v4['oos_sharpe']:>+5.2f} "
                f"{v4['oos_max_dd']*100:>+7.2f} {v4['oos_num_trades']:>4}"
            )
    print('-'*70)
    print(
        f"{'TOT':>4} | "
        f"{V3_TOTAL[0]*100:>+6.2f} {V3_TOTAL[1]:>+5.2f} {'':>12} | "
        f"{v4_total*100:>+6.2f} {v4_sharpe:>+5.2f}  (all {len(folds_v4)} folds)"
    )
    print('='*120)


# ────────────────────────────────────────────────────────────────
# 8. PLOTS
# ────────────────────────────────────────────────────────────────
def plot_v4(folds):
    fig = plt.figure(figsize=(18, 20))
    gs  = gridspec.GridSpec(5, 2, figure=fig, hspace=0.55, wspace=0.30)

    # 1. Stitched OOS equity curve
    ax1 = fig.add_subplot(gs[0, :])
    cum = 1.0; bh = 1.0
    strat_d, strat_e, bh_d, bh_e = [], [], [], []
    for f in folds:
        for _, row in f['_oos_df'].iterrows():
            cum *= (1 + (row['strat_ret'] if not np.isnan(row['strat_ret']) else 0))
            bh  *= (1 + (row['returns']   if not np.isnan(row['returns'])   else 0))
            strat_d.append(row['date_time']); strat_e.append(cum-1)
            bh_d.append(row['date_time']);    bh_e.append(bh-1)

    ax1.plot(strat_d, [v*100 for v in strat_e], label='v4 Full Stack', color='steelblue', linewidth=1.8)
    ax1.plot(bh_d,   [v*100 for v in bh_e],     label='Buy & Hold',    color='orange',   linewidth=1.5, alpha=0.8)
    ax1.axhline(0, color='grey', linewidth=0.7, linestyle='--')
    colours = ['#e8f4f8','#f0f8e8','#f8f0e8','#f8e8f8','#e8f8f0']
    for i, f in enumerate(folds):
        ax1.axvspan(f['oos_start'], f['oos_end'], alpha=0.3, color=colours[i%len(colours)])
    ax1.set_title('Stitched OOS Equity Curve (v4 — all folds)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Cumulative Return (%)'); ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(True, alpha=0.3)

    fold_labels = [f'F{f["fold"]}' for f in folds]
    x = np.arange(len(folds)); w = 0.35

    # 2. OOS Return v3 vs v4 (folds 1–4)
    ax2 = fig.add_subplot(gs[1, 0])
    v3_ret = [f['oos_return']*100 for f in V3_FOLDS[:len(folds)]]
    v4_ret = [f['oos_return']*100 for f in folds]
    ax2.bar(x[:len(V3_FOLDS)] - w/2, v3_ret, w, label='v3', color='#34a853', edgecolor='w')
    ax2.bar(x - w/2 + w,              v4_ret, w, label='v4', color='steelblue', edgecolor='w')
    ax2.axhline(0, color='grey', linewidth=0.8)
    ax2.set_title('OOS Return (%): v3 vs v4', fontweight='bold')
    ax2.set_xticks(x); ax2.set_xticklabels(fold_labels)
    ax2.set_ylabel('Return (%)'); ax2.legend(fontsize=9); ax2.grid(axis='y', alpha=0.3)

    # 3. OOS Sharpe v3 vs v4
    ax3 = fig.add_subplot(gs[1, 1])
    v3_sr = [f['oos_sharpe'] for f in V3_FOLDS[:len(folds)]]
    v4_sr = [f['oos_sharpe'] for f in folds]
    ax3.bar(x[:len(V3_FOLDS)] - w/2, v3_sr, w, label='v3', color='#34a853', edgecolor='w')
    ax3.bar(x - w/2 + w,              v4_sr, w, label='v4', color='steelblue', edgecolor='w')
    ax3.axhline(0, color='grey', linewidth=0.8)
    ax3.set_title('OOS Sharpe: v3 vs v4', fontweight='bold')
    ax3.set_xticks(x); ax3.set_xticklabels(fold_labels)
    ax3.set_ylabel('Sharpe'); ax3.legend(fontsize=9); ax3.grid(axis='y', alpha=0.3)

    # 4. Regime mix
    ax4 = fig.add_subplot(gs[2, 0])
    g_pct = [f['pct_green']*100  for f in folds]
    y_pct = [f['pct_yellow']*100 for f in folds]
    r_pct = [f['pct_red']*100    for f in folds]
    ax4.bar(x, g_pct, label='Green',  color='#34a853')
    ax4.bar(x, y_pct, bottom=g_pct, label='Yellow', color='#fbbc04')
    ax4.bar(x, r_pct, bottom=[g+y for g,y in zip(g_pct,y_pct)], label='Red', color='#ea4335')
    ax4.set_title('OOS Regime Mix (%) — OR voting', fontweight='bold')
    ax4.set_xticks(x); ax4.set_xticklabels(fold_labels)
    ax4.set_ylabel('% bars'); ax4.legend(fontsize=8); ax4.grid(axis='y', alpha=0.3)

    # 5. Engine usage
    ax5 = fig.add_subplot(gs[2, 1])
    mr_n = [f['mr_entries']    for f in folds]
    tr_n = [f['trend_entries'] for f in folds]
    ax5.bar(x-w/2, mr_n, w, label='MR Long',    color='steelblue')
    ax5.bar(x+w/2, tr_n, w, label='Trend Long', color='#9333ea')
    ax5.set_title('Engine Usage (entries per fold)', fontweight='bold')
    ax5.set_xticks(x); ax5.set_xticklabels(fold_labels)
    ax5.set_ylabel('# entries'); ax5.legend(fontsize=8); ax5.grid(axis='y', alpha=0.3)

    # 6. [4] Perturbation box plot
    ax6 = fig.add_subplot(gs[3, 0])
    pert_data = [f['pert_sharpes'] for f in folds]
    bp = ax6.boxplot(pert_data, labels=fold_labels, patch_artist=True,
                     medianprops=dict(color='black', linewidth=2))
    for patch, color in zip(bp['boxes'],
                            ['steelblue' if f['oos_sharpe']>=0 else 'tomato' for f in folds]):
        patch.set_facecolor(color); patch.set_alpha(0.7)
    base_sharpes = [f['oos_sharpe'] for f in folds]
    ax6.scatter(range(1, len(folds)+1), base_sharpes, color='red', zorder=5,
                label='Base (best IS param)', s=50)
    ax6.axhline(0, color='grey', linestyle='--', linewidth=0.8)
    ax6.set_title('[4] Perturbation Robustness — OOS Sharpe Distribution', fontweight='bold')
    ax6.set_ylabel('OOS Sharpe'); ax6.legend(fontsize=8); ax6.grid(axis='y', alpha=0.3)

    # 7. Perturbation % positive Sharpe
    ax7 = fig.add_subplot(gs[3, 1])
    pct_pos = [np.mean(f['pert_sharpes']>0)*100 for f in folds]
    bar_c   = ['steelblue' if p>=50 else 'tomato' for p in pct_pos]
    ax7.bar(fold_labels, pct_pos, color=bar_c, edgecolor='white')
    ax7.axhline(50, color='grey', linestyle='--', linewidth=1, label='50% line')
    ax7.set_title('% Perturbed Params with Positive OOS Sharpe', fontweight='bold')
    ax7.set_ylabel('% positive'); ax7.legend(fontsize=8)
    ax7.set_ylim(0, 110); ax7.grid(axis='y', alpha=0.3)

    # 8. Version progression: SR and Return
    ax8 = fig.add_subplot(gs[4, :])
    versions  = ['Original', 'v1', 'v2', 'v3', 'v4']
    tot_rets  = [ORIG_TOTAL[0]*100, V1_TOTAL[0]*100, V2_TOTAL[0]*100, V3_TOTAL[0]*100,
                 np.prod([1+f['oos_return'] for f in folds])*100-100]
    all_oos   = pd.concat([f['_oos_df']['strat_ret'] for f in folds], ignore_index=True)
    std_all   = all_oos.std()
    v4_sharpe = (all_oos.mean()/std_all*np.sqrt(252*24)) if std_all!=0 else 0
    sharpes   = [ORIG_TOTAL[1], V1_TOTAL[1], V2_TOTAL[1], V3_TOTAL[1], v4_sharpe]

    ax8b = ax8.twinx()
    bars = ax8.bar(versions, tot_rets,
                   color=['#f28b82','#fbbc04','#34a853','#4a90d9','steelblue'],
                   edgecolor='white', alpha=0.8)
    ax8b.plot(versions, sharpes, 'o-', color='black', linewidth=2, markersize=8, label='Sharpe')
    ax8b.axhline(0, color='grey', linestyle='--', linewidth=0.6)
    for bar, sr in zip(bars, tot_rets):
        ax8.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                 f'{sr:+.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax8.set_title('Strategy Evolution: Total OOS Return & Sharpe Ratio', fontweight='bold', fontsize=12)
    ax8.set_ylabel('Total OOS Return (%)'); ax8b.set_ylabel('Sharpe Ratio')
    ax8b.legend(loc='upper left', fontsize=9)
    ax8.grid(axis='y', alpha=0.3)

    all_oos_v4 = pd.concat([f['_oos_df']['strat_ret'] for f in folds], ignore_index=True)
    std_v4     = all_oos_v4.std()
    v4_shp_val = (all_oos_v4.mean()/std_v4*np.sqrt(252*24)) if std_v4!=0 else 0
    v4_ret_val = np.prod([1+f['oos_return'] for f in folds])-1

    fig.suptitle(
        f'HYPE Basis WFA v4 — OR-Regime + Half-Kelly + {len(folds)} Folds + Robustness\n'
        f'v4: Total {v4_ret_val*100:+.2f}%, Sharpe {v4_shp_val:.3f}   |   '
        f'v3: +5.55%, 2.364   |   v2: +1.79%, 0.354   |   Original: -55.87%, -2.116',
        fontsize=12, fontweight='bold', y=1.003
    )
    out = os.path.join(DATA_DIR, 'wfa_v4_results.png')
    plt.savefig(out, dpi=140, bbox_inches='tight')
    print(f"\nChart saved -> {out}")
    plt.show()


def save_results(folds, summary):
    out = os.path.join(DATA_DIR, 'wfa_v4_fold_results.csv')
    summary.to_csv(out, index=False)
    print(f"Fold results saved -> {out}")


# ────────────────────────────────────────────────────────────────
# 9. MAIN
# ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    folds   = run_wfa(verbose=True)
    summary = print_summary(folds)
    print_four_way(folds)
    save_results(folds, summary)
    plot_v4(folds)
