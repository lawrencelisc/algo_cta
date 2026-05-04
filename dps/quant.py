"""
Quantitative helper modules used by the v4 live strategy.
Ported verbatim from backtest/wfa_v4.py so live and backtest behave identically.
"""
import numpy as np


# ────────────────────────────────────────────────────────────────
# 2-D Kalman filter on basis premium
# ────────────────────────────────────────────────────────────────
def kalman_2d(values: np.ndarray,
              q_mu: float = 1e-2,
              q_beta: float = 1e-7,
              r: float = 1.0):
    """
    State = [μ, β]. Random-walk on level with drift state.
    Returns (mu, beta) per bar.
    """
    n  = len(values)
    mu = np.full(n, np.nan)
    bt = np.full(n, np.nan)

    F = np.array([[1., 1.], [0., 1.]])
    H = np.array([[1., 0.]])
    Q = np.array([[q_mu, 0.], [0., q_beta]])
    R = np.array([[r]])
    I = np.eye(2)

    first = next((i for i, v in enumerate(values) if not np.isnan(v)), None)
    if first is None:
        return mu, bt

    x = np.array([[values[first]], [0.]])
    P = np.eye(2)
    mu[first], bt[first] = x[0, 0], x[1, 0]

    for t in range(first + 1, n):
        x = F @ x
        P = F @ P @ F.T + Q
        if not np.isnan(values[t]):
            S = H @ P @ H.T + R
            K = P @ H.T @ np.linalg.inv(S)
            x = x + K @ (np.array([[values[t]]]) - H @ x)
            P = (I - K @ H) @ P
        mu[t], bt[t] = x[0, 0], x[1, 0]
    return mu, bt


# ────────────────────────────────────────────────────────────────
# Hurst exponent (rolling, R/S analysis)
# ────────────────────────────────────────────────────────────────
def _rs_hurst(rets: np.ndarray) -> float:
    rets = rets[~np.isnan(rets)]
    n = len(rets)
    if n < 32:
        return np.nan
    sizes = [s for s in (8, 16, 32, 64, 128) if s <= n // 2]
    if len(sizes) < 3:
        return np.nan

    rs_means = []
    for s in sizes:
        rs_vals = []
        for b in range(n // s):
            seg = rets[b * s:(b + 1) * s]
            cum = np.cumsum(seg - seg.mean())
            std = seg.std(ddof=1)
            if std > 0:
                rs_vals.append((cum.max() - cum.min()) / std)
        if rs_vals:
            rs_means.append(np.mean(rs_vals))
    if len(rs_means) < 3:
        return np.nan
    return float(np.polyfit(np.log(sizes[:len(rs_means)]),
                            np.log(rs_means), 1)[0])


def hurst_rolling(series: np.ndarray, window: int) -> np.ndarray:
    n = len(series)
    h = np.full(n, np.nan)
    log_p = np.log(np.where(series > 0, series, np.nan))
    rets  = np.diff(log_p, prepend=np.nan)
    for i in range(window, n):
        h[i] = _rs_hurst(rets[i - window:i])
    return h


# ────────────────────────────────────────────────────────────────
# Half-life of mean reversion (rolling OU regression)
# ────────────────────────────────────────────────────────────────
def half_life_rolling(residual: np.ndarray, window: int) -> np.ndarray:
    n  = len(residual)
    hl = np.full(n, np.nan)
    for i in range(window, n):
        x = residual[i - window:i]
        x = x[~np.isnan(x)]
        if len(x) < 30:
            continue
        dx, x_lag = np.diff(x), x[:-1]
        if x_lag.std(ddof=1) < 1e-12:
            continue
        sl = np.cov(x_lag, dx, ddof=1)[0, 1] / x_lag.var(ddof=1)
        hl[i] = np.log(2) / (-sl) if sl < 0 else np.inf
    return hl


# ────────────────────────────────────────────────────────────────
# Regime classifier (Hurst + HL, OR voting — v4)
# ────────────────────────────────────────────────────────────────
def classify_regime(hurst: float,
                    hl_bars: float,
                    h_green: float = 0.45,
                    h_red:   float = 0.55,
                    hl_green_max: float = 24.0,
                    hl_red_min:   float = 72.0) -> str:
    """
    Single-bar regime classification (used in live; vector version in backtest).
    Returns 'Green', 'Yellow', or 'Red'.
    """
    if hurst is None or hl_bars is None:
        return 'Yellow'
    if np.isnan(hurst) or np.isnan(hl_bars):
        return 'Yellow'

    green = (hurst < h_green) or (0 < hl_bars < hl_green_max)
    red   = (hurst > h_red)   or (hl_bars > hl_red_min)

    if green and not red:
        return 'Green'
    if red and not green:
        return 'Red'
    return 'Yellow'
