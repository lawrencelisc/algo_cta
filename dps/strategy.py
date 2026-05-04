"""
v4 live strategy decision engine.

Replaces the old basis-deviation `compute_signal`.
Given the current bar history + bot state, returns a structured Decision:

    Decision.action ∈ {
        'hold',
        'enter_mr_long', 'enter_trend_long',
        'exit_target', 'exit_sl', 'exit_adverse',
        'exit_trend_off', 'exit_time_stop',
    }

The orchestrator (main.py) translates the decision into orders.
"""
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from dps.quant import (
    kalman_2d,
    hurst_rolling,
    half_life_rolling,
    classify_regime,
)
from config import (
    KALMAN_LAMBDA, KALMAN_Q_BETA, KALMAN_R,
    Z_WIN, HURST_WIN, HL_WIN,
    H_GREEN, H_RED, HL_GREEN_MAX, HL_RED_MIN,
    ENTRY_Z, EXIT_Z, ADVERSE_N, HOLD_MAX_BARS, SL_DECAY,
    TREND_FUNDING_MAX,
    KELLY_FRACTION, SIZE_CAP,
    SIZE_REGIME_GREEN, SIZE_REGIME_YELLOW, SIZE_TREND_LONG,
    ALLOCATED_CAPITAL_USD, LEVERAGE, MAX_NOTIONAL_USD,
)


# ────────────────────────────────────────────────────────────────
# Decision dataclass
# ────────────────────────────────────────────────────────────────
@dataclass
class Decision:
    action:        str                          # see module docstring
    reason:        str            = ''
    bar_ts_ms:     Optional[int]  = None
    z:             Optional[float]= None
    beta:          Optional[float]= None
    hurst:         Optional[float]= None
    hl:            Optional[float]= None
    regime:        Optional[str]  = None
    size_factor:   float          = 0.0
    target_qty:    float          = 0.0
    notional_usd:  float          = 0.0
    last_close:    Optional[float]= None
    extras:        dict           = field(default_factory=dict)


# ────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────
def _hurst_size_mult(hurst: Optional[float]) -> float:
    """Stronger MR (lower Hurst) → larger size, capped [0.5, 1.5]."""
    h = 0.5 if (hurst is None or np.isnan(hurst)) else float(hurst)
    return max(0.5, min(1.5, (0.50 - h) / 0.05))


def _bars_held(state: dict, current_bar_ts_ms: int) -> int:
    if not state.get('entry_ts_ms'):
        return 0
    return max(0, (current_bar_ts_ms - int(state['entry_ts_ms'])) // (3600 * 1000))


def _compute_features(df_perp: pd.DataFrame,
                      df_spot: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    Merge perp + spot, compute basis, residual, z, hurst, hl, regime.
    Returns a frame indexed 0..N-1 with the *latest closed bar* as the last row.
    """
    if df_perp.empty or df_spot.empty:
        logging.warning("Empty perp or spot frame.")
        return None

    merged = pd.merge(df_perp, df_spot, on='t', suffixes=('_perp', '_spot'))
    if len(merged) < HURST_WIN + Z_WIN:
        logging.warning(
            f"Insufficient history: have {len(merged)} bars, "
            f"need >= {HURST_WIN + Z_WIN}"
        )
        return None

    merged = merged.sort_values('t').reset_index(drop=True)
    merged['premium'] = (merged['c_perp'] / merged['c_spot'] - 1).ffill()

    # Drop the still-forming current hourly bar to avoid look-ahead
    merged = merged.iloc[:-1].reset_index(drop=True)

    mu, beta = kalman_2d(
        merged['premium'].values,
        q_mu=KALMAN_LAMBDA, q_beta=KALMAN_Q_BETA, r=KALMAN_R,
    )
    merged['kf_mu']    = mu
    merged['kf_beta']  = beta
    merged['residual'] = merged['premium'] - mu
    merged['resid_std']= merged['residual'].rolling(Z_WIN, min_periods=Z_WIN).std()
    merged['z']        = merged['residual'] / merged['resid_std']

    merged['hurst'] = hurst_rolling(merged['c_perp'].values.astype(float), HURST_WIN)
    merged['hl']    = half_life_rolling(merged['residual'].values, HL_WIN)
    return merged


# ────────────────────────────────────────────────────────────────
# Main decision function
# ────────────────────────────────────────────────────────────────
def decide(df_perp: pd.DataFrame,
           df_spot: pd.DataFrame,
           funding_rate: Optional[float],
           state: dict) -> Decision:
    """
    Produce a Decision for the current bar.

    Parameters
    ----------
    df_perp, df_spot : OHLCV frames (column 't' = pd.Timestamp).
    funding_rate     : latest 24-h average funding, or None if fetch failed.
    state            : dict from dps.state.load_state(...).

    Sizing uses ALLOCATED_CAPITAL_USD × LEVERAGE from config (fixed allocation,
    independent of total wallet balance so other bots are unaffected).

    Returns
    -------
    Decision
    """
    feats = _compute_features(df_perp, df_spot)
    if feats is None:
        return Decision(action='hold', reason='insufficient_data')

    last = feats.iloc[-1]
    z       = float(last['z'])     if not pd.isna(last['z'])     else None
    beta    = float(last['kf_beta']) if not pd.isna(last['kf_beta']) else None
    hurst   = float(last['hurst']) if not pd.isna(last['hurst']) else None
    hl_val  = float(last['hl'])    if not pd.isna(last['hl'])    else None
    regime  = classify_regime(hurst, hl_val,
                              H_GREEN, H_RED, HL_GREEN_MAX, HL_RED_MIN)
    last_close = float(last['c_perp'])
    bar_ts_ms  = int(pd.Timestamp(last['t']).timestamp() * 1000)

    base = dict(bar_ts_ms=bar_ts_ms, z=z, beta=beta,
                hurst=hurst, hl=hl_val, regime=regime, last_close=last_close)

    pos    = int(state.get('position', 0))
    engine = state.get('engine')

    # ──────────────────────────────────────
    # Branch 1: position open → check exits
    # ──────────────────────────────────────
    if pos != 0 and engine in ('MR', 'Trend'):
        held = _bars_held(state, bar_ts_ms)
        entry_z = state.get('entry_z')
        last_z  = state.get('last_z')

        # Hard time stop
        if held >= HOLD_MAX_BARS:
            return Decision(action='exit_time_stop',
                            reason=f'held={held} >= {HOLD_MAX_BARS}', **base)

        # Time-decay SL (MR only)
        if engine == 'MR' and z is not None and entry_z is not None:
            tier_sl = next((d for hm, d in SL_DECAY if held < hm), SL_DECAY[-1][1])
            if z <= entry_z - tier_sl:
                return Decision(action='exit_sl',
                                reason=f'z={z:.2f} <= entry_z {entry_z:.2f} - {tier_sl}',
                                **base)

        # Adverse-flow exit
        if z is not None and last_z is not None:
            worsening = (z < last_z) if engine == 'MR' else (
                beta is not None and beta < 0
            )
            new_consec = state.get('consec_worse', 0) + 1 if worsening else 0
            if new_consec >= ADVERSE_N:
                return Decision(action='exit_adverse',
                                reason=f'consec_worse={new_consec} >= {ADVERSE_N}',
                                **base, extras={'new_consec_worse': 0})
            return Decision(action='hold',
                            reason=f'in_pos engine={engine} held={held} z={z:.2f}',
                            **base, extras={'new_consec_worse': new_consec})

        # MR target exit (z back to ≥ EXIT_Z)
        if engine == 'MR' and z is not None and z >= EXIT_Z:
            return Decision(action='exit_target',
                            reason=f'z={z:.2f} >= exit_z {EXIT_Z}', **base)

        # Trend Long off-switch
        if engine == 'Trend':
            if regime != 'Red' or (beta is not None and beta < 0):
                return Decision(action='exit_trend_off',
                                reason=f'regime={regime} beta={beta}', **base)

        return Decision(action='hold',
                        reason=f'in_pos engine={engine} held={held} z={z}',
                        **base)

    # ──────────────────────────────────────
    # Branch 2: flat → check entries
    # ──────────────────────────────────────
    # ── Notional helper ──────────────────────────────────────────
    # notional = allocated_capital × leverage × (size_factor / SIZE_CAP)
    # Capped at MAX_NOTIONAL_USD (= allocated × leverage).
    # This is independent of total wallet balance.
    max_notional = float(MAX_NOTIONAL_USD)   # e.g. $150

    def _notional(sf: float) -> float:
        return min(max_notional * (sf / SIZE_CAP), max_notional)

    # MR Long entry
    if regime in ('Green', 'Yellow') and z is not None and z <= -ENTRY_Z:
        regime_mult = SIZE_REGIME_GREEN if regime == 'Green' else SIZE_REGIME_YELLOW
        size_factor = min(SIZE_CAP, KELLY_FRACTION * 4 * regime_mult * _hurst_size_mult(hurst))
        notional    = _notional(size_factor)
        target_qty  = notional / last_close if last_close > 0 else 0.0
        return Decision(
            action='enter_mr_long',
            reason=f'regime={regime} z={z:.2f} <= -{ENTRY_Z}',
            size_factor=size_factor,
            target_qty=target_qty,
            notional_usd=notional,
            **base,
        )

    # Trend Long entry
    if (regime == 'Red' and beta is not None and beta > 0
            and funding_rate is not None and funding_rate < TREND_FUNDING_MAX):
        size_factor = min(SIZE_CAP, KELLY_FRACTION * 4 * SIZE_TREND_LONG)
        notional    = _notional(size_factor)
        target_qty  = notional / last_close if last_close > 0 else 0.0
        return Decision(
            action='enter_trend_long',
            reason=f'regime=Red beta={beta:.2e} funding={funding_rate:.5f}',
            size_factor=size_factor,
            target_qty=target_qty,
            notional_usd=notional,
            **base,
        )

    return Decision(action='hold',
                    reason=f'flat regime={regime} z={z}',
                    **base)
