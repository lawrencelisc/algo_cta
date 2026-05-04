"""
Live trading bot — v4 strategy orchestrator.

Runs every hour at minute 1 (cron). Each tick:
  1. Fetch latest bars (HYPE perp + @107 spot) and 24-h average funding.
  2. Compute v4 features (Kalman 2-D, Hurst, HL, regime, z-score).
  3. Read persistent state (position, engine, entry info).
  4. Strategy decides: hold | enter_mr_long | enter_trend_long | exit_*.
  5. Execute via post-only limit orders (dps/execution.exec_algo_v2).
  6. Persist updated state to disk.

Safety:
  • DRY_RUN flag in config skips order placement.
  • MAX_NOTIONAL_USD hard caps each position.
  • DAILY_MAX_LOSS_USD halts trading if daily PnL breaches floor.
  • State is loaded atomically; failure to read defaults to flat.
"""
import logging
import time
from decimal import Decimal

import requests as _requests
import ccxt
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from config import (
    API_CONFIG, SYMBOL, PERP_COIN, SPOT_COIN, INTERVAL,
    MIN_TICK, REFRESH_DIFF, HISTORY_BARS, HYPE_QTY_PRECISION,
    ALLOCATED_CAPITAL_USD, LEVERAGE, MAX_NOTIONAL_USD, MIN_TRADE_NOTIONAL_USD,
    DRY_RUN, DAILY_MAX_LOSS_USD, MAX_FAILED_FETCHES,
    STATE_FILE, LOG_FILE, EXEC_REFRESH_SECONDS, EXEC_MAX_WAIT_SECONDS,
    ENTRY_Z, EXIT_Z, HOLD_MAX_BARS, SL_DECAY,
    H_GREEN, H_RED, HL_GREEN_MAX, HL_RED_MIN, TREND_FUNDING_MAX,
)
from dps.fetch_data import fetch_candles
from dps.funding   import fetch_recent_funding
from dps.strategy  import decide
from dps.execution import exec_algo_v2
from dps.state     import (
    load_state, save_state, append_history,
    reset_position, maybe_reset_daily_pnl,
)


# ────────────────────────────────────────────────────────────────
# Logging
# ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()],
)
log = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────
# Exchange
# ────────────────────────────────────────────────────────────────
exchange = ccxt.hyperliquid({
    'walletAddress':  API_CONFIG['wallet_address'],
    'privateKey':     API_CONFIG['private_key'],
    'enableRateLimit': True,
})

_consecutive_fetch_errors = 0


# ────────────────────────────────────────────────────────────────
# Account helpers
# ────────────────────────────────────────────────────────────────
_HL_INFO_URL = 'https://api.hyperliquid.xyz/info'


def set_leverage_once() -> None:
    """Remind operator to verify leverage — ccxt set_leverage is broken for HL.

    Hyperliquid does not expose a standard REST leverage endpoint; the ccxt
    implementation consistently raises on the response parse.  Leverage is
    persistent on Hyperliquid once set via the UI or SDK, so we skip the
    programmatic call and just emit a one-time reminder.
    """
    log.info(
        f'Leverage reminder: ensure HYPE perp is set to {LEVERAGE}x on '
        f'https://app.hyperliquid.xyz before the first trade.'
    )


def get_position_qty(_symbol: str) -> float:
    """Return signed HYPE position qty via Hyperliquid native REST API.

    ccxt fetch_positions() sends a malformed body for Hyperliquid causing 422.
    The native /info endpoint with clearinghouseState returns all asset positions
    for a wallet address; we filter by PERP_COIN ('HYPE') client-side.
    Positive = long, negative = short, 0.0 = flat.
    """
    try:
        resp = _requests.post(
            _HL_INFO_URL,
            json={'type': 'clearinghouseState', 'user': API_CONFIG['wallet_address'].lower()},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        for asset_pos in data.get('assetPositions', []):
            pos = asset_pos.get('position', {})
            if pos.get('coin') == PERP_COIN:
                return float(pos.get('szi', 0))
    except Exception as e:
        log.error(f'fetch_positions failed: {e}')
    return 0.0


def round_qty(qty: float) -> Decimal:
    q = Decimal(str(qty)).quantize(
        Decimal('1e-{}'.format(HYPE_QTY_PRECISION))
    )
    return max(Decimal('0'), q)


# ────────────────────────────────────────────────────────────────
# Order placement
# ────────────────────────────────────────────────────────────────
def place_order(side: str, qty: Decimal, label: str,
                aggressive: bool = False) -> bool:
    """
    All orders are post-only maker (0.015% fee).
    aggressive=True  → exit orders: price 1 tick inside spread for faster fill.
    aggressive=False → entry orders: sit at best bid/ask (cheapest).
    """
    if qty <= 0:
        log.warning(f'{label}: qty <= 0, skipping.')
        return False

    if DRY_RUN:
        log.info(
            f'[DRY_RUN] {label}: would post-only {side} {qty} {SYMBOL}  '
            f'aggressive={aggressive}'
        )
        return True

    try:
        filled = exec_algo_v2(
            exchange, SYMBOL, side, qty,
            REFRESH_DIFF, MIN_TICK,
            stop_on_full_fill   = True,
            sleep_interval      = EXEC_REFRESH_SECONDS,
            max_wait_seconds    = EXEC_MAX_WAIT_SECONDS,
            aggressive          = aggressive,
        )
        if filled < qty:
            log.warning(
                f'{label}: only filled {filled}/{qty}  '
                f'(timeout or insufficient liquidity, staying maker)'
            )
        return filled > 0
    except Exception as e:
        log.error(f'{label} order failed: {e}')
        return False


# ────────────────────────────────────────────────────────────────
# Verbose decision diagnostics
# Shows "how far from entry / exit" for every tick — purely informational,
# does not affect strategy logic.
# ────────────────────────────────────────────────────────────────
def _vote(label: str, value, green_thr, red_thr, higher_is_red: bool) -> str:
    """Return 'Green' / 'Yellow' / 'Red' for a single regime indicator vote."""
    if value is None:
        return f'{label}=N/A'
    if higher_is_red:
        if value >= red_thr:
            v = 'Red'
        elif value <= green_thr:
            v = 'Green'
        else:
            v = 'Yellow'
    else:  # higher = green (e.g. half-life: short HL → mean-reverting → Green)
        if value <= green_thr:
            v = 'Green'
        elif value >= red_thr:
            v = 'Red'
        else:
            v = 'Yellow'
    return f'{label}={value:.2f}→{v}'


def _log_diagnostics(d, state: dict, funding) -> None:
    """Emit a multi-line breakdown of why we're holding (or what would trigger)."""
    pos    = int(state.get('position', 0))
    engine = state.get('engine')
    z      = d.z

    # ── Regime voting breakdown ──────────────────────────────
    h_vote  = _vote('H',  d.hurst, H_GREEN,    H_RED,    higher_is_red=True)
    hl_vote = _vote('HL', d.hl,    HL_GREEN_MAX, HL_RED_MIN, higher_is_red=True)
    log.info(f'  regime votes: {h_vote}  |  {hl_vote}  →  {d.regime}')

    # ── Branch by state ──────────────────────────────────────
    if pos == 0:
        # FLAT: show distance to each entry trigger
        # MR Long entry: regime ∈ {Green, Yellow} AND z ≤ -ENTRY_Z
        if z is None:
            log.info('  MR Long:    blocked (z=N/A)')
        elif d.regime not in ('Green', 'Yellow'):
            log.info(f'  MR Long:    blocked (regime={d.regime}, need Green/Yellow)')
        else:
            gap = z - (-ENTRY_Z)   # positive = how far above entry line
            if gap <= 0:
                log.info(f'  MR Long:    ARMED (z={z:+.2f} ≤ -{ENTRY_Z})')
            else:
                log.info(
                    f'  MR Long:    blocked (z={z:+.2f}, need ≤ -{ENTRY_Z}, '
                    f'gap={gap:.2f}σ)'
                )

        # Trend Long entry: regime=Red AND beta>0 AND funding<TREND_FUNDING_MAX
        if d.regime != 'Red':
            log.info(f'  Trend Long: blocked (regime={d.regime}, need Red)')
        elif d.beta is None or d.beta <= 0:
            log.info(f'  Trend Long: blocked (beta={d.beta}, need > 0)')
        elif funding is None:
            log.info('  Trend Long: blocked (funding=N/A)')
        elif funding >= TREND_FUNDING_MAX:
            log.info(
                f'  Trend Long: blocked (funding={funding:.5f} ≥ '
                f'{TREND_FUNDING_MAX:.5f})'
            )
        else:
            log.info(
                f'  Trend Long: ARMED (regime=Red, beta={d.beta:+.2e}, '
                f'funding={funding:.5f})'
            )
    else:
        # IN POSITION: show distance to each exit trigger
        held    = 0
        if state.get('entry_ts_ms') and d.bar_ts_ms:
            held = max(0, (d.bar_ts_ms - int(state['entry_ts_ms'])) // 3600000)
        entry_z = state.get('entry_z')
        last_z  = state.get('last_z')
        consec  = int(state.get('consec_worse', 0))

        log.info(
            f'  position:   engine={engine} held={held}/{HOLD_MAX_BARS}h '
            f'entry_z={entry_z}  consec_worse={consec}'
        )

        # Time stop
        log.info(
            f'  time_stop:  in {HOLD_MAX_BARS - held}h '
            f'({"⚠️ near" if held >= HOLD_MAX_BARS - 4 else "OK"})'
        )

        if engine == 'MR' and z is not None:
            # Target (z ≥ EXIT_Z = 0)
            log.info(
                f'  target:     z={z:+.2f}, need ≥ {EXIT_Z:+.1f} '
                f'(gap={EXIT_Z - z:+.2f})'
            )
            # Time-decay SL
            if entry_z is not None:
                tier_sl = next((d_ for hm, d_ in SL_DECAY if held < hm), SL_DECAY[-1][1])
                sl_line = entry_z - tier_sl
                log.info(
                    f'  SL (decay): z={z:+.2f}, trigger if z ≤ {sl_line:+.2f} '
                    f'(tier={tier_sl}σ at held={held}h)'
                )

        if engine == 'Trend':
            log.info(
                f'  trend_off:  regime={d.regime} (need Red), '
                f'beta={d.beta} (need > 0)'
            )

        # Adverse counter
        if last_z is not None and z is not None:
            worsening_now = (z < last_z) if engine == 'MR' else (
                d.beta is not None and d.beta < 0
            )
            log.info(
                f'  adverse:    consec_worse={consec}/3 '
                f'(this bar worsening={worsening_now})'
            )


# ────────────────────────────────────────────────────────────────
# Trading loop (one bar)
# ────────────────────────────────────────────────────────────────
def trading_job():
    global _consecutive_fetch_errors
    log.info('=' * 70)
    log.info('Trading job tick')

    state = load_state(STATE_FILE)
    maybe_reset_daily_pnl(state)

    # Daily loss kill-switch
    if state['daily_pnl_usd'] <= float(-DAILY_MAX_LOSS_USD):
        log.warning(
            f"Daily loss {state['daily_pnl_usd']:.2f} <= "
            f"-{DAILY_MAX_LOSS_USD}; trading halted for the rest of the day."
        )
        save_state(STATE_FILE, state)
        return

    # Fetch market data
    now_ms   = int(time.time() * 1000)
    start_ms = now_ms - HISTORY_BARS * 3600 * 1000
    try:
        df_perp = fetch_candles(PERP_COIN, INTERVAL, start_ms, now_ms)
        df_spot = fetch_candles(SPOT_COIN, INTERVAL, start_ms, now_ms)
    except Exception as e:
        _consecutive_fetch_errors += 1
        log.error(f'Candle fetch failed: {e} (consecutive={_consecutive_fetch_errors})')
        if _consecutive_fetch_errors >= MAX_FAILED_FETCHES:
            log.error('Max fetch errors reached; skipping.')
        return

    if df_perp.empty or df_spot.empty:
        log.warning('Empty candle frames returned.')
        return
    _consecutive_fetch_errors = 0

    funding = fetch_recent_funding(PERP_COIN)
    if funding is None:
        log.warning('Funding fetch failed; Trend Long entries will be blocked.')

    log.info(
        f'Capital: allocated=${ALLOCATED_CAPITAL_USD} × {LEVERAGE}x = '
        f'max notional=${MAX_NOTIONAL_USD}'
    )

    # Strategy decision (sizing uses ALLOCATED_CAPITAL_USD × LEVERAGE from config)
    d = decide(df_perp, df_spot, funding, state)

    # Compact one-liner header
    z_str  = f'{d.z:+.3f}'  if d.z  is not None else 'N/A'
    h_str  = f'{d.hurst:.3f}' if d.hurst is not None else 'N/A'
    hl_str = f'{d.hl:.2f}'    if d.hl    is not None else 'N/A'
    log.info(
        f'Decision: {d.action}  regime={d.regime}  '
        f'z={z_str}  hurst={h_str}  hl={hl_str}  reason={d.reason}'
    )

    # Verbose breakdown ─ "how far from entry / exit"
    _log_diagnostics(d, state, funding)

    # ────────────────────────────────────────
    # Apply decision
    # ────────────────────────────────────────
    actual_qty = abs(get_position_qty(SYMBOL))

    # 1) HOLD — update last_z and consec_worse only
    if d.action == 'hold':
        if d.z is not None:
            state['last_z'] = float(d.z)
        if 'new_consec_worse' in d.extras:
            state['consec_worse'] = int(d.extras['new_consec_worse'])
        save_state(STATE_FILE, state)
        return

    # 2) EXIT — flatten existing position
    if d.action.startswith('exit_'):
        if state['position'] != 0 and actual_qty > 0:
            side = 'sell' if state['position'] == 1 else 'buy'
            qty  = round_qty(actual_qty)
            # Urgent exits (SL/adverse/time_stop) → aggressive maker (1 tick inside)
            # Target/trend_off exits → passive maker (cheapest, at best bid/ask)
            urgent    = d.action in ('exit_sl', 'exit_adverse', 'exit_time_stop')
            log.info(f'Exit ({d.action}): {side} {qty}  urgent={urgent}')
            ok = place_order(side, qty, f'EXIT/{d.action}', aggressive=urgent)
            if ok:
                append_history(state, {
                    'action':     d.action,
                    'reason':     d.reason,
                    'price':      d.last_close,
                    'z':          d.z,
                    'qty':        float(qty),
                    'engine':     state.get('engine'),
                })
                reset_position(state)
        else:
            log.warning('Exit decision but no position to flatten; resetting state.')
            reset_position(state)
        if d.z is not None:
            state['last_z'] = float(d.z)
        save_state(STATE_FILE, state)
        return

    # 3) ENTER — open new MR or Trend long
    if d.action in ('enter_mr_long', 'enter_trend_long'):
        if state['position'] != 0:
            log.warning(
                f'Entry decision but state shows existing position '
                f'({state["engine"]}); skipping.'
            )
            save_state(STATE_FILE, state)
            return

        if d.notional_usd < float(MIN_TRADE_NOTIONAL_USD):
            log.info(
                f'Notional ${d.notional_usd:.2f} < min '
                f'${MIN_TRADE_NOTIONAL_USD}; skipping.'
            )
            save_state(STATE_FILE, state)
            return

        qty = round_qty(d.target_qty)
        if qty <= 0:
            log.warning(f'Rounded qty <= 0 (target={d.target_qty:.4f}); skipping.')
            save_state(STATE_FILE, state)
            return

        engine = 'MR' if d.action == 'enter_mr_long' else 'Trend'
        log.info(
            f'Entry ({engine}): buy {qty} HYPE  '
            f'notional≈${d.notional_usd:.2f}  size_factor={d.size_factor:.3f}'
        )
        ok = place_order('buy', qty, f'ENTRY/{engine}')
        if ok:
            state.update({
                'position':          1,
                'engine':            engine,
                'entry_ts_ms':       d.bar_ts_ms,
                'entry_z':           d.z,
                'entry_price':       d.last_close,
                'last_z':            d.z,
                'consec_worse':      0,
                'size_factor':       d.size_factor,
                'size_qty':          float(qty),
                'size_notional_usd': d.notional_usd,
            })
            append_history(state, {
                'action':       d.action,
                'reason':       d.reason,
                'price':        d.last_close,
                'z':            d.z,
                'qty':          float(qty),
                'engine':       engine,
                'size_factor':  d.size_factor,
                'notional_usd': d.notional_usd,
            })
        save_state(STATE_FILE, state)
        return


# ────────────────────────────────────────────────────────────────
# Startup reconciliation: align state.json with actual exchange position
# ────────────────────────────────────────────────────────────────
def reconcile_state() -> dict:
    """
    Load state.json, then compare with the real position on the exchange.
    Handles all mismatch scenarios before the scheduler starts.

    Scenarios
    ---------
    A) state=flat,   exchange=flat   → normal cold start               ✅
    B) state=in_pos, exchange=in_pos → match, resume as-is             ✅
    C) state=in_pos, exchange=flat   → position was closed externally;
                                        reset state to flat            ⚠️
    D) state=flat,   exchange=in_pos → unknown position on exchange;
                                        record it (engine=Unknown)     ⚠️
    """
    state = load_state(STATE_FILE)

    log.info('--- Position reconciliation ---')
    log.info(
        f'  state.json : position={state["position"]}  '
        f'engine={state["engine"]}  qty={state["size_qty"]}'
    )

    if DRY_RUN:
        log.info('  DRY_RUN: skipping exchange position check.')
        return state

    try:
        actual_qty = get_position_qty(SYMBOL)
    except Exception as e:
        log.error(f'  reconcile: could not fetch position ({e}); trusting state.json.')
        return state

    state_has_pos   = int(state.get('position', 0)) != 0
    exchange_has_pos = actual_qty != 0.0

    log.info(f'  exchange   : qty={actual_qty:.4f}')

    # ── Scenario B: both agree ──
    if state_has_pos and exchange_has_pos:
        log.info(
            f'  ✅ Match — resuming {state["engine"]} long  '
            f'qty={actual_qty:.4f}  '
            f'entry_z={state.get("entry_z")}  '
            f'entry_price={state.get("entry_price")}'
        )

    # ── Scenario C: state thinks in pos, exchange is flat ──
    elif state_has_pos and not exchange_has_pos:
        log.warning(
            f'  ⚠️  State shows {state["engine"]} position '
            f'but exchange is FLAT. '
            'Position was likely closed externally. Resetting state to flat.'
        )
        append_history(state, {
            'action':  'reconcile_reset',
            'reason':  'exchange_flat_but_state_in_pos',
            'engine':  state.get('engine'),
            'size_qty': state.get('size_qty'),
        })
        reset_position(state)
        save_state(STATE_FILE, state)

    # ── Scenario D: exchange has position, state is flat ──
    elif not state_has_pos and exchange_has_pos:
        direction = 1 if actual_qty > 0 else -1
        log.warning(
            f'  ⚠️  Exchange has position qty={actual_qty:.4f} '
            f'but state.json is flat. '
            'Recording as Unknown engine. Bot will manage exits normally.'
        )
        state.update({
            'position':   direction,
            'engine':     'Unknown',
            'size_qty':   abs(actual_qty),
            'entry_ts_ms': None,
            'entry_z':    None,
            'entry_price': None,
            'last_z':     None,
            'consec_worse': 0,
        })
        append_history(state, {
            'action':  'reconcile_adopt',
            'reason':  'exchange_in_pos_state_flat',
            'qty':     actual_qty,
        })
        save_state(STATE_FILE, state)

    # ── Scenario A: both flat ──
    else:
        log.info('  ✅ Both flat — clean start.')

    log.info('--- Reconciliation complete ---')
    return state


# ────────────────────────────────────────────────────────────────
# Boot
# ────────────────────────────────────────────────────────────────
def main():
    log.info('=' * 70)
    log.info('cta_hl  v4 live bot starting')
    log.info(
        f'Symbol={SYMBOL}  DRY_RUN={DRY_RUN}  '
        f'Allocated=${ALLOCATED_CAPITAL_USD} × {LEVERAGE}x = '
        f'max_notional=${MAX_NOTIONAL_USD}'
    )

    # Set leverage once at startup
    set_leverage_once()

    # Reconcile position before starting the scheduler
    reconcile_state()

    scheduler = BackgroundScheduler()
    scheduler.add_job(trading_job, CronTrigger(minute=1, hour='*'))
    scheduler.start()
    log.info('Scheduler running. Press Ctrl+C to exit.')

    try:
        while True:
            time.sleep(60)
    except (KeyboardInterrupt, SystemExit):
        log.info('Shutting down scheduler...')
        scheduler.shutdown()


if __name__ == '__main__':
    main()
