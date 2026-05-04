"""
Post-only (maker) execution algorithm for Hyperliquid.

All orders use postOnly=True + timeInForce=Alo to guarantee maker fee (0.015%).
The algo chases the best bid/ask and reprices if the market moves beyond the
refresh threshold.

Pricing modes (aggressive=False is default):
  aggressive=False  →  BUY at best_bid,        SELL at best_ask
                        (cheapest, slower fill, stays at back of queue)
  aggressive=True   →  BUY at best_bid + tick,  SELL at best_ask - tick
                        (one tick inside spread, faster fill, still maker as
                         long as it doesn't cross;  postOnly rejects if it does)
Use aggressive=True for exit orders (SL/adverse) where speed matters more than
the 1-tick price difference.
"""

import logging
import time
from decimal import Decimal

log = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────
# Order-book helpers
# ────────────────────────────────────────────────────────────────
def get_best_bid_ask(exchange, symbol: str) -> tuple:
    """Returns (best_bid, best_ask) as Decimal, or (None, None) on failure."""
    try:
        ob = exchange.fetch_order_book(symbol, limit=5)
        if not ob['bids'] or not ob['asks']:
            return None, None
        return Decimal(str(ob['bids'][0][0])), Decimal(str(ob['asks'][0][0]))
    except Exception as e:
        log.warning(f'fetch_order_book failed: {e}')
        return None, None


def _maker_price(side: str,
                 best_bid: Decimal,
                 best_ask: Decimal,
                 min_tick: Decimal,
                 aggressive: bool) -> Decimal:
    """
    Compute limit price that stays on the maker (non-crossing) side.
    aggressive=True nudges 1 tick toward mid for faster queue priority.
    """
    if side.lower() == 'buy':
        p = best_bid + min_tick if aggressive else best_bid
        # Safety: must not cross the ask
        return min(p, best_ask - min_tick)
    else:
        p = best_ask - min_tick if aggressive else best_ask
        # Safety: must not cross the bid
        return max(p, best_bid + min_tick)


# ────────────────────────────────────────────────────────────────
# Single order placement helpers
# ────────────────────────────────────────────────────────────────
def place_limit_order(exchange, symbol: str, side: str,
                      quantity: Decimal, price: Decimal):
    log.info(f'POST-ONLY {side.upper()} {quantity} {symbol} @ {price}')
    try:
        return exchange.create_order(
            symbol=symbol,
            type='limit',
            side=side,
            amount=float(quantity),
            price=float(price),
            params={'postOnly': True, 'timeInForce': 'Alo'},
        )
    except Exception as e:
        log.warning(f'place_limit_order error: {e}')
        return None


def cancel_order(exchange, symbol: str, order_id: str) -> None:
    log.info(f'Canceling order {order_id}')
    try:
        exchange.cancel_order(order_id, symbol)
    except Exception as e:
        log.warning(f'cancel_order error ({order_id}): {e}')


# ────────────────────────────────────────────────────────────────
# Main execution algo
# ────────────────────────────────────────────────────────────────
def exec_algo_v2(exchange,
                 symbol: str,
                 side: str,
                 total_quantity: Decimal,
                 refresh_price_diff_threshold: Decimal,
                 min_tick: Decimal,
                 stop_on_full_fill: bool = True,
                 sleep_interval: int = 3,
                 max_wait_seconds: int = 300,
                 aggressive: bool = False) -> Decimal:
    """
    Post-only limit-order execution.

    Parameters
    ----------
    aggressive      : if True, price one tick inside spread (faster fill,
                      still maker). Use for exit orders.
    max_wait_seconds: cancel unfilled remainder and return after this many
                      seconds. Returns filled qty.

    Returns
    -------
    filled_qty : Decimal — amount actually filled (may be < total_quantity
                 if max_wait_seconds is hit).
    """
    remaining_qty      = total_quantity
    current_order_id   = None
    current_order_price= None
    started_at         = time.monotonic()
    total_filled       = Decimal('0')

    while True:
        elapsed = time.monotonic() - started_at

        # ── Timeout: cancel open order and return what was filled ──
        if elapsed >= max_wait_seconds:
            if current_order_id:
                log.warning(
                    f'[exec] Timeout {max_wait_seconds}s reached; '
                    f'canceling {current_order_id}, filled so far={total_filled}'
                )
                cancel_order(exchange, symbol, current_order_id)
            log.warning(
                f'[exec] Exiting after timeout. '
                f'Filled {total_filled} / {total_quantity}'
            )
            break

        # ── Done ──
        if remaining_qty <= 0 or remaining_qty <= min_tick:
            log.info(f'[exec] Fully filled {total_quantity}.')
            break

        best_bid, best_ask = get_best_bid_ask(exchange, symbol)
        if best_bid is None or best_ask is None:
            log.warning('[exec] No order book; retrying...')
            time.sleep(sleep_interval)
            continue

        desired_price = _maker_price(side, best_bid, best_ask, min_tick, aggressive)

        # Minimum notional guard (Hyperliquid requires ≥ $20)
        if desired_price * remaining_qty < Decimal('20'):
            log.info('[exec] Remaining notional < $20; treating as done.')
            break

        # ── No open order: place new ──
        if not current_order_id:
            order = place_limit_order(exchange, symbol, side,
                                      remaining_qty, desired_price)
            if order and 'id' in order:
                current_order_id    = order['id']
                current_order_price = desired_price

        # ── Have open order: poll + maybe reprice ──
        else:
            order_info = None
            try:
                order_info = exchange.fetch_order(id=current_order_id,
                                                  symbol=symbol)
            except Exception as e:
                log.warning(f'[exec] fetch_order error: {e}')

            if order_info:
                status   = order_info.get('status', '').lower()
                filled   = Decimal(str(order_info.get('filled',  '0')))
                amount   = Decimal(str(order_info.get('amount',  '0')))
                o_remain = amount - filled

                newly_filled = filled - (total_quantity - remaining_qty)
                if newly_filled > 0:
                    log.info(f'[exec] Partial fill +{newly_filled}  '
                             f'(total filled={filled})')
                    remaining_qty -= newly_filled
                    total_filled  += newly_filled
                    remaining_qty  = max(Decimal('0'), remaining_qty)

                if status == 'closed' or o_remain <= 0:
                    log.info(f'[exec] Order {current_order_id} fully closed.')
                    current_order_id    = None
                    current_order_price = None
                    if remaining_qty <= 0 and stop_on_full_fill:
                        break

                elif status in ('canceled', 'expired', 'rejected'):
                    log.info(f'[exec] Order {current_order_id} → {status}; re-placing.')
                    current_order_id    = None
                    current_order_price = None

                else:
                    # Reprice if market moved beyond threshold
                    price_drift = abs(desired_price - current_order_price)
                    if price_drift >= refresh_price_diff_threshold:
                        log.info(
                            f'[exec] Repricing: drift={price_drift}  '
                            f'old={current_order_price} → new={desired_price}'
                        )
                        cancel_order(exchange, symbol, current_order_id)
                        current_order_id    = None
                        current_order_price = None
                        order = place_limit_order(exchange, symbol, side,
                                                  remaining_qty, desired_price)
                        if order and 'id' in order:
                            current_order_id    = order['id']
                            current_order_price = desired_price

        time.sleep(sleep_interval)

    log.info(f'[exec] Done. total_filled={total_filled} / {total_quantity}')
    return total_filled
