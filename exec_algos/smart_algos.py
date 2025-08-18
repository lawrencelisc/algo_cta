import logging
import time
from decimal import Decimal

import ccxt


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)


def get_best_bid_ask(exchange, symbol):
    """
    Fetch order book and return best bid and ask as Decimals, or (None, None) if unavailable.
    """
    orderbook = exchange.fetch_order_book(symbol, limit=5)
    if not orderbook["bids"] or not orderbook["asks"]:
        return None, None
    best_bid = Decimal(str(orderbook["bids"][0][0]))
    best_ask = Decimal(str(orderbook["asks"][0][0]))
    return best_bid, best_ask


def place_limit_order(exchange, symbol, side, quantity, price):
    """
    Place a limit order and return the resulting order dictionary (with 'id') if successful.
    """
    logging.info(f"Placing {side.upper()} limit order: {quantity} {symbol} at price {price}")
    try:
        order = exchange.create_order(
            symbol=symbol,
            type="limit",
            side=side,
            amount=float(quantity),
            price=float(price),
            params={
                'postOnly': True,
                'timeInForce': 'Alo',
                # 'timeInForce': 'Gtc',
            }
        )
        return order
    except Exception as e:
        logging.warning(f"Error placing limit order: {e}")
        return None


def cancel_order(exchange, symbol, order_id):
    """
    Cancel an order by ID on the given exchange.
    """
    logging.info(f"Canceling order {order_id}")
    try:
        exchange.cancel_order(order_id, symbol)
    except Exception as e:
        logging.warning(f"Error canceling order {order_id}: {e}")


def exec_algo_v2(exchange, symbol, side, total_quantity: Decimal,
                 refresh_price_diff_threshold: Decimal, min_tick: Decimal,
                 stop_on_full_fill: bool = True, sleep_interval: int = 3):
    """
    Core logic to place/cancel a limit order, track partial fills, and refresh if price moves.
    """
    remaining_qty = total_quantity

    current_order_id = None
    current_order_price = None

    while True:
        # Check if we've filled everything
        if remaining_qty <= 0 or remaining_qty <= min_tick:
            logging.info("All requested quantity has been filled!")
            if stop_on_full_fill:
                logging.info("Exiting because total quantity was filled.")
                break

        # Fetch best bid/ask from the orderbook
        best_bid, best_ask = get_best_bid_ask(exchange=exchange, symbol=symbol)
        if best_bid is None or best_ask is None:
            logging.warning("Couldn't fetch best bid/ask. Retrying...")
            time.sleep(sleep_interval)
            continue

        # Decide our desired price
        # desired_price = best_ask if SIDE.lower() == "buy" else best_bid
        desired_price = best_bid if side.lower() == "buy" else best_ask

        if desired_price * remaining_qty < 20:
            logging.info("Too small. All requested quantity has been filled!")
            break

        if not current_order_id:
            # If no active order, place a new one
            order = place_limit_order(
                exchange=exchange, symbol=symbol, side=side, quantity=remaining_qty, price=desired_price
            )
            if order and "id" in order:
                current_order_id = order["id"]
                current_order_price = desired_price
        else:
            # If we have an existing order, check its status
            order_info = None
            try:
                order_info = exchange.fetch_order(id=current_order_id, symbol=symbol)
            except Exception as e:
                logging.warning(f"Error fetching order {current_order_id}: {e}")

            if order_info:
                status = order_info.get("status", "").lower()  # e.g. "open", "closed", "canceled"
                filled = Decimal(str(order_info.get("filled", "0")))
                amount = Decimal(str(order_info.get("amount", "0")))
                order_remaining = amount - filled

                # Calculate how much has been newly filled
                local_filled_so_far = total_quantity - remaining_qty
                newly_filled = filled - local_filled_so_far
                if newly_filled > 0:
                    logging.info(f"Order {current_order_id} newly filled {newly_filled} {symbol}.")
                    remaining_qty -= newly_filled
                    if remaining_qty < 0:
                        remaining_qty = Decimal("0")

                # If the order is fully filled or forcibly closed
                if status in ["closed"] or (order_remaining <= 0):
                    logging.info(f"Order {current_order_id} is fully filled or closed.")
                    current_order_id = None
                    current_order_price = None
                    if remaining_qty <= 0:
                        logging.info("All requested quantity has been filled!")
                        if stop_on_full_fill:
                            break

                elif status in ["canceled", "expired", "rejected"]:
                    logging.info(f"Order {current_order_id} ended with status={status}.")
                    current_order_id = None
                    current_order_price = None

                else:
                    # status is "open" or "partially_filled"
                    price_diff = abs(desired_price - current_order_price)
                    if price_diff >= refresh_price_diff_threshold:
                        logging.info("Market moved beyond threshold; canceling and re-placing order.")
                        cancel_order(exchange, symbol, current_order_id)
                        current_order_id = None
                        current_order_price = None

                        if remaining_qty > 0:
                            order = place_limit_order(
                                exchange=exchange, symbol=symbol, side=side, quantity=remaining_qty, price=desired_price
                            )
                            if order and "id" in order:
                                current_order_id = order["id"]
                                current_order_price = desired_price

        # Sleep briefly before next iteration
        time.sleep(sleep_interval)

    logging.info("Execution loop finished.")
