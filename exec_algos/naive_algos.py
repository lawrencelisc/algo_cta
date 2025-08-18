import logging
import time
from decimal import Decimal
import random

import ccxt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)


def get_best_bid_ask_and_qty(exchange, symbol):
    """
    Fetch order book and return best bid/ask prices and quantities as Decimals, or None if unavailable.
    """
    orderbook = exchange.fetch_order_book(symbol, limit=5)
    if not orderbook["bids"] or not orderbook["asks"]:
        return None, None, None, None
    best_bid_price = Decimal(str(orderbook["bids"][0][0]))
    best_bid_qty = Decimal(str(orderbook["bids"][0][1]))
    best_ask_price = Decimal(str(orderbook["asks"][0][0]))
    best_ask_qty = Decimal(str(orderbook["asks"][0][1]))
    return best_bid_price, best_bid_qty, best_ask_price, best_ask_qty


def place_market_order(exchange, symbol, side, quantity):
    """
    Place a market order and return the resulting order dictionary (with 'id') if successful.
    """
    logging.info(f"Placing {side.upper()} market order: {quantity} {symbol}")
    try:
        order = exchange.create_order(
            symbol=symbol,
            type="market",
            side=side,
            amount=float(quantity),
        )
        return order
    except Exception as e:
        logging.warning(f"Error placing market order: {e}")
        return None


def exec_algo_v0(exchange, symbol, side, total_quantity: Decimal,
                 min_tick: Decimal, stop_on_full_fill: bool = True, sleep_interval: int = 3):
    """
    Pure market order execution: place market orders until the total quantity is filled.
    """
    remaining_qty = total_quantity

    while True:
        if remaining_qty <= 0 or remaining_qty <= min_tick:
            logging.info("All requested quantity has been filled!")
            if stop_on_full_fill:
                logging.info("Exiting because total quantity was filled.")
                break

        order = place_market_order(exchange=exchange, symbol=symbol, side=side, quantity=remaining_qty)
        if order and "id" in order:
            order_id = order["id"]
            filled = Decimal("0")
            while True:
                try:
                    order_info = exchange.fetch_order(id=order_id, symbol=symbol)
                    status = order_info.get("status", "").lower()
                    new_filled = Decimal(str(order_info.get("filled", "0")))
                    newly_filled = new_filled - filled
                    if newly_filled > 0:
                        logging.info(f"Order {order_id} filled {newly_filled} {symbol}.")
                        remaining_qty -= newly_filled
                        filled = new_filled
                    if status in ["closed", "canceled", "expired", "rejected"] or remaining_qty <= 0:
                        break
                    time.sleep(1)
                except Exception as e:
                    logging.warning(f"Error fetching order {order_id}: {e}")
                    time.sleep(sleep_interval)
                    break

        time.sleep(sleep_interval)

    logging.info("Execution loop finished.")


def exec_algo_v1(exchange, symbol, side, total_quantity: Decimal,
                 min_tick: Decimal, stop_on_full_fill: bool = True, sleep_interval: int = 3):
    """
    Market order execution taking only the quantity of the opposite best side continuously with random refresh seconds.
    """
    remaining_qty = total_quantity

    while True:
        if remaining_qty <= 0 or remaining_qty <= min_tick:
            logging.info("All requested quantity has been filled!")
            if stop_on_full_fill:
                logging.info("Exiting because total quantity was filled.")
                break

        best_bid_price, best_bid_qty, best_ask_price, best_ask_qty = get_best_bid_ask_and_qty(exchange, symbol)
        if best_bid_price is None or best_ask_price is None:
            logging.warning("Couldn't fetch order book. Retrying...")
            time.sleep(sleep_interval)
            continue

        if side.lower() == 'buy':
            take_qty = min(remaining_qty, best_ask_qty)
        else:
            take_qty = min(remaining_qty, best_bid_qty)

        if take_qty <= 0 or take_qty <= min_tick:
            logging.info("Take quantity too small. Exiting.")
            break

        order = place_market_order(exchange=exchange, symbol=symbol, side=side, quantity=take_qty)
        if order and "id" in order:
            order_id = order["id"]
            filled = Decimal("0")
            while True:
                try:
                    order_info = exchange.fetch_order(id=order_id, symbol=symbol)
                    status = order_info.get("status", "").lower()
                    new_filled = Decimal(str(order_info.get("filled", "0")))
                    newly_filled = new_filled - filled
                    if newly_filled > 0:
                        logging.info(f"Order {order_id} filled {newly_filled} {symbol}.")
                        remaining_qty -= newly_filled
                        filled = new_filled
                    if status in ["closed", "canceled", "expired", "rejected"] or remaining_qty <= 0:
                        break
                    time.sleep(1)
                except Exception as e:
                    logging.warning(f"Error fetching order {order_id}: {e}")
                    time.sleep(sleep_interval)
                    break

        # Random refresh between 1 and 5 seconds
        random_sleep = random.uniform(1, 5)
        logging.info(f"Sleeping for {random_sleep:.2f} seconds.")
        time.sleep(random_sleep)

    logging.info("Execution loop finished.")
