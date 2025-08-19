import logging
import time
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
import ccxt
from dps.fetch_data import fetch_candles
from dps.strategy import compute_signal
from dps.execution import exec_algo_v2
from config import ROLLING_WINDOW, LONG_THRESHOLD, SHORT_THRESHOLD, STRATEGY_TYPE, QUANTITY, SYMBOL, MIN_TICK, REFRESH_DIFF, API_CONFIG

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Exchange setup
exchange = ccxt.hyperliquid({
    'apiKey': API_CONFIG.get('api_key', ''),
    'secret': API_CONFIG.get('secret', ''),
    'walletAddress': API_CONFIG.get('wallet_address', ''),
    'privateKey': API_CONFIG.get('private_key', ''),
    'enableRateLimit': True,
})

# Global position tracking
current_position = 0

def get_current_position(symbol):
    try:
        positions = exchange.fetch_positions([symbol])
        for pos in positions:
            if pos['symbol'] == symbol:
                amount = float(pos['info']['amount'])
                if amount > 0:
                    return 1
                elif amount < 0:
                    return -1
                return 0
    except Exception as e:
        logging.error(f"Error fetching position: {e}")
    return 0

def trading_job():
    global current_position
    now = int(time.time() * 1000)
    start_time = now - (ROLLING_WINDOW + 1) * 3600 * 1000
    df_perp = fetch_candles('HYPE', '1h', start_time, now)
    df_spot = fetch_candles('@107', '1h', start_time, now)
    signal = compute_signal(df_perp, df_spot, ROLLING_WINDOW, LONG_THRESHOLD, SHORT_THRESHOLD, STRATEGY_TYPE)
    current_position = get_current_position(SYMBOL)
    if signal != current_position:
        logging.info(f"Signal change: {current_position} -> {signal}")
        if current_position != 0:
            flatten_side = 'sell' if current_position == 1 else 'buy'
            logging.info(f"Flattening position: {flatten_side} {QUANTITY}")
            exec_algo_v2(exchange, SYMBOL, flatten_side, QUANTITY, REFRESH_DIFF, MIN_TICK)
        if signal != 0:
            enter_side = 'buy' if signal == 1 else 'sell'
            logging.info(f"Entering new position: {enter_side} {QUANTITY}")
            exec_algo_v2(exchange, SYMBOL, enter_side, QUANTITY, REFRESH_DIFF, MIN_TICK)
        current_position = signal

def main():
    scheduler = BackgroundScheduler()
    scheduler.add_job(trading_job, CronTrigger(minute=1, hour='*'))
    scheduler.start()
    logging.info("Scheduler started. Press Ctrl+C to exit.")
    try:
        while True:
            time.sleep(60)
    except (KeyboardInterrupt, SystemExit):
        scheduler.shutdown()

if __name__ == "__main__":
    main()
