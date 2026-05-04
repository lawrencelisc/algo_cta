"""
Live funding-rate fetcher for Hyperliquid.

Used by the v4 strategy as a gate for the Trend Long engine
(blocks entries when funding is too expensive).
"""
import requests
import time
import logging
from typing import Optional


HEADERS = {
    'Accept':       '*/*',
    'Content-Type': 'application/json',
    'User-Agent':   'cta_hl-bot/0.1',
}
URL = 'https://api.hyperliquid.xyz/info'


def fetch_recent_funding(coin: str = 'HYPE',
                         lookback_hours: int = 24,
                         retries: int = 3) -> Optional[float]:
    """
    Fetch the latest 24h of hourly funding rates and return the mean.
    Returns None if the API is unreachable.
    """
    end_ms   = int(time.time() * 1000)
    start_ms = end_ms - lookback_hours * 3600 * 1000

    payload = {
        'type':      'fundingHistory',
        'coin':      coin,
        'startTime': start_ms,
        'endTime':   end_ms,
    }

    for attempt in range(retries):
        try:
            r = requests.post(URL, headers=HEADERS, json=payload, timeout=10)
            if r.status_code != 200:
                logging.warning(
                    f"Funding fetch HTTP {r.status_code} (attempt {attempt+1}/{retries})"
                )
                time.sleep(1)
                continue
            data = r.json()
            if not data:
                return 0.0
            rates = [float(d['fundingRate']) for d in data if 'fundingRate' in d]
            if not rates:
                return 0.0
            return sum(rates) / len(rates)
        except Exception as e:
            logging.warning(f"Funding fetch error: {e} (attempt {attempt+1}/{retries})")
            time.sleep(1)

    return None
