import requests
import pandas as pd
import logging
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def fetch_candles(coin, interval='1h', start_time=None, end_time=None, max_per_request=500):
    headers = {
        'Accept': '*/*',
        'Accept-Language': 'en-US,en;q=0.6',
        'Connection': 'keep-alive',
        'Content-Type': 'application/json',
        'Origin': 'https://app.hyperliquid.xyz',
        'Referer': 'https://app.hyperliquid.xyz/',
        'Sec-Fetch-Dest': 'empty',
        'Sec-Fetch-Mode': 'cors',
        'Sec-Fetch-Site': 'same-site',
        'Sec-GPC': '1',
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/139.0.0.0 Safari/537.36',
        'sec-ch-ua': '"Not;A=Brand";v="99", "Brave";v="139", "Chromium";v="139"',
        'sec-ch-ua-mobile': '?0',
        'sec-ch-ua-platform': '"Windows"',
    }
    url = 'https://api-ui.hyperliquid.xyz/info'
    all_candles = []
    current_start = start_time
    while current_start < end_time:
        json_data = {
            'req': {
                'coin': coin,
                'interval': interval,
                'startTime': current_start,
                'endTime': end_time,
            },
            'type': 'candleSnapshot',
        }
        response = requests.post(url, headers=headers, json=json_data)
        if response.status_code != 200:
            logging.error(f"Error fetching candles: {response.status_code} - {response.text}")
            break
        candles = response.json()
        if not candles:
            break
        all_candles.extend(candles)
        last_candle = candles[-1]
        current_start = last_candle['T'] + 1
        if len(candles) < max_per_request:
            break
        time.sleep(1)
    if all_candles:
        df = pd.DataFrame(all_candles)
        df['t'] = pd.to_datetime(df['t'], unit='ms')
        df['T'] = pd.to_datetime(df['T'], unit='ms')
        df = df[['t', 'o', 'h', 'l', 'c', 'v']]
        df = df.astype({'o': float, 'h': float, 'l': float, 'c': float, 'v': float})
        return df
    return pd.DataFrame()
