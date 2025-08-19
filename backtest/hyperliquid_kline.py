import requests
import time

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

start_time = 1726963200000  # Your original startTime
end_time = 1755475200000  # Your original endTime
interval = '1h'  # Interval
# coin = 'HYPE'  # Coin
coin = '@107'  # Coin
max_per_request = 500  # From docs, limit is 500 candles per request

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
        print(f"Error: {response.status_code} - {response.text}")
        break

    candles = response.json()

    if not candles:
        print("No more data returned.")
        break

    all_candles.extend(candles)

    # Assuming candles are sorted ascending (oldest to newest)
    last_candle = candles[-1]
    current_start = last_candle['T'] + 1  # Next start time is after the last candle's end time

    print(f"Fetched {len(candles)} candles. Total so far: {len(all_candles)}")

    if len(candles) < max_per_request:
        print("Fetched less than limit; end of data.")
        break

    # Optional: Add a small delay to avoid rate limiting
    time.sleep(1)  # 1 second delay

# Now all_candles contains the full list
print(f"Total candles fetched: {len(all_candles)}")

# Optional: Save to CSV or process further
import pandas as pd

df = pd.DataFrame(all_candles)
df['t'] = pd.to_datetime(df['t'], unit='ms')
df['T'] = pd.to_datetime(df['T'], unit='ms')

df.to_csv(f'{coin}_{interval}_full.csv', index=False)
