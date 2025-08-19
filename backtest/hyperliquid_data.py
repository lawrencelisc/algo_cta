import requests
import pandas as pd
import datetime
import time


def get_hyperliquid_markets():
    """
    Fetch all available markets from Hyperliquid

    Returns:
        List of coin symbols
    """
    url = "https://api.hyperliquid.xyz/info"

    try:
        # Try with allMids endpoint
        payload = {"type": "allMids"}
        response = requests.post(url, json=payload, timeout=10)

        if response.status_code == 200:
            data = response.json()
            if isinstance(data, dict) and data:
                print("Successfully fetched Hyperliquid markets using allMids endpoint")
                return list(data.keys())

        # Try with meta endpoint
        payload = {"type": "meta"}
        response = requests.post(url, json=payload, timeout=10)

        if response.status_code == 200:
            data = response.json()
            if "universe" in data:
                coins = [asset['name'] for asset in data.get('universe', [])]
                print("Successfully fetched Hyperliquid markets using meta endpoint")
                return coins

        print(f"Error fetching Hyperliquid markets: {response.status_code} - {response.text}")

    except Exception as e:
        print(f"Exception fetching Hyperliquid markets: {e}")
    return []


def get_hyperliquid_funding_rates(coin, start_date=None, end_date=None, debug_mode=False, max_results=None):
    """
    Fetch historical funding rates from Hyperliquid with pagination to handle the 500 data point limit.
    Paginates by updating startTime forward, assuming data is returned in descending order.

    Args:
        coin: The coin symbol (e.g., 'HYPE')
        start_date: The start date (datetime.datetime)
        end_date: The end date (datetime.datetime)
        debug_mode: If True, prints additional debugging information
        max_results: Maximum number of results to return (None for all available)

    Returns:
        DataFrame with funding rate data
    """
    url = "https://api.hyperliquid.xyz/info"

    # Convert dates to millisecond timestamps
    end_timestamp_ms = int(end_date.timestamp() * 1000) if end_date else int(time.time() * 1000)
    start_timestamp_ms = int(start_date.timestamp() * 1000) if start_date else (
            end_timestamp_ms - 30 * 24 * 60 * 60 * 1000)

    all_funding_data = []
    page_count = 0
    current_start_ms = start_timestamp_ms

    while current_start_ms < end_timestamp_ms:
        if max_results and len(all_funding_data) >= max_results:
            break

        payload = {
            "type": "fundingHistory",
            "coin": coin,
            "startTime": current_start_ms,
            "endTime": end_timestamp_ms
        }

        if debug_mode:
            print(f"\nFetching page {page_count + 1}")
            print(f"Start time: {datetime.datetime.fromtimestamp(current_start_ms / 1000)}")
            print(f"End time: {datetime.datetime.fromtimestamp(end_timestamp_ms / 1000)}")
            print(f"Payload: {payload}")

        try:
            print(f"Fetching Hyperliquid funding rates for {coin} (page {page_count + 1})")
            response = requests.post(url, json=payload, timeout=15)

            if response.status_code == 200:
                data = response.json()

                if data and isinstance(data, list):
                    data_len = len(data)
                    print(f"Retrieved {data_len} records for page {page_count + 1}")

                    if data_len == 0:
                        # No more data
                        break

                    # Add to accumulated data
                    all_funding_data.extend(data)

                    if data_len < 500:
                        # If less than 500 records, we've reached the end
                        break

                    # Get the newest timestamp in the current batch (assuming descending order)
                    newest_timestamp = max(entry.get('time', 0) for entry in data)

                    if newest_timestamp <= current_start_ms:
                        # If we didn't progress, avoid infinite loop
                        break

                    # Set the next start time to just after the newest record in this batch
                    current_start_ms = newest_timestamp + 1  # Add 1 ms to avoid overlap
                    page_count += 1

                    # Respect API rate limits
                    time.sleep(1)
                else:
                    print(f"Invalid or empty data returned for page {page_count + 1}")
                    break
            else:
                print(f"Error fetching data: {response.status_code} - {response.text}")
                break

        except Exception as e:
            print(f"Exception while fetching page {page_count + 1}: {e}")
            break

    if all_funding_data:
        print(f"Successfully fetched total {len(all_funding_data)} funding rate entries for {coin}")

        # Remove any duplicate records based on the 'time' field
        unique_data = {}
        for entry in all_funding_data:
            if 'time' in entry:
                unique_data[entry['time']] = entry

        unique_funding_data = list(unique_data.values())
        print(f"After removing duplicates: {len(unique_funding_data)} records")

        df = pd.DataFrame(unique_funding_data)

        # Convert timestamp to datetime
        if 'time' in df.columns:
            df['date_time'] = pd.to_datetime(df['time'], unit='ms')

            # Sort by timestamp in ascending order (oldest first)
            df = df.sort_values('date_time', ascending=True)
            df.set_index('date_time', inplace=True)
        # Convert funding rate to float
        if 'fundingRate' in df.columns:
            df['funding_rate'] = pd.to_numeric(df['fundingRate'], errors='coerce')

        # Add market and source columns
        df['market'] = coin
        df['exchange'] = 'hyperliquid'

        return df

    return pd.DataFrame()  # Return empty DataFrame if no data


if __name__ == '__main__':
    markets = get_hyperliquid_markets()
    perp_markets = []

    for market in markets:
        if market[0] == '@':
            continue
        perp_markets.append(market)

    # Set start_date to a date before HYPE's launch to capture full history
    start_date = datetime.datetime(2024, 1, 1)  # Before HYPE's estimated launch
    end_date = datetime.datetime.now()

    perp_markets = ['HYPE']  # Focus on HYPE

    for token in perp_markets:
        # Fetch funding rates with pagination
        funding_df = get_hyperliquid_funding_rates(token, start_date, end_date, debug_mode=True)

        if not funding_df.empty:
            print(f"Retrieved total of {len(funding_df)} funding rates for {token}")
            print("First few records:")
            print(funding_df.head())
            print("\nLast few records:")
            print(funding_df.tail())

            # Save to CSV
            funding_df.to_csv(f"./{token}_hyperliquid_funding.csv")
        else:
            print(f"Could not retrieve funding rates for {token}")