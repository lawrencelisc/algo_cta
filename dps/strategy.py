import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def compute_signal(df_perp, df_spot, rolling_window, long_threshold, short_threshold, strategy_type):
    if df_perp.empty or df_spot.empty or len(df_perp) < rolling_window:
        logging.warning("Insufficient data for computation.")
        return 0
    merged_df = pd.merge(df_perp, df_spot, on='t', suffixes=('_perp', '_spot'))
    merged_df['basis'] = merged_df['c_perp'] / merged_df['c_spot'] - 1
    merged_df['basis'] = merged_df['basis'].ffill()
    merged_df = merged_df[:-1]
    df = merged_df[['t', 'c_perp', 'basis']].copy()
    df.rename(columns={'c_perp': 'c', 'basis': 'premium'}, inplace=True)
    df['ma_premium'] = df['premium'].rolling(window=rolling_window).mean()
    df['deviation'] = df['premium'] - df['ma_premium']
    latest_dev = df['deviation'].iloc[-1]
    if strategy_type == 'long_only':
        return 1 if latest_dev < long_threshold else 0
    elif strategy_type == 'short_only':
        return -1 if latest_dev > short_threshold else 0
    else:  # combined
        if latest_dev < long_threshold:
            return 1
        elif latest_dev > short_threshold:
            return -1
        return 0
