import sys

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)


#fr_df = pd.read_csv("Users/lawrence/Desktop/MyPython_ErnestYuen/cta_hl/backtest/HYPE_hyperliquid_funding.csv")
perp_df = pd.read_csv(fr'HYPE_1h_full.csv')
spot_df = pd.read_csv(fr'@107_1h_full.csv')


# spot_df.tail()
# perp_df.tail()


merged_df = pd.merge(perp_df, spot_df, on='t', suffixes=('_perp', '_spot'))
merged_df['date_time'] = pd.to_datetime(merged_df['t'])
merged_df = merged_df.iloc[:-1]


merged_df['basis'] = merged_df['c_perp'] / merged_df['c_spot'] - 1


merged_df['basis'] = merged_df['basis'].ffill()


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

# Plot perp close price on the first subplot
ax1.plot(merged_df['date_time'], merged_df['c_perp'], color='tab:blue', label='Perp Close')
ax1.set_ylabel('Perp Close', color='tab:blue')
ax1.tick_params(axis='y', labelcolor='tab:blue')
ax1.legend(loc='upper left')
ax1.set_title('Perp Close Over Time')

# Plot premium on the second subplot
ax2.plot(merged_df['date_time'], merged_df['basis'], color='tab:red', label='Basis')
ax2.set_ylabel('Basis', color='tab:red')
ax2.tick_params(axis='y', labelcolor='tab:red')
ax2.legend(loc='upper left')
ax2.set_title('Basis Over Time')

plt.xlabel('Time')
plt.tight_layout()
plt.show()




df = merged_df[['date_time', 'c_perp', 'basis']].copy()
df.rename(columns={'c_perp': 'c', 'basis': 'premium'}, inplace=True)

df['returns'] = df['c'].pct_change()
transaction_cost = 4E-4  # Transaction cost per trade


# Backtest function with transaction costs and strategy type
def backtest_reversion(df, rolling_window, long_threshold, short_threshold, strategy_type='combined'):
    """
    Mean-reversion strategy on basis premium with transaction costs:
    - Compute rolling MA of premium
    - Deviation = premium - MA
    - Long (1) if deviation < long_threshold (negative deviation)
    - Short (-1) if deviation > short_threshold (positive deviation)
    - Strategy types: 'long_only', 'short_only', 'combined'
    """
    df = df.copy()

    # Compute rolling moving average of premium
    df['ma_premium'] = df['premium'].rolling(window=rolling_window).mean()

    # Compute deviation
    df['deviation'] = df['premium'] - df['ma_premium']

    # Generate signals based on strategy type
    if strategy_type == 'long_only':
        conditions = [(df['deviation'] < long_threshold)]
        choices = [1]
    elif strategy_type == 'short_only':
        conditions = [(df['deviation'] > short_threshold)]
        choices = [-1]
    else:  # combined
        conditions = [
            (df['deviation'] < long_threshold),
            (df['deviation'] > short_threshold)
        ]
        choices = [1, -1]

    df['signal'] = np.select(conditions, choices, default=0)

    # Shift signal to avoid look-ahead bias
    df['position'] = df['signal'].shift(1)

    # Calculate transaction costs on position changes
    df['trade'] = df['position'].diff().abs()
    df['transaction_cost'] = df['trade'] * transaction_cost

    # Strategy returns: position * returns - transaction costs
    df['strategy_returns'] = df['position'] * df['returns'] - df['transaction_cost']
    # Cumulative returns
    df['cum_strategy_returns'] = (1 + df['strategy_returns']).cumprod() - 1
    df['cum_buy_hold_returns'] = (1 + df['returns']).cumprod() - 1

    # Performance metrics
    total_return = df['cum_strategy_returns'].iloc[-1] if not df.empty else 0
    buy_hold_return = df['cum_buy_hold_returns'].iloc[-1] if not df.empty else 0
    num_trades = df['trade'].sum()
    sharpe_ratio = (df['strategy_returns'].mean() / df['strategy_returns'].std()) * np.sqrt(252 * 24) if df[
                                                                                                             'strategy_returns'].std() != 0 else 0

    resuls = {
        'rolling_window': rolling_window,
        'long_threshold': long_threshold,
        'short_threshold': short_threshold,
        'strategy_type': strategy_type,
        'total_return': total_return,
        'buy_hold_return': buy_hold_return,
        'sharpe_ratio': sharpe_ratio,
        'num_trades': num_trades,
        'total_transaction_costs': df['transaction_cost'].sum(),
    }

    return resuls, df


# Parameter combinations to test
param_combinations = [
    {'rolling_window': 3, 'long_threshold': -0.00025, 'short_threshold': 0.00025},
    {'rolling_window': 3, 'long_threshold': -0.0005, 'short_threshold': 0.0005},
    {'rolling_window': 6, 'long_threshold': -0.00025, 'short_threshold': 0.00025},
    {'rolling_window': 6, 'long_threshold': -0.0005, 'short_threshold': 0.0005},
    {'rolling_window': 9, 'long_threshold': -0.00025, 'short_threshold': 0.00025},
    {'rolling_window': 9, 'long_threshold': -0.0005, 'short_threshold': 0.0005},
    {'rolling_window': 12, 'long_threshold': -0.00025, 'short_threshold': 0.00025},
    {'rolling_window': 12, 'long_threshold': -0.0005, 'short_threshold': 0.0005},
    {'rolling_window': 24, 'long_threshold': -0.0001, 'short_threshold': 0.0001},
    {'rolling_window': 24, 'long_threshold': -0.00025, 'short_threshold': 0.00025},
    {'rolling_window': 48, 'long_threshold': -0.0001, 'short_threshold': 0.0001},
    {'rolling_window': 48, 'long_threshold': -0.00025, 'short_threshold': 0.00025},
    {'rolling_window': 96, 'long_threshold': -0.0001, 'short_threshold': 0.0001},
    {'rolling_window': 96, 'long_threshold': -0.00025, 'short_threshold': 0.00025},
]

# Strategy types
strategy_types = ['combined', 'long_only', 'short_only']


# Run backtests
results = []
for params in param_combinations:
    for strategy_type in strategy_types:
        result, df_result = backtest_reversion(
            df,
            rolling_window=params['rolling_window'],
            long_threshold=params['long_threshold'],
            short_threshold=params['short_threshold'],
            strategy_type=strategy_type
        )
        results.append(result)

# Convert to DataFrame
results_df = pd.DataFrame(results)



# Example: Plot for one combination (requires matplotlib)
import matplotlib.pyplot as plt

# Plot for one combination
example_params = param_combinations[3]
example_type = 'long_only'
result, df_example = backtest_reversion(
    df,
    rolling_window=example_params['rolling_window'],
    long_threshold=example_params['long_threshold'],
    short_threshold=example_params['short_threshold'],
    strategy_type=example_type
)

plt.figure(figsize=(12, 6))
plt.plot(df_example.index, df_example['cum_strategy_returns'], label='Strategy Returns')
plt.plot(df_example.index, df_example['cum_buy_hold_returns'], label='Buy & Hold')
plt.title(f"Cumulative Returns (Window={example_params['rolling_window']}, Long Thresh={example_params['long_threshold']}, Short Thresh={example_params['short_threshold']}, Type={example_type})")
plt.xlabel('Timestamp')
plt.ylabel('Cumulative Return')
plt.legend()
plt.show()
