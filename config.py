from decimal import Decimal
import yaml
import os

# Load API keys from config.yaml
def load_api_config():
    config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
    try:
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)
            hyperliquid_config = config.get('hyperliquid', {})
            required_keys = ['api_key', 'secret', 'wallet_address', 'private_key']
            for key in required_keys:
                if key not in hyperliquid_config or not hyperliquid_config[key]:
                    raise Exception(f"Missing or empty {key} in config.yaml")
            return hyperliquid_config
    except FileNotFoundError:
        raise Exception("config.yaml not found. Please create it with hyperliquid api_key, secret, wallet_address, and private_key.")
    except Exception as e:
        raise Exception(f"Error loading config.yaml: {e}")

API_CONFIG = load_api_config()

# Strategy parameters
ROLLING_WINDOW = 24  # hours
LONG_THRESHOLD = -0.00025
SHORT_THRESHOLD = 0.00025
STRATEGY_TYPE = 'combined'  # 'long_only', 'short_only', 'combined'
QUANTITY = Decimal('100')  # Fixed quantity to trade
SYMBOL = 'HYPE/USDT'  # Trading pair
MIN_TICK = Decimal('0.01')
REFRESH_DIFF = Decimal('0.01')  # Threshold to refresh order
