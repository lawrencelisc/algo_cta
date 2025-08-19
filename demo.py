import ccxt

exchange = ccxt.hyperliquid({
    'apiKey': API_CONFIG.get('api_key', ''),
    'secret': API_CONFIG.get('secret', ''),
    'walletAddress': API_CONFIG.get('wallet_address', ''),
    'privateKey': API_CONFIG.get('private_key', ''),
    'enableRateLimit': True,
})

