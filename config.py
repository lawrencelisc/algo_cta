"""
Configuration module for the live trading bot (v4 strategy).

Secrets are loaded from config.yaml (gitignored).
Strategy + safety parameters are kept here as Python constants so they are
versioned alongside the code.
"""
from decimal import Decimal
import os
import yaml


# ────────────────────────────────────────────────────────────────
# 1. SECRETS LOADING
# ────────────────────────────────────────────────────────────────
def load_api_config():
    config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')
    try:
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)
        hl = cfg.get('hyperliquid', {})
        for k in ('wallet_address', 'private_key'):
            if not hl.get(k):
                raise Exception(f"Missing or empty '{k}' in config.yaml")
            # YAML 1.1 parses 0x... as hex integers; force to str
            hl[k] = str(hl[k])
        return hl
    except FileNotFoundError:
        raise Exception(
            "config.yaml not found.\n"
            "Create it with:\n"
            "  hyperliquid:\n"
            "    wallet_address: 0x...\n"
            "    private_key:    0x..."
        )

API_CONFIG = load_api_config()


# ────────────────────────────────────────────────────────────────
# 2. SYMBOLS
# ────────────────────────────────────────────────────────────────
SYMBOL       = 'HYPE/USDC:USDC'   # Hyperliquid perp via ccxt
PERP_COIN    = 'HYPE'              # Hyperliquid info-API coin id
SPOT_COIN    = '@107'              # Hyperliquid info-API spot id (HYPE/USDC)
INTERVAL     = '1h'

# Tick / size guards
MIN_TICK            = Decimal('0.01')
REFRESH_DIFF        = Decimal('0.01')
MIN_NOTIONAL_USD    = Decimal('20')     # Hyperliquid min order notional
HYPE_QTY_PRECISION  = 2                  # 0.01 HYPE step


# ────────────────────────────────────────────────────────────────
# 3. STRATEGY PARAMETERS  (v4 best-of-WFA; all 5 folds picked these)
# ────────────────────────────────────────────────────────────────
# Kalman 2-D filter
KALMAN_LAMBDA     = 1e-2     # process noise on level (μ); median across folds
KALMAN_Q_BETA     = 1e-7     # process noise on drift  (β)
KALMAN_R          = 1.0

# Z-score
Z_WIN             = 96       # rolling residual std window

# Regime detection (Hurst + Half-life, OR voting from v4)
HURST_WIN         = 240
HL_WIN            = 96
H_GREEN           = 0.45
H_RED             = 0.55
HL_GREEN_MAX      = 24       # bars
HL_RED_MIN        = 72       # bars

# Entry / exit
ENTRY_Z           = 2.0
EXIT_Z            = 0.0      # MR target exit: z >= 0
ADVERSE_N         = 3        # consecutive worsening bars before adverse exit
HOLD_MAX_BARS     = 48       # hard time stop

# Time-decay SL: list of (max_held_bars, sl_drop_in_sigma)
SL_DECAY = [(4, 1.5), (12, 1.0), (999, 0.5)]

# Trend Long gate
TREND_FUNDING_MAX = 5e-4     # block trend-long if funding > 0.05 %


# ────────────────────────────────────────────────────────────────
# 4. SIZING
# Shared-wallet mode: use a FIXED capital allocation rather than
# a % of total equity so other bots on the same account are unaffected.
# ────────────────────────────────────────────────────────────────
KELLY_FRACTION     = 0.50    # half-Kelly
SIZE_CAP           = 2.0     # max size_factor (used to normalise notional)
SIZE_REGIME_GREEN  = 1.0
SIZE_REGIME_YELLOW = 0.70
SIZE_TREND_LONG    = 0.70

# Fixed capital allocated to THIS bot only (independent of total wallet balance)
ALLOCATED_CAPITAL_USD  = Decimal('50')     # $50 USDC ring-fenced for this bot
LEVERAGE               = 1                  # set to 3 for 3× leverage → max notional = $150
MAX_NOTIONAL_USD       = ALLOCATED_CAPITAL_USD * LEVERAGE   # = $150
MIN_TRADE_NOTIONAL_USD = Decimal('20')      # Hyperliquid minimum order notional


# ────────────────────────────────────────────────────────────────
# 5. SAFETY / KILL-SWITCH
# ────────────────────────────────────────────────────────────────
DRY_RUN              = False                # if True, log decisions but skip orders
DAILY_MAX_LOSS_USD   = Decimal('30')        # halt trading if daily PnL < -$30
MAX_FAILED_FETCHES   = 3                    # halt after N consecutive fetch errors


# ────────────────────────────────────────────────────────────────
# 6. PATHS
# ────────────────────────────────────────────────────────────────
STATE_FILE   = os.path.join(os.path.dirname(__file__), 'state.json')
LOG_FILE     = os.path.join(os.path.dirname(__file__), 'live_bot.log')
HISTORY_BARS = 360   # 15 days warmup (Hurst needs 240, plus buffer)


# ────────────────────────────────────────────────────────────────
# 7. EXECUTION
# ────────────────────────────────────────────────────────────────
EXEC_REFRESH_SECONDS  = 3
EXEC_MAX_WAIT_SECONDS = 300       # give up post-only after 5 min, taker-fill remainder
