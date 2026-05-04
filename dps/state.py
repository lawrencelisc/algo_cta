"""
Persistent state for the live trading bot.

State is stored in JSON so the bot survives restarts without losing track of:
  - currently-held position
  - which engine entered it (MR / Trend)
  - entry timestamp / z-score (needed for time-decay SL)
  - last z-score (needed for adverse-flow exit)
  - consecutive worsening counter
  - notional size
"""
import json
import logging
import os
import shutil
from datetime import datetime, timezone


def _empty_state() -> dict:
    return {
        'version':           'v4',
        'position':          0,         # -1 / 0 / +1
        'engine':            None,      # 'MR' / 'Trend' / None
        'entry_ts_ms':       None,      # unix-ms of bar that triggered entry
        'entry_z':           None,
        'entry_price':       None,
        'last_z':            None,
        'consec_worse':      0,
        'size_factor':       0.0,
        'size_qty':          0.0,
        'size_notional_usd': 0.0,
        'updated_ts_ms':     None,
        'history':           [],        # list of {ts, action, ...}
        'daily_pnl_usd':     0.0,
        'daily_anchor_date': None,
    }


def load_state(path: str) -> dict:
    if not os.path.exists(path):
        logging.info(f"No state file at {path}; starting fresh (flat).")
        return _empty_state()
    try:
        with open(path, 'r') as f:
            s = json.load(f)
        for k, v in _empty_state().items():
            s.setdefault(k, v)
        logging.info(
            f"State loaded: position={s['position']}, engine={s['engine']}, "
            f"size_qty={s['size_qty']:.4f}"
        )
        return s
    except Exception as e:
        logging.error(f"Failed to read state ({e}); starting flat for safety.")
        return _empty_state()


def save_state(path: str, state: dict) -> None:
    state['updated_ts_ms'] = int(datetime.now(timezone.utc).timestamp() * 1000)

    # Write atomically: tmp + rename, plus rolling backup
    tmp = path + '.tmp'
    bak = path + '.bak'
    try:
        with open(tmp, 'w') as f:
            json.dump(state, f, indent=2, default=str)
        if os.path.exists(path):
            shutil.copy2(path, bak)
        os.replace(tmp, path)
    except Exception as e:
        logging.error(f"Failed to save state: {e}")


def append_history(state: dict, entry: dict, max_len: int = 200) -> None:
    state.setdefault('history', []).append({
        **entry,
        'ts': int(datetime.now(timezone.utc).timestamp() * 1000),
    })
    state['history'] = state['history'][-max_len:]


def reset_position(state: dict) -> None:
    """Set state back to flat without wiping history / daily_pnl."""
    state.update({
        'position':          0,
        'engine':            None,
        'entry_ts_ms':       None,
        'entry_z':           None,
        'entry_price':       None,
        'last_z':            None,
        'consec_worse':      0,
        'size_factor':       0.0,
        'size_qty':          0.0,
        'size_notional_usd': 0.0,
    })


def maybe_reset_daily_pnl(state: dict) -> None:
    today_utc = datetime.now(timezone.utc).date().isoformat()
    if state.get('daily_anchor_date') != today_utc:
        state['daily_anchor_date'] = today_utc
        state['daily_pnl_usd']     = 0.0
        logging.info(f"Daily PnL reset for {today_utc}")
