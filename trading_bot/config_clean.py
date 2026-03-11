"""
CLEAN TRADING BOT CONFIGURATION
"""
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"

MODEL_CONFIG = {
    'checkpoint_path': 'artifacts/checkpoints/tft_XAUUSD_15m_128x3_final.ckpt',
    'lookback_bars': 128,
    'horizon_bars': 3,
    'fetch_bars': 200,
    'min_bars_required': 128,
}

STRATEGY_CONFIG = {
    'min_confidence': 0.50,
    'min_move_pct': 0.15,
    'enable_trailing_stop': True,
    'trailing_distance_pips': 50,
    'partial_close_pct': 0.5,
    'use_time_filter': False,
    'allowed_hours': list(range(0, 24)),
}

RISK_CONFIG = {
    'max_daily_loss_pct': 4.0,
    'risk_low_confidence': 0.5,
    'risk_medium_confidence': 1.0,
    'risk_high_confidence': 2.0,
    'max_lot_size': 2.0,
    'max_open_positions': 2,
    'max_spread_pips': 25,
    'rr_low_confidence': 0.5,
    'rr_medium_confidence': 1.0,
    'rr_high_confidence': 2.0,
    'max_consecutive_losses': 2,
    'consecutive_loss_reduction': 0.5,
}

MT5_CONFIG = {
    'login': 52587216,
    'password': 'YOUR_PASSWORD',
    'server': 'ICMarketsSC-Demo',
}

BOT_CONFIG = {
    'symbol': 'XAUUSD',
    'timeframe': '15m',
    'update_interval': 30,
    'test_mode': False,
}