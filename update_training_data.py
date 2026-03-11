#!/usr/bin/env python
"""
Update Training Data from MetaTrader 5
=======================================
Fetches the latest XAUUSD 15-minute bars from MT5 and updates the CSV file.
"""

import sys
from pathlib import Path
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from trading_bot.mt5_connector import MT5Connection
import MetaTrader5 as mt5

# Configuration
SYMBOL = "XAUUSD"
TIMEFRAME = mt5.TIMEFRAME_M15
BARS_TO_FETCH = 50000  # Fetch up to 50,000 bars (approx. 1.5 years of 15-min data)
OUTPUT_CSV = "XAUUSD_15M.csv"

def main():
    print("\n📥 Updating training data from MetaTrader 5...")
    
    # Initialize MT5 connection
    mt5_conn = MT5Connection()
    if not mt5_conn.connect():
        print("❌ Failed to connect to MetaTrader 5. Make sure MT5 is running.")
        return
    
    # Initialize symbol
    if not mt5_conn.initialize_symbol(SYMBOL):
        print(f"❌ Failed to initialize symbol {SYMBOL}")
        mt5_conn.disconnect()
        return
    
    # Fetch historical data
    print(f"🔄 Fetching up to {BARS_TO_FETCH} bars of {SYMBOL} 15-minute data...")
    df = mt5_conn.get_historical_data(SYMBOL, TIMEFRAME, bars=BARS_TO_FETCH)
    
    if df is None or len(df) == 0:
        print("❌ No data received.")
        mt5_conn.disconnect()
        return
    
    print(f"✅ Received {len(df)} bars.")
    print(f"   Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    
    # Save to CSV
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"💾 Data saved to {OUTPUT_CSV}")
    
    mt5_conn.disconnect()
    print("🔌 Disconnected from MT5.\n")

if __name__ == "__main__":
    main()