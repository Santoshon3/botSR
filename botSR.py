"""
1-minute Binary Signal Bot (Supertrend + EMA + RSI)

- Fetches 1m klines for configured symbols from Binance (spot) using python-binance
- Calculates Supertrend, EMA(9), EMA(21), RSI(14)
- Triggers signal on *new* 1m candle
- Sends Telegram alert for UP / DOWN signals
- No real-money order placement included. There's a placeholder for placing orders

Requirements:
  pip install python-binance pandas numpy requests

Usage:
  - Put your BINANCE_API_KEY, BINANCE_API_SECRET, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
  - Configure SYMBOLS list
  - Run: python 1m_supertrend_ema_rsi_binary_bot.py

NOTE: This script is for educational/demo purposes. Test thoroughly in paper/simulated environment before using real funds.
"""

import time
import math
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
from binance.client import Client

# ------------------ CONFIG ------------------
TELEGRAM_BOT_TOKEN = "7631070661:AAGmQLtV8DZIq2wUQPAaAvp_YLODwjQqgR4"
TELEGRAM_CHAT_ID  = "5542748243"
BINANCE_API_KEY = "YUopaCln86j3URQIqUjJVV6aorWSzorEBh74oxCEme73XnUICwDW4uFnnUMw6rS3"
BINANCE_API_SECRET = "9RYJwnj91GGb1ncojA0BnxEwPky65hBNNG2rWajjXEmuf3j4GO3PrFJZiUQjNR5D"
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]  # list of symbols to monitor
INTERVAL = Client.KLINE_INTERVAL_1MINUTE
LIMIT = 500  # number of candles to fetch for indicator calculation

# Indicator parameters
EMA_FAST = 9
EMA_SLOW = 21
RSI_PERIOD = 14
SUPERTREND_ATR_PERIOD = 10
SUPERTREND_MULTIPLIER = 3.0

# Behavioral configs
SEND_TELEGRAM = True
SIMULATE_ONLY = True  # if False, implement actual order placement in place_order()
VERBOSE = True

# ------------------ SETUP ------------------
client = Client(api_key=BINANCE_API_KEY, api_secret=BINANCE_API_SECRET)

# ------------------ UTILITIES ------------------
def send_telegram(text: str):
    if not SEND_TELEGRAM:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"}
    try:
        r = requests.post(url, json=payload, timeout=10)
        if VERBOSE:
            print(f"Telegram status: {r.status_code}")
    except Exception as e:
        print("Telegram send failed:", e)

# ------------------ INDICATORS ------------------

def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()


def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -1 * delta.clip(upper=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def atr(df, period=14):
    high = df['high']
    low = df['low']
    close = df['close']
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    return atr


def supertrend(df, period=10, multiplier=3):
    """
    Returns a DataFrame column 'supertrend' containing the supertrend value and
    'st_dir' for direction: 1 for uptrend, -1 for downtrend
    """
    m = df.copy()
    atr_vals = atr(m, period)
    hl2 = (m['high'] + m['low']) / 2
    final_upperband = hl2 + (multiplier * atr_vals)
    final_lowerband = hl2 - (multiplier * atr_vals)

    supertrend = [np.nan] * len(m)
    direction = [0] * len(m)

    for i in range(len(m)):
        if i == 0:
            supertrend[i] = np.nan
            direction[i] = 0
            continue
        if i == 1:
            final_upperband.iat[i] = final_upperband.iat[i]
            final_lowerband.iat[i] = final_lowerband.iat[i]
        # Use previous values to compute final bands
        if i > 1:
            if (final_upperband.iat[i] < final_upperband.iat[i-1]) or (m['close'].iat[i-1] > final_upperband.iat[i-1]):
                final_upperband.iat[i] = final_upperband.iat[i]
            else:
                final_upperband.iat[i] = final_upperband.iat[i-1]

            if (final_lowerband.iat[i] > final_lowerband.iat[i-1]) or (m['close'].iat[i-1] < final_lowerband.iat[i-1]):
                final_lowerband.iat[i] = final_lowerband.iat[i]
            else:
                final_lowerband.iat[i] = final_lowerband.iat[i-1]

        # initialize
        if math.isnan(supertrend[i-1]) and not math.isnan(final_upperband.iat[i]):
            supertrend[i] = final_upperband.iat[i]
            direction[i] = -1 if m['close'].iat[i] < supertrend[i] else 1
            continue

        # if previous supertrend was upper band
        if direction[i-1] == -1:
            if m['close'].iat[i] <= final_upperband.iat[i]:
                supertrend[i] = final_upperband.iat[i]
                direction[i] = -1
            else:
                supertrend[i] = final_lowerband.iat[i]
                direction[i] = 1
        else:
            if m['close'].iat[i] >= final_lowerband.iat[i]:
                supertrend[i] = final_lowerband.iat[i]
                direction[i] = 1
            else:
                supertrend[i] = final_upperband.iat[i]
                direction[i] = -1

    m['supertrend'] = supertrend
    m['st_dir'] = direction
    return m['supertrend'], m['st_dir']

# ------------------ SIGNAL RULES ------------------

def decide_signal(df):
    """Return 'UP', 'DOWN', or None with explanation."""
    close = df['close']
    ema_fast = ema(close, EMA_FAST)
    ema_slow = ema(close, EMA_SLOW)
    rsi_vals = rsi(close, RSI_PERIOD)
    st_vals, st_dir = supertrend(df, SUPERTREND_ATR_PERIOD, SUPERTREND_MULTIPLIER)

    latest = df.iloc[-1]
    prev = df.iloc[-2]

    ef = ema_fast.iloc[-1]
    es = ema_slow.iloc[-1]
    r = rsi_vals.iloc[-1]
    st_direction = st_dir.iloc[-1]

    reasons = []

    # Basic conditions
    if st_direction == 1 and ef > es and r > 35 and r < 75:
        reasons.append(f"Supertrend UP (st_dir=1), EMA{EMA_FAST}({ef:.0f}) > EMA{EMA_SLOW}({es:.0f}), RSI={r:.1f}")
        return 'UP', '; '.join(reasons)
    if st_direction == -1 and ef < es and r > 25 and r < 65:
        reasons.append(f"Supertrend DOWN (st_dir=-1), EMA{EMA_FAST}({ef:.0f}) < EMA{EMA_SLOW}({es:.0f}), RSI={r:.1f}")
        return 'DOWN', '; '.join(reasons)

    return None, "No confluence"

# ------------------ PLACEHOLDER ORDER ------------------

def place_order(symbol, direction):
    """
    Placeholder: Integrate with your binary options broker's API here.
    For many binary brokers you'll need to use their proprietary API. This function
    is intentionally left as a stub to avoid accidental live trading.
    """
    if SIMULATE_ONLY:
        print(f"[SIMULATION] Would place {direction} binary trade on {symbol}")
        return True
    # Example: implement broker API call here
    # return broker.place_binary_order(symbol=symbol, direction=direction, duration=1)
    return False

# ------------------ MAIN LOOP ------------------

def fetch_klines(symbol, interval, limit=500):
    # returns DataFrame with columns: open_time, open, high, low, close, volume, close_time
    klines = client.get_klines(symbol=symbol, interval=interval, limit=limit)
    df = pd.DataFrame(klines, columns=[
        'open_time', 'open', 'high', 'low', 'close', 'volume', 'close_time', 'qav', 'num_trades', 'taker_base', 'taker_quote', 'ignore'
    ])
    df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
    df['close_time'] = pd.to_datetime(df['close_time'], unit='ms')
    numeric_cols = ['open', 'high', 'low', 'close', 'volume']
    df[numeric_cols] = df[numeric_cols].astype(float)
    return df


def run():
    print("Starting 1m Supertrend+EMA+RSI bot")
    last_open_time = {s: None for s in SYMBOLS}

    while True:
        try:
            for symbol in SYMBOLS:
                df = fetch_klines(symbol, INTERVAL, LIMIT)
                # we act only when a new candle *closes* (conservative) or when a new candle *starts* (aggressive)
                # Here we trigger on new candle open (so one minute into new candle we compute using closed candle data)
                current_open = df['open_time'].iat[-1]

                if last_open_time[symbol] is None:
                    last_open_time[symbol] = current_open
                    if VERBOSE:
                        print(f"[{symbol}] initialized, latest candle open: {current_open}")
                    continue

                if current_open != last_open_time[symbol]:
                    # New candle detected
                    last_open_time[symbol] = current_open
                    signal, reason = decide_signal(df)
                    timestamp = datetime.now(timezone.utc).astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')
                    price = df['close'].iat[-2]  # price of the candle that just closed

                    if signal:
                        text = f"<b>{signal} SIGNAL</b>\nSymbol: {symbol}\nTime: {timestamp}\nPrice: {price}\nReason: {reason}"
                        print(text)
                        send_telegram(text)
                        placed = place_order(symbol, signal)
                        if VERBOSE:
                            print(f"Order placed: {placed}")
                    else:
                        if VERBOSE:
                            print(f"[{symbol}] {timestamp} - No signal ({reason})")

                #else:
                    #if VERBOSE:
                        #print(f"[{symbol}] no new candle yet ({current_open})")
                # small sleep to avoid being rate-limited per symbol
                time.sleep(0.5)

        except Exception as e:
            print("Error in main loop:", e)
            time.sleep(5)


if __name__ == '__main__':
    run()
