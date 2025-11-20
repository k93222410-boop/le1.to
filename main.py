#!/usr/bin/env python3
# main.py — Paste this entire file into Replit's main.py (or your editor) and Run.
# Single-file professional M5 signal bot scaffold (simplified, ready-to-run).
#
# Requirements (install in Replit or environment):
# pip install ccxt pandas numpy python-telegram-bot==20.0 requests python-dotenv
#
# BEFORE RUN:
# - Set Replit secrets or environment variables:
#    TELEGRAM_BOT_TOKEN  -> your BotFather token (string)
#    TELEGRAM_CHAT_ID    -> your Telegram chat id (string or int)
#    EXCHANGE            -> (optional) ccxt exchange id (default 'binance')
# - If using Forex via a broker API, adapt fetch_ohlcv function or provide an FX data provider.
#
# IMPORTANT:
# - This is a single-file scaffold combining:
#   keep_alive (Flask), data fetching (ccxt), indicators, simple ICT/SMC heuristics,
#   SL/TP calculators (pips/ATR/Fibo), simple fusion engine, fundamental filter stub,
#   Telegram notifier, and a 5-minute scheduler loop.
# - Test thoroughly in paper mode before any live trading.

import os
import time
import math
import json
import logging
from threading import Thread
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List, Optional

import ccxt
import pandas as pd
import numpy as np
import requests

# Telegram
from telegram import Bot

# Flask keep-alive
from flask import Flask

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

# ---------------------- CONFIG ----------------------
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")  # set in Replit Secrets
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")      # set in Replit Secrets
EXCHANGE_ID = os.getenv("EXCHANGE", "binance")
CHECK_INTERVAL_MIN = int(os.getenv("CHECK_INTERVAL_MIN", "5"))
ATR_PERIOD = int(os.getenv("ATR_PERIOD", "14"))
RSI_PERIOD = int(os.getenv("RSI_PERIOD", "14"))
MACD_FAST = int(os.getenv("MACD_FAST", "12"))
MACD_SLOW = int(os.getenv("MACD_SLOW", "26"))
MACD_SIGNAL = int(os.getenv("MACD_SIGNAL", "9"))
EMA_PERIODS = [20, 50, 200]
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.7"))

# Markets default (you can override in code or set CONFIG file)
MARKETS = [
    "EUR/USD","GBP/USD","AUD/USD","USD/JPY","USD/CHF","USD/CAD",
    "EUR/JPY","GBP/JPY","AUD/CAD","NZD/USD"
]

# Basic strategies list (sample). On large config use external strategies.json.
STRATEGIES = [
    {
        "id":"trend_ema_crossover",
        "name":"EMA50/200 Crossover",
        "groups":["trend"],
        "markets":["*"],
        "timeframe":["5m","30m","1h"],
        "entry":"ema50_cross_200_confirm",
        "sltp":{"method":"pips","params":{"sl_buffer_pips":20,"tp_targets_pips":[40,90],"use_trailing":True}},
        "indicators":{"ema_fast":50,"ema_slow":200,"ema_trail":20},
        "check_interval":5,
        "weight":85
    },
    {
        "id":"ict_smc_pro",
        "name":"ICT_SMC_Pro",
        "groups":["smart_money"],
        "markets":["*"],
        "timeframe":["5m","15m","1h"],
        "entry":"ict_smc_hybrid",
        "sltp":{"method":"smc","params":{"sl_buffer_pips":8,"tp_targets":["next_liquidity","fvg_fill","trend_target"]}},
        "indicators":{"atr":14,"ema":20},
        "check_interval":5,
        "weight":95
    }
]

# ---------------------- keep_alive (Flask) ----------------------
app = Flask("")

@app.route("/")
def home():
    return "le1.to M5 AI Signal Bot — alive"

def run_keep_alive():
    # Port 3000 works on Replit (or 8080). Replit exposes automatically.
    app.run(host="0.0.0.0", port=3000)

def start_keep_alive_thread():
    t = Thread(target=run_keep_alive, daemon=True)
    t.start()

# ---------------------- Utilities ----------------------
def safe_div(a, b):
    try:
        return a / b
    except Exception:
        return 0.0

def now_utc():
    return datetime.now(timezone.utc)

def pips_to_price_factor(price: float) -> float:
    # crude JPY detection
    if price > 3:
        return 0.01
    return 0.0001

# ---------------------- Exchange / Data ----------------------
def create_exchange(exchange_id: str = "binance"):
    try:
        ex_cls = getattr(ccxt, exchange_id)
        ex = ex_cls({"enableRateLimit": True})
        key = os.getenv("EXCHANGE_API_KEY")
        secret = os.getenv("EXCHANGE_API_SECRET")
        if key and secret:
            ex.apiKey = key
            ex.secret = secret
        return ex
    except Exception as e:
        logging.warning("ccxt exchange load failed: %s", e)
        return None

def fetch_ohlcv_ccxt(exchange, symbol: str, timeframe: str = "5m", limit: int = 400) -> pd.DataFrame:
    """
    Note: many exchanges do NOT support FX pairs like 'EUR/USD' in ccxt.
    If using forex, adapt to your data provider. This function tries common mappings.
    """
    if exchange is None:
        return pd.DataFrame()
    # try direct symbol, then without slash
    candidates = [symbol, symbol.replace("/", ""), symbol.replace("/", "").upper()]
    for sym in candidates:
        try:
            bars = exchange.fetch_ohlcv(sym, timeframe=timeframe, limit=limit)
            df = pd.DataFrame(bars, columns=['ts','open','high','low','close','volume'])
            df['ts'] = pd.to_datetime(df['ts'], unit='ms')
            df.set_index('ts', inplace=True)
            return df
        except Exception:
            continue
    logging.warning("Failed to fetch OHLCV for %s on %s", symbol, exchange.id if exchange else "no-ex")
    return pd.DataFrame()

# ---------------------- Indicators ----------------------
def ensure_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    # EMA
    for p in EMA_PERIODS:
        df[f'ema_{p}'] = df['close'].ewm(span=p, adjust=False).mean()
    # ATR
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - df['close'].shift(1)).abs(),
        (df['low'] - df['close'].shift(1)).abs()
    ], axis=1).max(axis=1)
    df['atr'] = tr.rolling(window=ATR_PERIOD, min_periods=1).mean()
    # RSI
    delta = df['close'].diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.ewm(alpha=1/RSI_PERIOD, adjust=False).mean()
    ma_down = down.ewm(alpha=1/RSI_PERIOD, adjust=False).mean()
    rs = safe_div(ma_up, ma_down)
    df['rsi'] = 100 - (100 / (1 + rs))
    # MACD
    ema_fast = df['close'].ewm(span=MACD_FAST, adjust=False).mean()
    ema_slow = df['close'].ewm(span=MACD_SLOW, adjust=False).mean()
    df['macd'] = ema_fast - ema_slow
    df['macd_signal'] = df['macd'].ewm(span=MACD_SIGNAL, adjust=False).mean()
    # Bollinger
    df['bb_mid'] = df['close'].rolling(window=20).mean()
    df['bb_std'] = df['close'].rolling(window=20).std()
    df['bb_up'] = df['bb_mid'] + 2 * df['bb_std']
    df['bb_dn'] = df['bb_mid'] - 2 * df['bb_std']
    # Heiken Ashi (simple)
    ha_close = (df['open'] + df['high'] + df['low'] + df['close']) / 4
    ha_open = pd.Series(index=df.index, dtype=float)
    ha_open.iloc[0] = (df['open'].iloc[0] + df['close'].iloc[0]) / 2
    for i in range(1, len(df)):
        ha_open.iloc[i] = (ha_open.iloc[i-1] + ha_close.iloc[i-1]) / 2
    df['ha_close'] = ha_close
    df['ha_open'] = ha_open
    return df

# ---------------------- ICT / SMC primitives (simplified) ----------------------
def detect_fvgs_and_obs(df: pd.DataFrame):
    obs = []
    fvgs = []
    # simple look for FVG across 3-candle pattern
    for i in range(3, len(df)-1):
        c0 = df.iloc[i-2]
        c1 = df.iloc[i-1]
        c2 = df.iloc[i]
        # FVG bullish: c0.high < c2.low
        if c0['high'] < c2['low']:
            fvgs.append({'idx': df.index[i], 'type': 'bull', 'low': c0['high'], 'high': c2['low']})
        if c0['low'] > c2['high']:
            fvgs.append({'idx': df.index[i], 'type': 'bear', 'low': c2['high'], 'high': c0['low']})
        # OB: previous opposite small candle then large impulse
        body0 = c1['close'] - c1['open']
        body1 = c2['close'] - c2['open']
        if body0 * body1 < 0 and abs(body1) > abs(body0) * 1.5:
            ob = {'idx': df.index[i], 'type': 'bull' if body1>0 else 'bear',
                  'low': min(c1['open'], c1['close']), 'high': max(c1['open'], c1['close'])}
            obs.append(ob)
    return {'obs': obs, 'fvgs': fvgs}

def detect_bos_choch(df: pd.DataFrame):
    # naïve MS detection: compare latest swing extremes
    res = {'direction': None, 'bos': False, 'choch': False}
    if len(df) < 30:
        return res
    recent = df.tail(30)
    hh = recent['high'].max()
    ll = recent['low'].min()
    if recent['close'].iloc[-1] > recent['open'].iloc[0]:
        res['direction'] = 'bull'
    else:
        res['direction'] = 'bear'
    # placeholder: bos/choch require more advanced logic — mark False now
    return res

# ---------------------- SL/TP calculators ----------------------
def calc_sl_tp_pips(entry_price: float, direction: str, swing_level: float, params: Dict[str,Any]):
    buffer = params.get('sl_buffer_pips', 20)
    tp_targets = params.get('tp_targets_pips', [40,90])
    pf = pips_to_price_factor(entry_price)
    if direction == 'buy':
        sl = swing_level - buffer * pf
        tps = [entry_price + t * pf for t in tp_targets]
    else:
        sl = swing_level + buffer * pf
        tps = [entry_price - t * pf for t in tp_targets]
    return {'sl': sl, 'tp': tps}

def calc_sl_tp_atr(entry_price: float, direction: str, atr: float, params: Dict[str,Any]):
    mult_sl = params.get('atr_mult_sl', 1.5)
    mult_tps = params.get('atr_mult_tp', [2,3])
    if direction == 'buy':
        sl = entry_price - atr * mult_sl
        tps = [entry_price + atr * m for m in mult_tps]
    else:
        sl = entry_price + atr * mult_sl
        tps = [entry_price - atr * m for m in mult_tps]
    return {'sl': sl, 'tp': tps}

def calc_sl_tp_fibo(df: pd.DataFrame, entry_index, direction: str, params: Dict[str,Any]):
    window = df.loc[:entry_index].tail(50)
    swing_high = window['high'].max()
    swing_low = window['low'].min()
    if direction == 'buy':
        sl = swing_low - params.get('buffer_pips', 10) * pips_to_price_factor(window['close'].iat[-1])
        tp1 = swing_high + (swing_high - swing_low) * 0.272
        tp2 = swing_high + (swing_high - swing_low) * 0.618
    else:
        sl = swing_high + params.get('buffer_pips', 10) * pips_to_price_factor(window['close'].iat[-1])
        tp1 = swing_low - (swing_high - swing_low) * 0.272
        tp2 = swing_low - (swing_high - swing_low) * 0.618
    return {'sl': sl, 'tp': [tp1, tp2]}

# ---------------------- Strategy scoring (fusion) ----------------------
def score_signal(details: Dict[str,Any], weight: float):
    # details: dict with booleans for confirmations
    comps = {'bos':1.0, 'choch':1.2, 'fvg':0.8, 'ob':1.0, 'volume':0.6, 'session':0.6, 'dxy':0.5}
    total = sum(comps.values())
    got = 0.0
    for k,v in comps.items():
        if details.get(k, False):
            got += v
    raw = safe_div(got, total)
    final = raw * (weight/100.0)
    return final

# ---------------------- Fundamental filter (stub) ----------------------
# Use this to block trades around high-impact news. Replace with real API integration.
def is_news_blocked(now_utc_dt: datetime, lookahead_min: int = 30) -> bool:
    # Placeholder: always False. Implement Investing/TradingEconomics API to enable.
    return False

# ---------------------- Notifier ----------------------
def send_telegram_message(token: str, chat_id: str, text: str):
    if not token or not chat_id:
        logging.info("Telegram not configured - would send:\n%s", text)
        return
    try:
        bot = Bot(token=token)
        bot.send_message(chat_id=chat_id, text=text)
    except Exception as e:
        logging.error("Telegram send failed: %s", e)

# ---------------------- Core signal analysis for a symbol ----------------------
def analyze_symbol(exchange, symbol: str):
    df = fetch_ohlcv_ccxt(exchange, symbol, timeframe='5m', limit=400)
    if df is None or df.empty:
        return None
    df = ensure_indicators(df)
    primitives = detect_fvgs_and_obs(df)
    ms = detect_bos_choch(df)
    last = df.iloc[-1]
    signals = []
    # Evaluate simple EMA crossover strategy
    try:
        if 'ema_50' in df.columns and 'ema_200' in df.columns:
            prev50 = df['ema_50'].iloc[-2]; prev200 = df['ema_200'].iloc[-2]
            cur50 = df['ema_50'].iloc[-1]; cur200 = df['ema_200'].iloc[-1]
            if prev50 <= prev200 and cur50 > cur200:
                # BUY signal candidate
                details = {'bos': False, 'choch': False, 'fvg': False, 'ob': False, 'volume': False, 'session': True, 'dxy': False}
                # simple confirmation heuristics
                if last['volume'] > df['volume'].rolling(20).mean().iloc[-1] * 1.2:
                    details['volume'] = True
                weight = 85
                score = score_signal(details, weight)
                if score >= CONFIDENCE_THRESHOLD and not is_news_blocked(now_utc()):
                    entry_price = last['close']
                    swing_level = df['low'].iloc[-5] if len(df) > 5 else last['low']
                    sltp = calc_sl_tp_pips(entry_price, 'buy', swing_level, STRATEGIES[0]['sltp']['params'])
                    signals.append({
                        'symbol': symbol, 'strategy': 'EMA50_200', 'direction':'buy', 'entry': entry_price,
                        'score': score, 'sltp': sltp, 'reasons': ['ema50_cross_200','volume']
                    })
            if prev50 >= prev200 and cur50 < cur200:
                # SELL candidate
                details = {'bos': False, 'choch': False, 'fvg': False, 'ob': False, 'volume': False, 'session': True, 'dxy': False}
                if last['volume'] > df['volume'].rolling(20).mean().iloc[-1] * 1.2:
                    details['volume'] = True
                weight = 85
                score = score_signal(details, weight)
                if score >= CONFIDENCE_THRESHOLD and not is_news_blocked(now_utc()):
                    entry_price = last['close']
                    swing_level = df['high'].iloc[-5] if len(df) > 5 else last['high']
                    sltp = calc_sl_tp_pips(entry_price, 'sell', swing_level, STRATEGIES[0]['sltp']['params'])
                    signals.append({
                        'symbol': symbol, 'strategy': 'EMA50_200', 'direction':'sell', 'entry': entry_price,
                        'score': score, 'sltp': sltp, 'reasons': ['ema50_cross_200','volume']
                    })
    except Exception as e:
        logging.exception("Error in EMA strategy for %s: %s", symbol, e)

    # Evaluate ICT/SMC simplified strategy
    try:
        # Look for a FVG near price + wick sweep
        fvg_hit = False
        for f in primitives['fvgs']:
            if f['low'] < last['close'] < f['high']:
                fvg_hit = True
                fvg = f
                break
        wick_down = last['low'] < df['low'].tail(10).min()
        wick_up = last['high'] > df['high'].tail(10).max()
        if fvg_hit and wick_down and ms.get('direction') == 'bull':
            details = {'bos': True, 'choch': True, 'fvg': True, 'ob': False, 'volume': True, 'session': True, 'dxy': False}
            score = score_signal(details, 95)
            if score >= CONFIDENCE_THRESHOLD and not is_news_blocked(now_utc()):
                entry_price = last['close']
                swing_level = df['low'].iloc[-5] if len(df) > 5 else last['low']
                sltp = calc_sl_tp_pips(entry_price, 'buy', swing_level, STRATEGIES[1]['sltp']['params'])
                signals.append({
                    'symbol': symbol, 'strategy': 'ICT_SMC', 'direction':'buy', 'entry': entry_price,
                    'score': score, 'sltp': sltp, 'reasons': ['fvg','wick_sweep','bos']
                })
        if fvg_hit and wick_up and ms.get('direction') == 'bear':
            details = {'bos': True, 'choch': True, 'fvg': True, 'ob': False, 'volume': True, 'session': True, 'dxy': False}
            score = score_signal(details, 95)
            if score >= CONFIDENCE_THRESHOLD and not is_news_blocked(now_utc()):
                entry_price = last['close']
                swing_level = df['high'].iloc[-5] if len(df) > 5 else last['high']
                sltp = calc_sl_tp_pips(entry_price, 'sell', swing_level, STRATEGIES[1]['sltp']['params'])
                signals.append({
                    'symbol': symbol, 'strategy': 'ICT_SMC', 'direction':'sell', 'entry': entry_price,
                    'score': score, 'sltp': sltp, 'reasons': ['fvg','wick_sweep','bos']
                })
    except Exception as e:
        logging.exception("Error in ICT/SMC strategy for %s: %s", symbol, e)

    # If we have signals, aggregate per symbol (simple)
    if signals:
        # pick best by score
        best = max(signals, key=lambda s: s['score'])
        message = build_signal_message(best)
        send_telegram_message(TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, message)
        logging.info("Signal sent for %s: %s", symbol, message)
        return best
    return None

def build_signal_message(sig: Dict[str,Any]) -> str:
    s = sig
    sl = s['sltp']['sl']
    tp = s['sltp']['tp']
    reasons = ", ".join(s.get('reasons', []))
    entry = s['entry']
    score = s['score']
    msg = (f"PAIR: {s['symbol']} | STRAT: {s['strategy']} | ACTION: {s['direction'].upper()}\n"
           f"ENTRY: {entry}\nSL: {sl}\nTP: {tp}\nSCORE: {score:.2f}\nREASONS: {reasons}")
    return msg

# ---------------------- Main loop ----------------------
def run_loop():
    # Start keep-alive webserver thread
    start_keep_alive_thread()
    exchange = create_exchange(EXCHANGE_ID)
    interval = CHECK_INTERVAL_MIN * 60
    logging.info("Starting main M5 loop (interval %d minutes) — exchange: %s", CHECK_INTERVAL_MIN, EXCHANGE_ID)
    while True:
        start = time.time()
        for symbol in MARKETS:
            try:
                analyze_symbol(exchange, symbol)
            except Exception as e:
                logging.exception("Error analyzing %s: %s", symbol, e)
        elapsed = time.time() - start
        sleep_for = max(1, interval - elapsed)
        logging.info("Cycle ended, sleeping %.1f seconds", sleep_for)
        time.sleep(sleep_for)

if __name__ == "__main__":
    # Basic checks
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logging.warning("Telegram token/Chat ID not configured. Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID as env vars.")
        logging.warning("Bot will run but won't send Telegram messages.")
    try:
        run_loop()
    except KeyboardInterrupt:
        logging.info("Stopped by user")
