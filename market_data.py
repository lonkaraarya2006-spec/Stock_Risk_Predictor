# -*- coding: utf-8 -*-
"""
Live (with offline-safe fallback) Nifty 50 market data.

Design:
- One batched yfinance download for all 50 tickers' ~1y daily history
  (fast: a single HTTP round trip rather than 50).
- From that price history we compute the exact 8 features the stock
  risk model (stock_model.pkl + stock_scaler.pkl) was trained on:
  Daily_Return, Volatility_20D, Beta, PE_Ratio, Dividend_Yield,
  Market_Cap, MA_50, MA_200.
- Beta / PE / Dividend Yield use the static baseline table in
  nifty50_data.py (fundamentals don't move day to day the way price
  does). Market cap = live price * approx shares outstanding, so it
  still moves with the market.
- Results are cached in memory for CACHE_TTL seconds so the dashboard
  and search pages stay fast.
- If yfinance can't reach the network (offline dev environment, no
  internet, Yahoo rate limit, etc.) we transparently fall back to a
  deterministic simulated price series per symbol, seeded off the
  symbol name, so every page still renders real-looking numbers
  instead of crashing. `data_source` on the returned dict tells you
  which path was used.
"""

import time
import hashlib
import random
from datetime import datetime

import numpy as np
import pandas as pd

from nifty50_data import NIFTY50, SYMBOL_MAP, yf_symbol

CACHE_TTL = 15 * 60  # 15 minutes
_cache = {"timestamp": 0, "data": None, "source": None}


def _simulate_history(symbol: str, days: int = 260) -> pd.Series:
    """Deterministic synthetic daily close price series, used only when
    live data can't be fetched, so the demo still has believable numbers."""
    seed = int(hashlib.sha256(symbol.encode()).hexdigest(), 16) % (2**32)
    rng = random.Random(seed)
    base_price = 200 + (seed % 4000)
    drift = rng.uniform(-0.0003, 0.0007)
    vol = rng.uniform(0.008, 0.03)

    prices = [base_price]
    for _ in range(days - 1):
        shock = rng.gauss(drift, vol)
        prices.append(max(1.0, prices[-1] * (1 + shock)))

    # Build the index with a small overshoot then trim to the exact length:
    # bdate_range(periods=...) has proven inconsistent (off-by-one) across
    # pandas versions, so we don't rely on it returning exactly `periods` rows.
    idx = pd.bdate_range(end=pd.Timestamp.today(), periods=len(prices) + 5)[-len(prices):]
    return pd.Series(prices, index=idx)


def _fetch_live_history(symbols):
    """Try a single batched yfinance call for all symbols. Returns a dict
    of {symbol: close_price_series} or raises on failure."""
    import yfinance as yf

    tickers = [yf_symbol(s) for s in symbols]
    raw = yf.download(
        tickers=tickers,
        period="1y",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned no data")

    out = {}
    for sym, yf_sym in zip(symbols, tickers):
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                series = raw[yf_sym]["Close"].dropna()
            else:
                series = raw["Close"].dropna()
            if len(series) < 30:
                continue
            out[sym] = series
        except Exception:
            continue

    if not out:
        raise RuntimeError("yfinance returned no usable series")
    return out


def _features_from_series(symbol: str, series: pd.Series) -> dict:
    base = SYMBOL_MAP[symbol]
    returns = series.pct_change().dropna()

    daily_return = float(returns.iloc[-1]) * 100 if len(returns) else 0.0
    volatility_20d = float(returns.tail(20).std()) * 100 if len(returns) >= 5 else 1.0
    ma_50 = float(series.tail(50).mean())
    ma_200 = float(series.tail(200).mean()) if len(series) >= 30 else float(series.mean())
    last_price = float(series.iloc[-1])
    prev_price = float(series.iloc[-2]) if len(series) >= 2 else last_price
    market_cap = last_price * base["shares_cr"] * 1e7  # shares_cr is in crores

    return {
        "symbol": symbol,
        "name": base["name"],
        "sector": base["sector"],
        "price": round(last_price, 2),
        "prev_close": round(prev_price, 2),
        "change_pct": round(daily_return, 2),
        "Daily_Return": daily_return,
        "Volatility_20D": volatility_20d,
        "Beta": base["beta"],
        "PE_Ratio": base["pe"],
        "Dividend_Yield": base["div_yield"],
        "Market_Cap": market_cap,
        "MA_50": ma_50,
        "MA_200": ma_200,
    }


def get_market_snapshot(force_refresh: bool = False):
    """Returns {'source': 'live'|'simulated', 'as_of': iso_str, 'stocks': [...]}
    Cached for CACHE_TTL seconds."""
    now = time.time()
    if not force_refresh and _cache["data"] is not None and (now - _cache["timestamp"]) < CACHE_TTL:
        return {"source": _cache["source"], "as_of": _cache["as_of"], "stocks": _cache["data"]}

    symbols = [row["symbol"] for row in NIFTY50]
    source = "live"
    try:
        histories = _fetch_live_history(symbols)
        missing = [s for s in symbols if s not in histories]
        if missing:
            for s in missing:
                histories[s] = _simulate_history(s)
            source = "partial"
    except Exception:
        histories = {s: _simulate_history(s) for s in symbols}
        source = "simulated"

    stocks = [_features_from_series(sym, hist) for sym, hist in histories.items()]

    _cache["timestamp"] = now
    _cache["data"] = stocks
    _cache["source"] = source
    _cache["as_of"] = datetime.now().strftime("%d %b %Y, %I:%M %p")

    return {"source": source, "as_of": _cache["as_of"], "stocks": stocks}


def get_stock(symbol: str):
    snap = get_market_snapshot()
    symbol = symbol.upper().strip()
    for s in snap["stocks"]:
        if s["symbol"] == symbol:
            return s, snap["source"], snap["as_of"]
    return None, snap["source"], snap["as_of"]


def all_symbols():
    return [(row["symbol"], row["name"], row["sector"]) for row in NIFTY50]
