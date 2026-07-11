# InvestWise — AI Investment Assistant

An end-to-end Flask app that profiles an investor with a Random Forest
model, scores Nifty 50 stocks' risk with a second Random Forest model
fed by live yfinance data, and matches the two.

## What's inside

- **Model 1 — Investor Type** (`investor_model.pkl` + `label_encoders.pkl`):
  trained on `investor_dataset.csv`, predicts Conservative / Moderate /
  Aggressive from 15 onboarding answers. Training script in
  `training/01_investor_model.py`.
- **Model 2 — Stock Risk** (`stock_model.pkl` + `stock_scaler.pkl`):
  predicts Low / Medium / High risk from 8 market features (daily
  return, 20-day volatility, beta, PE, dividend yield, market cap,
  50/200-day moving averages). Training script in
  `training/02_stock_model.py`. Note: the original Nifty 50 training
  CSVs weren't included in the upload, only the already-trained
  `.pkl` files — those are used as-is.
- **`market_data.py`**: pulls live Nifty 50 prices via yfinance in one
  batched call, computes the 8 features above, and caches the result
  for 15 minutes. If yfinance can't reach the network (offline, rate
  limited, etc.) it transparently falls back to a deterministic
  simulated price series per stock, so the app never crashes — the UI
  shows an "Offline demo data" badge whenever this happens.
- **`ml_utils.py`**: loads both models once and defines the
  investor-type ↔ stock-risk compatibility scoring used on the Search
  and Explore pages.
- **`database.py`**: SQLite (`app_data.db`, created automatically) for
  user accounts, onboarding profiles, and a per-user watchlist.
- **`apps.py`**: the Flask app tying it all together — signup/login,
  the 10-step onboarding wizard, dashboard, explore, learn, search,
  and small JSON APIs.

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python apps.py
```

Visit `http://127.0.0.1:5000`.

## Flow

1. **Sign up / log in** — plain email + password, hashed with
   Werkzeug, session-based.
2. **Onboarding quiz** — 10 short steps (progress bar, no page
   reloads) covering the 15 fields the investor model needs. On
   submit, the model predicts your investor type and it's saved to
   your profile.
3. **Dashboard** — your investor type, best-matching stocks right
   now, today's market movers, and your watchlist.
4. **Explore** — every Nifty 50 stock, filterable by AI risk category
   and sector, ranked by fit for your investor type.
5. **Search** — look up a stock by name or symbol and see its live
   price, AI-predicted risk category, and a compatibility score
   (0–100) against your investor type, shown as a gauge.
6. **Learn** — short articles on risk, diversification, SIPs, and
   compounding.

## Notes on the live data

`yfinance` needs outbound internet access to Yahoo Finance. Beta, P/E,
and dividend yield are seeded from a static per-stock baseline table
(`nifty50_data.py`) since pulling `.info` live for 50 tickers on every
request is slow and rate-limit prone — market cap and moving averages
are still computed from live prices, so numbers move with the real
market. If you want fully live fundamentals too, swap the static
lookups in `market_data.py`'s `_features_from_series` for
`yf.Ticker(...).info` calls (slower, and worth caching aggressively).

## Retraining

Both training scripts are Colab exports kept in `training/` for
reference. To retrain Model 2 you'll need the original
`nifty50_historical_data.csv` and `nifty50_summary_statistics.csv`
(from Kaggle) — these weren't part of the uploaded project.
