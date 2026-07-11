# -*- coding: utf-8 -*-
"""
Static Nifty 50 constituent table.

This acts as the base fundamentals sheet (sector, approximate shares
outstanding, baseline PE / dividend yield / beta) which market_data.py
combines with LIVE price data pulled from yfinance to build the exact
8 features the stock risk model was trained on:

Daily_Return, Volatility_20D, Beta, PE_Ratio, Dividend_Yield,
Market_Cap, MA_50, MA_200

Shares outstanding / PE / dividend yield / beta below are reasonable
ballpark estimates (in crores of shares, and typical historical
ranges) used as a stable baseline. Market cap and moving averages are
recomputed live from actual fetched prices whenever the network is
available, so the numbers move with the real market even though the
baseline fundamentals are approximate.
"""

NIFTY50 = [
    {"symbol": "RELIANCE", "name": "Reliance Industries", "sector": "Energy", "shares_cr": 1350, "pe": 24.5, "div_yield": 0.4, "beta": 1.05},
    {"symbol": "TCS", "name": "Tata Consultancy Services", "sector": "IT", "shares_cr": 365, "pe": 28.0, "div_yield": 1.6, "beta": 0.75},
    {"symbol": "HDFCBANK", "name": "HDFC Bank", "sector": "Financials", "shares_cr": 760, "pe": 19.0, "div_yield": 1.1, "beta": 0.95},
    {"symbol": "ICICIBANK", "name": "ICICI Bank", "sector": "Financials", "shares_cr": 700, "pe": 18.5, "div_yield": 0.8, "beta": 1.1},
    {"symbol": "INFY", "name": "Infosys", "sector": "IT", "shares_cr": 415, "pe": 25.0, "div_yield": 2.2, "beta": 0.8},
    {"symbol": "HINDUNILVR", "name": "Hindustan Unilever", "sector": "FMCG", "shares_cr": 235, "pe": 52.0, "div_yield": 1.6, "beta": 0.55},
    {"symbol": "ITC", "name": "ITC Limited", "sector": "FMCG", "shares_cr": 1235, "pe": 26.0, "div_yield": 3.2, "beta": 0.6},
    {"symbol": "SBIN", "name": "State Bank of India", "sector": "Financials", "shares_cr": 890, "pe": 10.5, "div_yield": 1.7, "beta": 1.25},
    {"symbol": "BHARTIARTL", "name": "Bharti Airtel", "sector": "Telecom", "shares_cr": 590, "pe": 38.0, "div_yield": 0.5, "beta": 0.85},
    {"symbol": "LICI", "name": "Life Insurance Corp", "sector": "Financials", "shares_cr": 632, "pe": 12.0, "div_yield": 0.9, "beta": 0.9},
    {"symbol": "KOTAKBANK", "name": "Kotak Mahindra Bank", "sector": "Financials", "shares_cr": 199, "pe": 20.0, "div_yield": 0.1, "beta": 1.0},
    {"symbol": "LT", "name": "Larsen & Toubro", "sector": "Industrials", "shares_cr": 140, "pe": 32.0, "div_yield": 0.8, "beta": 1.15},
    {"symbol": "AXISBANK", "name": "Axis Bank", "sector": "Financials", "shares_cr": 305, "pe": 14.0, "div_yield": 0.1, "beta": 1.2},
    {"symbol": "BAJFINANCE", "name": "Bajaj Finance", "sector": "Financials", "shares_cr": 62, "pe": 30.0, "div_yield": 0.4, "beta": 1.3},
    {"symbol": "MARUTI", "name": "Maruti Suzuki", "sector": "Auto", "shares_cr": 30, "pe": 27.0, "div_yield": 1.0, "beta": 1.1},
    {"symbol": "HCLTECH", "name": "HCL Technologies", "sector": "IT", "shares_cr": 271, "pe": 24.0, "div_yield": 3.5, "beta": 0.78},
    {"symbol": "SUNPHARMA", "name": "Sun Pharma", "sector": "Pharma", "shares_cr": 240, "pe": 33.0, "div_yield": 0.7, "beta": 0.5},
    {"symbol": "ASIANPAINT", "name": "Asian Paints", "sector": "Consumer", "shares_cr": 95, "pe": 45.0, "div_yield": 1.4, "beta": 0.6},
    {"symbol": "TITAN", "name": "Titan Company", "sector": "Consumer", "shares_cr": 89, "pe": 60.0, "div_yield": 0.4, "beta": 0.9},
    {"symbol": "ULTRACEMCO", "name": "UltraTech Cement", "sector": "Materials", "shares_cr": 29, "pe": 34.0, "div_yield": 0.6, "beta": 1.05},
    {"symbol": "NESTLEIND", "name": "Nestle India", "sector": "FMCG", "shares_cr": 96, "pe": 55.0, "div_yield": 1.5, "beta": 0.45},
    {"symbol": "WIPRO", "name": "Wipro", "sector": "IT", "shares_cr": 545, "pe": 21.0, "div_yield": 1.1, "beta": 0.8},
    {"symbol": "ADANIENT", "name": "Adani Enterprises", "sector": "Diversified", "shares_cr": 114, "pe": 40.0, "div_yield": 0.1, "beta": 1.6},
    {"symbol": "ADANIPORTS", "name": "Adani Ports", "sector": "Infrastructure", "shares_cr": 223, "pe": 28.0, "div_yield": 0.6, "beta": 1.4},
    {"symbol": "NTPC", "name": "NTPC Limited", "sector": "Energy", "shares_cr": 970, "pe": 15.0, "div_yield": 2.3, "beta": 0.85},
    {"symbol": "POWERGRID", "name": "Power Grid Corp", "sector": "Energy", "shares_cr": 920, "pe": 17.0, "div_yield": 4.0, "beta": 0.65},
    {"symbol": "M&M", "name": "Mahindra & Mahindra", "sector": "Auto", "shares_cr": 125, "pe": 24.0, "div_yield": 0.7, "beta": 1.2},
    {"symbol": "TATAMOTORS", "name": "Tata Motors", "sector": "Auto", "shares_cr": 345, "pe": 12.0, "div_yield": 0.4, "beta": 1.5},
    {"symbol": "TATASTEEL", "name": "Tata Steel", "sector": "Materials", "shares_cr": 1225, "pe": 28.0, "div_yield": 2.5, "beta": 1.45},
    {"symbol": "JSWSTEEL", "name": "JSW Steel", "sector": "Materials", "shares_cr": 240, "pe": 26.0, "div_yield": 0.9, "beta": 1.35},
    {"symbol": "BAJAJFINSV", "name": "Bajaj Finserv", "sector": "Financials", "shares_cr": 128, "pe": 32.0, "div_yield": 0.1, "beta": 1.25},
    {"symbol": "HINDALCO", "name": "Hindalco Industries", "sector": "Materials", "shares_cr": 224, "pe": 11.0, "div_yield": 0.8, "beta": 1.4},
    {"symbol": "DRREDDY", "name": "Dr Reddy's Labs", "sector": "Pharma", "shares_cr": 42, "pe": 18.0, "div_yield": 0.7, "beta": 0.55},
    {"symbol": "CIPLA", "name": "Cipla", "sector": "Pharma", "shares_cr": 80, "pe": 27.0, "div_yield": 0.7, "beta": 0.5},
    {"symbol": "GRASIM", "name": "Grasim Industries", "sector": "Materials", "shares_cr": 92, "pe": 20.0, "div_yield": 0.6, "beta": 1.0},
    {"symbol": "COALINDIA", "name": "Coal India", "sector": "Energy", "shares_cr": 616, "pe": 7.5, "div_yield": 6.5, "beta": 0.9},
    {"symbol": "ONGC", "name": "Oil & Natural Gas Corp", "sector": "Energy", "shares_cr": 1258, "pe": 8.0, "div_yield": 4.5, "beta": 1.1},
    {"symbol": "BPCL", "name": "Bharat Petroleum", "sector": "Energy", "shares_cr": 217, "pe": 9.0, "div_yield": 5.0, "beta": 1.2},
    {"symbol": "EICHERMOT", "name": "Eicher Motors", "sector": "Auto", "shares_cr": 27, "pe": 30.0, "div_yield": 1.0, "beta": 0.95},
    {"symbol": "HEROMOTOCO", "name": "Hero MotoCorp", "sector": "Auto", "shares_cr": 20, "pe": 22.0, "div_yield": 2.8, "beta": 1.0},
    {"symbol": "BRITANNIA", "name": "Britannia Industries", "sector": "FMCG", "shares_cr": 24, "pe": 48.0, "div_yield": 1.3, "beta": 0.5},
    {"symbol": "DIVISLAB", "name": "Divi's Laboratories", "sector": "Pharma", "shares_cr": 13, "pe": 55.0, "div_yield": 0.6, "beta": 0.6},
    {"symbol": "APOLLOHOSP", "name": "Apollo Hospitals", "sector": "Healthcare", "shares_cr": 7, "pe": 65.0, "div_yield": 0.3, "beta": 0.7},
    {"symbol": "TECHM", "name": "Tech Mahindra", "sector": "IT", "shares_cr": 97, "pe": 26.0, "div_yield": 2.9, "beta": 0.85},
    {"symbol": "SBILIFE", "name": "SBI Life Insurance", "sector": "Financials", "shares_cr": 100, "pe": 68.0, "div_yield": 0.2, "beta": 0.75},
    {"symbol": "HDFCLIFE", "name": "HDFC Life Insurance", "sector": "Financials", "shares_cr": 205, "pe": 72.0, "div_yield": 0.4, "beta": 0.7},
    {"symbol": "INDUSINDBK", "name": "IndusInd Bank", "sector": "Financials", "shares_cr": 78, "pe": 11.0, "div_yield": 1.5, "beta": 1.3},
    {"symbol": "SHRIRAMFIN", "name": "Shriram Finance", "sector": "Financials", "shares_cr": 63, "pe": 14.0, "div_yield": 1.6, "beta": 1.15},
    {"symbol": "TATACONSUM", "name": "Tata Consumer Products", "sector": "FMCG", "shares_cr": 96, "pe": 68.0, "div_yield": 0.7, "beta": 0.6},
    {"symbol": "BEL", "name": "Bharat Electronics", "sector": "Industrials", "shares_cr": 730, "pe": 38.0, "div_yield": 0.9, "beta": 0.95},
]

SYMBOL_MAP = {row["symbol"]: row for row in NIFTY50}


def yf_symbol(symbol: str) -> str:
    """Convert a bare NSE symbol like 'TCS' into yfinance's 'TCS.NS' form."""
    return f"{symbol}.NS"
