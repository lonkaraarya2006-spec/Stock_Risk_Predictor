# -*- coding: utf-8 -*-
"""
Loads both trained models once at import time and exposes clean
prediction helpers for the Flask routes, plus the investor <-> stock
risk compatibility scoring used by Search / Explore.
"""

import warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore", category=UserWarning)

INVESTOR_MODEL = joblib.load("investor_model.pkl")
LABEL_ENCODERS = joblib.load("label_encoders.pkl")
STOCK_MODEL = joblib.load("stock_model.pkl")
STOCK_SCALER = joblib.load("stock_scaler.pkl")

INVESTOR_FEATURE_ORDER = [
    "Age", "Occupation", "Employment Type", "Monthly Income",
    "Monthly Expenses", "Current Savings", "Existing Assets", "Total Debt",
    "Emergency Fund", "Emergency Fund Amount", "Existing Investments",
    "Monthly Investment Amount", "Investment Horizon (Years)",
    "Risk Preference", "Investment Goal",
]

STOCK_FEATURE_ORDER = [
    "Daily_Return", "Volatility_20D", "Beta", "PE_Ratio",
    "Dividend_Yield", "Market_Cap", "MA_50", "MA_200",
]

OPTIONS = {
    "Occupation": list(LABEL_ENCODERS["Occupation"].classes_),
    "Employment Type": list(LABEL_ENCODERS["Employment Type"].classes_),
    "Emergency Fund": list(LABEL_ENCODERS["Emergency Fund"].classes_),
    "Existing Investments": list(LABEL_ENCODERS["Existing Investments"].classes_),
    "Risk Preference": list(LABEL_ENCODERS["Risk Preference"].classes_),
    "Investment Goal": list(LABEL_ENCODERS["Investment Goal"].classes_),
}


def predict_investor_type(profile: dict) -> str:
    """profile keys must match INVESTOR_FEATURE_ORDER (human-readable names)."""
    row = {k: profile[k] for k in INVESTOR_FEATURE_ORDER}
    df = pd.DataFrame([row])

    for col, encoder in LABEL_ENCODERS.items():
        if col in df.columns:
            # Guard against unseen categories crashing the request
            known = set(encoder.classes_)
            df[col] = df[col].apply(lambda v: v if v in known else encoder.classes_[0])
            df[col] = encoder.transform(df[col])

    pred = INVESTOR_MODEL.predict(df)[0]
    return LABEL_ENCODERS["Investor Type"].inverse_transform([pred])[0]


def predict_stock_risk(features: dict) -> str:
    """features keys must match STOCK_FEATURE_ORDER."""
    values = [[features[k] for k in STOCK_FEATURE_ORDER]]
    df = pd.DataFrame(values, columns=STOCK_FEATURE_ORDER)
    scaled = STOCK_SCALER.transform(df)
    pred = STOCK_MODEL.predict(scaled)[0]
    return pred


# ---------------------------------------------------------------------
# Compatibility scoring: how well does a stock's risk category suit a
# given investor type?
# ---------------------------------------------------------------------
COMPATIBILITY_MATRIX = {
    #                  Low risk stock   Medium risk stock   High risk stock
    "Conservative": {"Low": 95, "Medium": 55, "High": 20},
    "Moderate":     {"Low": 70, "Medium": 95, "High": 55},
    "Aggressive":   {"Low": 45, "Medium": 75, "High": 95},
}

COMPATIBILITY_LABEL = {
    (90, 101): "Excellent Match",
    (70, 90): "Good Match",
    (45, 70): "Fair Match",
    (0, 45): "Poor Match",
}


def compatibility(investor_type: str, risk_category: str):
    score = COMPATIBILITY_MATRIX.get(investor_type, {}).get(risk_category, 50)
    label = "Fair Match"
    for (lo, hi), text in COMPATIBILITY_LABEL.items():
        if lo <= score < hi:
            label = text
            break
    return score, label


# ---------------------------------------------------------------------
# Human-readable "why" behind a compatibility score. Built entirely
# from the real feature values that fed the two models, so this
# changes stock-to-stock and investor-to-investor rather than being
# static copy.
# ---------------------------------------------------------------------
_FIT_EXPLANATIONS = {
    ("Conservative", "Low"): "You told us capital preservation and steadiness matter most to you. A Low-risk stock is exactly the kind of holding that fits - small daily swings, calmer drawdowns.",
    ("Conservative", "Medium"): "This carries more day-to-day movement than a typical Conservative holding. It's not a bad business, it just asks for more tolerance of swings than your profile is built for.",
    ("Conservative", "High"): "This is a High-risk stock and your profile is Conservative - the swings here are considerably larger than what you'd likely be comfortable holding through.",
    ("Moderate", "Low"): "Low-risk stocks are a safe anchor for a Moderate portfolio, though on their own they may grow a little slower than your risk appetite could support.",
    ("Moderate", "Medium"): "Medium risk is the sweet spot for a Moderate investor - enough growth potential to matter, without the sharper swings of a High-risk name.",
    ("Moderate", "High"): "This moves more than what a Moderate investor typically wants as a core holding - it can work in a small slice of the portfolio, but not as a foundation.",
    ("Aggressive", "Low"): "This is a steady, Low-risk stock. Reliable, but its upside is usually more modest than what an Aggressive investor is targeting.",
    ("Aggressive", "Medium"): "Medium risk gives solid growth potential, and while it's not the most volatile option out there, it's a reasonable building block for an Aggressive book.",
    ("Aggressive", "High"): "You indicated a high tolerance for risk in exchange for growth - this stock's volatility and beta line up well with that appetite.",
}


def explain_compatibility(investor_type: str, risk_category: str, features: dict, score: int, label: str):
    """Returns a list of 3 short, feature-grounded sentences explaining
    why this stock got this compatibility score for this investor."""
    beta = features.get("Beta", 1.0)
    vol = features.get("Volatility_20D", 0.0)
    pe = features.get("PE_Ratio", 0.0)
    div = features.get("Dividend_Yield", 0.0)

    reasons = []

    if risk_category == "Low":
        reasons.append(
            f"The AI risk model classified this as Low risk mainly because of its beta of {beta:.2f} "
            f"(moves less than the broader market) and 20-day volatility of {vol:.2f}%, both on the calmer end of the Nifty 50."
        )
    elif risk_category == "High":
        reasons.append(
            f"The AI risk model classified this as High risk mainly because of its beta of {beta:.2f} "
            f"(swings more than the broader market) and 20-day volatility of {vol:.2f}%, both on the sharper end of the Nifty 50."
        )
    else:
        reasons.append(
            f"The AI risk model classified this as Medium risk - its beta of {beta:.2f} and 20-day volatility of "
            f"{vol:.2f}% sit in the middle of the Nifty 50 range, neither sluggish nor wild."
        )

    if pe and pe < 15:
        reasons.append(f"It also trades at a relatively low P/E of {pe:.1f}, a value-leaning valuation that tends to come with steadier price behaviour.")
    elif pe and pe > 40:
        reasons.append(f"It trades at a rich P/E of {pe:.1f}, pricing in high growth expectations - which is usually paired with sharper price swings.")
    else:
        reasons.append(f"Its P/E of {pe:.1f} and dividend yield of {div:.1f}% are fairly typical for a Nifty 50 stock, not a major factor either way.")

    fit = _FIT_EXPLANATIONS.get((investor_type, risk_category), f"That combination puts its compatibility with your {investor_type} profile at {score}/100 ({label}).")
    reasons.append(fit)

    return reasons
