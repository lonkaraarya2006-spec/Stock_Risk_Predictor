# -*- coding: utf-8 -*-
"""
AI Investment Assistant
========================
Flask app wiring together:
  - Auth (signup/login/logout) backed by SQLite
  - An 8-step onboarding wizard whose answers feed the Random Forest
    Investor-Type model (investor_model.pkl)
  - A dashboard with live Nifty 50 market data (yfinance, cached, with
    an offline-safe simulated fallback)
  - Explore (browse stocks by risk category / sector)
  - Learn (investing education content)
  - Search (find a stock + see its AI-predicted risk category and its
    compatibility score with the logged-in user's investor type, via
    stock_model.pkl + stock_scaler.pkl)

Run with:  python apps.py
Then visit http://127.0.0.1:5000
"""

from functools import wraps

from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash
from werkzeug.security import generate_password_hash, check_password_hash

import database as db
import market_data
import ml_utils

app = Flask(__name__)
app.secret_key = "dev-secret-key-change-this-in-production"

db.init_db()


# =========================================================
# AUTH HELPERS
# =========================================================

def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


def onboarding_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        profile = db.get_profile(session["user_id"])
        if not profile or not profile.get("onboarded"):
            return redirect(url_for("onboarding"))
        return view(*args, **kwargs)
    return wrapped


@app.context_processor
def inject_user():
    user = None
    if session.get("user_id"):
        user = db.get_user_by_id(session["user_id"])
    return {"current_user": user}


# =========================================================
# HOME / AUTH ROUTES
# =========================================================

@app.route("/")
def home():
    if session.get("user_id"):
        profile = db.get_profile(session["user_id"])
        if profile and profile.get("onboarded"):
            return redirect(url_for("dashboard"))
        return redirect(url_for("onboarding"))
    return render_template("landing.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or not password:
            flash("Please fill in every field.", "error")
            return render_template("signup.html")

        if db.get_user_by_email(email):
            flash("An account with that email already exists. Try logging in.", "error")
            return render_template("signup.html")

        user_id = db.create_user(name, email, generate_password_hash(password))
        session["user_id"] = user_id
        return redirect(url_for("onboarding"))

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        user = db.get_user_by_email(email)

        if not user or not check_password_hash(user["password_hash"], password):
            flash("Incorrect email or password.", "error")
            return render_template("login.html")

        session["user_id"] = user["id"]
        profile = db.get_profile(user["id"])
        if profile and profile.get("onboarded"):
            return redirect(request.args.get("next") or url_for("dashboard"))
        return redirect(url_for("onboarding"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))


# =========================================================
# ONBOARDING (feeds the Investor-Type model)
# =========================================================

@app.route("/onboarding", methods=["GET", "POST"])
@login_required
def onboarding():
    if request.method == "POST":
        try:
            profile_data = {
                "Age": int(request.form["Age"]),
                "Occupation": request.form["Occupation"],
                "Employment Type": request.form["Employment Type"],
                "Monthly Income": int(request.form["Monthly Income"]),
                "Monthly Expenses": int(request.form["Monthly Expenses"]),
                "Current Savings": int(request.form["Current Savings"]),
                "Existing Assets": int(request.form["Existing Assets"]),
                "Total Debt": int(request.form["Total Debt"]),
                "Emergency Fund": request.form["Emergency Fund"],
                "Emergency Fund Amount": int(request.form.get("Emergency Fund Amount") or 0),
                "Existing Investments": request.form["Existing Investments"],
                "Monthly Investment Amount": int(request.form["Monthly Investment Amount"]),
                "Investment Horizon (Years)": int(request.form["Investment Horizon (Years)"]),
                "Risk Preference": request.form["Risk Preference"],
                "Investment Goal": request.form["Investment Goal"],
            }
        except (KeyError, ValueError):
            flash("Something in that form didn't look right. Please check your answers and try again.", "error")
            return render_template("onboarding.html", options=ml_utils.OPTIONS)

        investor_type = ml_utils.predict_investor_type(profile_data)
        db.save_profile(session["user_id"], profile_data, investor_type)
        return redirect(url_for("dashboard"))

    return render_template("onboarding.html", options=ml_utils.OPTIONS)


# =========================================================
# DASHBOARD
# =========================================================

@app.route("/dashboard")
@login_required
@onboarding_required
def dashboard():
    profile = db.get_profile(session["user_id"])
    snapshot = market_data.get_market_snapshot()
    stocks = snapshot["stocks"]

    # Compatibility-ranked picks for this investor
    ranked = []
    for s in stocks:
        risk = ml_utils.predict_stock_risk(s)
        score, label = ml_utils.compatibility(profile["investor_type"], risk)
        ranked.append({**s, "risk": risk, "match_score": score, "match_label": label})

    ranked.sort(key=lambda x: x["match_score"], reverse=True)
    top_matches = ranked[:6]

    gainers = sorted(stocks, key=lambda s: s["change_pct"], reverse=True)[:5]
    losers = sorted(stocks, key=lambda s: s["change_pct"])[:5]

    watchlist_symbols = set(db.get_watchlist(session["user_id"]))
    watchlist_stocks = [s for s in ranked if s["symbol"] in watchlist_symbols]

    return render_template(
        "dashboard.html",
        profile=profile,
        top_matches=top_matches,
        gainers=gainers,
        losers=losers,
        market_source=snapshot["source"],
        as_of=snapshot["as_of"],
        watchlist_stocks=watchlist_stocks,
        watchlist_symbols=watchlist_symbols,
    )


# =========================================================
# EXPLORE
# =========================================================

@app.route("/explore")
@login_required
@onboarding_required
def explore():
    profile = db.get_profile(session["user_id"])
    snapshot = market_data.get_market_snapshot()

    risk_filter = request.args.get("risk", "All")
    sector_filter = request.args.get("sector", "All")

    enriched = []
    for s in snapshot["stocks"]:
        risk = ml_utils.predict_stock_risk(s)
        score, label = ml_utils.compatibility(profile["investor_type"], risk)
        enriched.append({**s, "risk": risk, "match_score": score, "match_label": label})

    sectors = sorted({s["sector"] for s in enriched})

    if risk_filter != "All":
        enriched = [s for s in enriched if s["risk"] == risk_filter]
    if sector_filter != "All":
        enriched = [s for s in enriched if s["sector"] == sector_filter]

    enriched.sort(key=lambda x: x["match_score"], reverse=True)
    watchlist_symbols = set(db.get_watchlist(session["user_id"]))

    return render_template(
        "explore.html",
        stocks=enriched,
        sectors=sectors,
        risk_filter=risk_filter,
        sector_filter=sector_filter,
        profile=profile,
        market_source=snapshot["source"],
        as_of=snapshot["as_of"],
        watchlist_symbols=watchlist_symbols,
    )


# =========================================================
# LEARN
# =========================================================

LEARN_ARTICLES = [
    {
        "id": "basics",
        "title": "Investing Basics: Where Your Money Actually Goes",
        "tag": "Fundamentals",
        "minutes": 4,
        "summary": "What a stock, mutual fund, and bond actually are, and how markets turn savings into ownership.",
        "body": [
            "When you buy a share of a company, you own a small slice of that business — its profits, its losses, and a vote at shareholder meetings. Prices move because buyers and sellers keep re-guessing what that slice is worth.",
            "A mutual fund pools money from many investors and a professional manager decides what to buy. It trades some potential upside for diversification — one fund can hold dozens of companies at once.",
            "Bonds are loans you make to a company or government. You get fixed interest payments back, which is why they're generally considered calmer than stocks.",
        ],
    },
    {
        "id": "risk",
        "title": "Understanding Risk Categories: Low, Medium, High",
        "tag": "Risk",
        "minutes": 5,
        "summary": "How volatility, beta, and valuation combine into the risk score you see next to every stock in this app.",
        "body": [
            "Risk here is a blend of how much a stock's price swings day-to-day (volatility), how it moves relative to the overall market (beta), and how expensive it is relative to earnings (P/E ratio).",
            "Low-risk stocks tend to be steadier, often larger, dividend-paying businesses. High-risk stocks can move fast in either direction — bigger potential gains, bigger potential drawdowns.",
            "Neither is 'better'. The right mix depends on your time horizon and how you'd actually feel watching a 15% drop in a week.",
        ],
    },
    {
        "id": "diversification",
        "title": "Why Diversification Is the Only Free Lunch",
        "tag": "Strategy",
        "minutes": 4,
        "summary": "Spreading investments across sectors and risk levels reduces the damage any single bad bet can do.",
        "body": [
            "If your entire portfolio is one sector — say, IT — a downturn there hits everything you own at once. Spreading across sectors means one weak spot doesn't sink the whole ship.",
            "This app's Explore page groups stocks by sector and risk category specifically so you can see gaps in your own mix before they become a problem.",
        ],
    },
    {
        "id": "horizon",
        "title": "Time Horizon Changes Everything",
        "tag": "Strategy",
        "minutes": 3,
        "summary": "The same stock can be a reasonable bet for a 20-year goal and a poor one for a 1-year goal.",
        "body": [
            "A long horizon gives volatile investments time to recover from downturns. A short horizon doesn't — money you need in 12 months shouldn't be riding out a crash.",
            "That's why the onboarding quiz asks about your investment horizon, not just your risk appetite. Both feed into your investor type.",
        ],
    },
    {
        "id": "sip",
        "title": "SIPs and the Power of Averaging In",
        "tag": "Strategy",
        "minutes": 4,
        "summary": "Investing a fixed amount on a schedule smooths out the impact of trying to time the market.",
        "body": [
            "A Systematic Investment Plan means investing a fixed sum at regular intervals rather than one lump sum. When prices dip, your fixed amount buys more units; when prices rise, it buys fewer.",
            "Over time this averages your purchase price and removes the pressure of guessing the 'perfect' entry point — which even professionals rarely get right consistently.",
        ],
    },
    {
        "id": "compounding",
        "title": "Compounding: Small Amounts, Long Runways",
        "tag": "Fundamentals",
        "minutes": 3,
        "summary": "Why starting early usually matters more than starting big.",
        "body": [
            "Returns earned on your investment start earning their own returns. The effect is small in year one and dramatic by year twenty, which is why investment horizon is such a heavily weighted factor in this app's investor profiling.",
        ],
    },
]


@app.route("/learn")
@login_required
@onboarding_required
def learn():
    tag_filter = request.args.get("tag", "All")
    articles = LEARN_ARTICLES
    tags = sorted({a["tag"] for a in LEARN_ARTICLES})
    if tag_filter != "All":
        articles = [a for a in articles if a["tag"] == tag_filter]
    return render_template("learn.html", articles=articles, tags=tags, tag_filter=tag_filter)


# =========================================================
# SEARCH  (compatibility matching lives here)
# =========================================================

@app.route("/search")
@login_required
@onboarding_required
def search():
    profile = db.get_profile(session["user_id"])
    query = request.args.get("q", "").strip()
    snapshot = market_data.get_market_snapshot()

    results = []
    if query:
        q = query.lower()
        for s in snapshot["stocks"]:
            if q in s["symbol"].lower() or q in s["name"].lower():
                risk = ml_utils.predict_stock_risk(s)
                results.append({**s, "risk": risk})
        results.sort(key=lambda x: x["symbol"])

    all_names = [{"symbol": s["symbol"], "name": s["name"]} for s in snapshot["stocks"]]
    watchlist_symbols = set(db.get_watchlist(session["user_id"]))

    return render_template(
        "search.html",
        query=query,
        results=results,
        all_names=all_names,
        profile=profile,
        watchlist_symbols=watchlist_symbols,
    )


# =========================================================
# WATCHLIST (AJAX)
# =========================================================

@app.route("/api/watchlist/toggle", methods=["POST"])
@login_required
def api_toggle_watchlist():
    symbol = request.json.get("symbol", "").upper()
    added = db.toggle_watchlist(session["user_id"], symbol)
    return jsonify({"symbol": symbol, "added": added})


# =========================================================
# JSON APIs
# =========================================================

@app.route("/api/live_stocks")
@login_required
def api_live_stocks():
    snapshot = market_data.get_market_snapshot()
    return jsonify(snapshot)


@app.route("/api/stock/<symbol>")
@login_required
def api_stock(symbol):
    """Fetches this one stock fresh off the cached market snapshot, runs
    the risk model, and — if the user has an investor profile — scores
    compatibility plus a plain-English explanation grounded in the
    actual feature values. This is what powers both the dashboard/explore
    stock detail modal (click a stock -> fetch + explain) and Search's
    'Check compatibility' button."""
    stock, source, as_of = market_data.get_stock(symbol)
    if not stock:
        return jsonify({"error": "Symbol not found"}), 404
    risk = ml_utils.predict_stock_risk(stock)
    profile = db.get_profile(session["user_id"])
    score, label, reasons = (None, None, [])
    if profile and profile.get("investor_type"):
        score, label = ml_utils.compatibility(profile["investor_type"], risk)
        reasons = ml_utils.explain_compatibility(profile["investor_type"], risk, stock, score, label)
    watchlisted = symbol.upper().strip() in set(db.get_watchlist(session["user_id"]))
    return jsonify({
        **stock, "risk": risk, "match_score": score, "match_label": label,
        "reasons": reasons, "source": source, "as_of": as_of, "watchlisted": watchlisted,
        "investor_type": profile.get("investor_type") if profile else None,
    })


if __name__ == "__main__":
    app.run(debug=True)
