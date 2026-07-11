# -*- coding: utf-8 -*-
"""Small SQLite data layer for users + their onboarding profile."""

import sqlite3
from contextlib import contextmanager

DB_PATH = "app_data.db"


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS profiles (
                user_id INTEGER PRIMARY KEY,
                age INTEGER,
                occupation TEXT,
                employment_type TEXT,
                monthly_income INTEGER,
                monthly_expenses INTEGER,
                current_savings INTEGER,
                existing_assets INTEGER,
                total_debt INTEGER,
                emergency_fund TEXT,
                emergency_fund_amount INTEGER,
                existing_investments TEXT,
                monthly_investment_amount INTEGER,
                investment_horizon INTEGER,
                risk_preference TEXT,
                investment_goal TEXT,
                investor_type TEXT,
                onboarded INTEGER DEFAULT 0,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)
        # Watchlist: lets users save/star stocks from Search or Explore
        conn.execute("""
            CREATE TABLE IF NOT EXISTS watchlist (
                user_id INTEGER,
                symbol TEXT,
                PRIMARY KEY (user_id, symbol)
            )
        """)


def create_user(name, email, password_hash):
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
            (name, email, password_hash),
        )
        user_id = cur.lastrowid
        conn.execute("INSERT INTO profiles (user_id, onboarded) VALUES (?, 0)", (user_id,))
        return user_id


def get_user_by_email(email):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        return dict(row) if row else None


def get_user_by_id(user_id):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None


def get_profile(user_id):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM profiles WHERE user_id = ?", (user_id,)).fetchone()
        return dict(row) if row else None


def save_profile(user_id, data: dict, investor_type: str):
    with get_conn() as conn:
        conn.execute("""
            UPDATE profiles SET
                age=?, occupation=?, employment_type=?, monthly_income=?,
                monthly_expenses=?, current_savings=?, existing_assets=?,
                total_debt=?, emergency_fund=?, emergency_fund_amount=?,
                existing_investments=?, monthly_investment_amount=?,
                investment_horizon=?, risk_preference=?, investment_goal=?,
                investor_type=?, onboarded=1
            WHERE user_id=?
        """, (
            data["Age"], data["Occupation"], data["Employment Type"], data["Monthly Income"],
            data["Monthly Expenses"], data["Current Savings"], data["Existing Assets"],
            data["Total Debt"], data["Emergency Fund"], data["Emergency Fund Amount"],
            data["Existing Investments"], data["Monthly Investment Amount"],
            data["Investment Horizon (Years)"], data["Risk Preference"], data["Investment Goal"],
            investor_type, user_id,
        ))


def toggle_watchlist(user_id, symbol):
    with get_conn() as conn:
        exists = conn.execute(
            "SELECT 1 FROM watchlist WHERE user_id=? AND symbol=?", (user_id, symbol)
        ).fetchone()
        if exists:
            conn.execute("DELETE FROM watchlist WHERE user_id=? AND symbol=?", (user_id, symbol))
            return False
        else:
            conn.execute("INSERT INTO watchlist (user_id, symbol) VALUES (?, ?)", (user_id, symbol))
            return True


def get_watchlist(user_id):
    with get_conn() as conn:
        rows = conn.execute("SELECT symbol FROM watchlist WHERE user_id=?", (user_id,)).fetchall()
        return [r["symbol"] for r in rows]
