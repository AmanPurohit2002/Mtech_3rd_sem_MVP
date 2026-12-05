"""
app.py
======
FastAPI Web Application Server for AI-Powered Financial Wellness Agent
by Aman Purohit (24MDA007) | Guide: Dr. Sunil Saumya | IIIT Dharwad

Run: uvicorn app:app --reload --port 8000
Or: python app.py
"""

import os
import json
import sqlite3
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

try:
    from stable_baselines3 import PPO
    HAS_SB3 = True
except ImportError:
    HAS_SB3 = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
STATIC_DIR = os.path.join(BASE_DIR, 'static')
DB_PATH = os.path.join(DATA_DIR, 'financial_wellness.db')

os.makedirs(STATIC_DIR, exist_ok=True)

ACTIONS = [0, 25, 50, 100, 200, 500]
MIN_BUFFER = 500.0

FEATURE_COLS = [
    'eod_balance', 'daily_credits', 'daily_debits', 'num_transactions',
    'net_flow', 'day_of_week', 'day_of_month', 'is_weekend',
    'balance_ma_7d', 'balance_std_7d', 'balance_ma_14d', 'balance_std_14d',
    'balance_ma_30d', 'balance_std_30d',
    'spending_ma_7d', 'spending_ma_14d', 'spending_ma_30d',
    'txn_count_7d', 'txn_count_14d', 'txn_count_30d',
    'balance_cv_7d', 'balance_cv_30d',
    'income_expense_ratio_7d', 'balance_trend_7d',
    'low_balance_flag', 'monthly_income', 'spending_discipline',
    'digital_literacy_score', 'profile_encoded', 'city_encoded', 'age'
]


class LSTMSpendingPredictor(nn.Module):
    """Matches the 2-layer PyTorch LSTM architecture in 02_model_training.py."""

    def __init__(self, input_size=7, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, dropout=dropout, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.fc2(self.dropout(self.relu(self.fc1(lstm_out[:, -1, :]))))
        return out.squeeze(-1)


# Load trained models & metrics
print("Loading trained models and metrics...")
with open(os.path.join(MODEL_DIR, 'all_metrics.json'), 'r') as f:
    ALL_METRICS = json.load(f)

xgb_model = pickle.load(open(os.path.join(MODEL_DIR, 'xgb_overdraft_classifier.pkl'), 'rb'))
scaler_clf = pickle.load(open(os.path.join(MODEL_DIR, 'scaler_classifier.pkl'), 'rb'))
scaler_lstm_x = pickle.load(open(os.path.join(MODEL_DIR, 'scaler_lstm_features.pkl'), 'rb'))
scaler_lstm_y = pickle.load(open(os.path.join(MODEL_DIR, 'scaler_lstm_target.pkl'), 'rb'))

lstm_model = LSTMSpendingPredictor(input_size=7)
lstm_weights = os.path.join(MODEL_DIR, 'lstm_best.pth')
if os.path.exists(lstm_weights):
    lstm_model.load_state_dict(torch.load(lstm_weights, map_location='cpu', weights_only=True))
    lstm_model.eval()
else:
    lstm_model = None

ppo_model = None
ppo_path = os.path.join(MODEL_DIR, 'ppo_savings_agent.zip')
if HAS_SB3 and os.path.exists(ppo_path):
    ppo_model = PPO.load(ppo_path, device='cpu')

shap_explainer = shap.TreeExplainer(xgb_model) if HAS_SHAP else None

app = FastAPI(
    title="AI-Powered Financial Wellness Agent API",
    description="Proactive Overdraft Prevention & Cash Flow Optimization microservices",
    version="2.0.0"
)


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def forecast_7d_lstm(daily_rows_asc):
    """Run iterative 7-day expenditure forecast using the trained PyTorch LSTM."""
    if lstm_model is None or len(daily_rows_asc) < 30:
        avg_spend = float(daily_rows_asc[-1].get('spending_ma_7d', 300.0))
        return [round(max(0.0, avg_spend), 2)] * 7

    window = daily_rows_asc[-30:]
    seq = []
    for r in window:
        dt = pd.to_datetime(r['date'])
        seq.append([
            float(r.get('daily_debits', 0.0)),
            float(r.get('daily_credits', 0.0)),
            float(r.get('eod_balance', 0.0)),
            dt.dayofweek / 6.0,
            dt.day / 31.0,
            1.0 if dt.day <= 5 else 0.0,
            1.0 if dt.day >= 25 else 0.0,
        ])
    seq_arr = np.array(seq, dtype=np.float32)
    last_date = pd.to_datetime(window[-1]['date'])
    last_credits = float(window[-1].get('daily_credits', 0.0))
    running_bal = float(window[-1].get('eod_balance', 0.0))

    preds = []
    for step in range(1, 8):
        x_norm = scaler_lstm_x.transform(seq_arr).astype(np.float32)
        with torch.no_grad():
            y_norm = float(lstm_model(torch.from_numpy(x_norm).unsqueeze(0)).item())
        spend = max(0.0, float(scaler_lstm_y.inverse_transform([[y_norm]])[0, 0]))
        preds.append(round(spend, 2))

        next_dt = last_date + pd.Timedelta(days=step)
        running_bal -= spend
        next_row = np.array([[
            spend, last_credits * 0.0, running_bal,
            next_dt.dayofweek / 6.0, next_dt.day / 31.0,
            1.0 if next_dt.day <= 5 else 0.0,
            1.0 if next_dt.day >= 25 else 0.0,
        ]], dtype=np.float32)
        seq_arr = np.vstack([seq_arr[1:], next_row])
    return preds


@app.get("/api/customers")
def get_customers(profile: Optional[str] = None, limit: int = 50):
    conn = get_db()
    cursor = conn.cursor()
    if profile:
        cursor.execute("SELECT * FROM customer_profiles WHERE profile_type = ? LIMIT ?", (profile, limit))
    else:
        cursor.execute("SELECT * FROM customer_profiles LIMIT ?", (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


@app.get("/api/customer/{customer_id}")
def get_customer_detail(customer_id: str):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM customer_profiles WHERE customer_id = ?", (customer_id,))
    profile = cursor.fetchone()
    if not profile:
        conn.close()
        raise HTTPException(status_code=404, detail="Customer not found")

    cursor.execute("""
        SELECT * FROM daily_features
        WHERE customer_id = ?
        ORDER BY date DESC LIMIT 30
    """, (customer_id,))
    daily_records = [dict(r) for r in cursor.fetchall()]
    conn.close()

    balance_history = [
        {"date": r["date"], "eod_balance": r["eod_balance"]}
        for r in reversed(daily_records)
    ]

    return {
        "profile": dict(profile),
        "history_count": len(daily_records),
        "latest_record": daily_records[0] if daily_records else None,
        "balance_history": balance_history
    }


@app.get("/api/transactions/{customer_id}")
def get_transactions(customer_id: str, limit: int = 20):
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM raw_transactions
        WHERE customer_id = ?
        ORDER BY date DESC LIMIT ?
    """, (customer_id, limit))
    txns = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return txns


@app.post("/api/assess/{customer_id}")
def assess_financial_health(customer_id: str):
    """
    Full Intelligence & Execution Pipeline:
    1. XGBoost Overdraft Risk Score
    2. PyTorch LSTM 7-Day Expenditure Forecast
    3. PPO RL Agent Proposed Transfer
    4. Guardrail Safety Check (Equation 9)
    5. Live TreeSHAP Feature Contribution Explanation
    """
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM customer_profiles WHERE customer_id = ?", (customer_id,))
    profile = cursor.fetchone()
    if not profile:
        conn.close()
        raise HTTPException(status_code=404, detail="Customer not found")

    cursor.execute("""
        SELECT * FROM daily_features
        WHERE customer_id = ?
        ORDER BY date DESC LIMIT 30
    """, (customer_id,))
    recent_desc = [dict(r) for r in cursor.fetchall()]
    conn.close()

    if not recent_desc:
        raise HTTPException(status_code=400, detail="No activity history for customer")

    latest_dict = recent_desc[0]
    recent_asc = list(reversed(recent_desc))
    eod_balance = float(latest_dict.get('eod_balance', 0.0))

    # 1. XGBoost Overdraft Risk Score
    x_raw = np.array([[float(latest_dict.get(c, 0.0)) for c in FEATURE_COLS]])
    x_scaled = scaler_clf.transform(x_raw)
    risk_proba = float(xgb_model.predict_proba(x_scaled)[0, 1])
    is_overdraft_risk = risk_proba > 0.40

    # 2. PyTorch LSTM 7-Day Expenditure Forecast
    forecast_7d = forecast_7d_lstm(recent_asc)
    total_predicted_expenses = float(sum(forecast_7d))

    # 3. PPO RL Agent Transfer Recommendation
    if ppo_model is not None:
        day_of_month = int(latest_dict.get('day_of_month', 15))
        days_to_income = (30 - (day_of_month % 30)) % 30
        last_spend = float(latest_dict.get('daily_debits', 0.0))
        obs = np.clip(np.array([
            eod_balance / 10000.0,
            1000.0 / 10000.0,
            total_predicted_expenses / 10000.0,
            days_to_income / 30.0,
            last_spend / 10000.0,
        ], dtype=np.float32), -10.0, 10.0)
        action_idx = int(ppo_model.predict(obs, deterministic=True)[0])
        proposed_transfer = float(ACTIONS[min(action_idx, len(ACTIONS) - 1)])
    else:
        proposed_transfer = 0.0 if (is_overdraft_risk or eod_balance <= 1000) else 50.0

    # 4. Guardrail Safety Engine (Phase 2 Report Equation 9)
    post_transfer_liquidity = eod_balance - proposed_transfer - total_predicted_expenses
    if proposed_transfer > 0 and post_transfer_liquidity < MIN_BUFFER:
        guardrail_status = "VETOED"
        guardrail_reason = (
            f"Safety Veto: Remaining balance (₹{post_transfer_liquidity:,.2f}) after proposed "
            f"transfer (₹{proposed_transfer:.0f}) and 7-day predicted expenses "
            f"(₹{total_predicted_expenses:,.2f}) drops below minimum buffer (₹{MIN_BUFFER:.0f})."
        )
        final_transfer = 0.0
    elif post_transfer_liquidity < MIN_BUFFER:
        guardrail_status = "VETOED"
        guardrail_reason = (
            f"Low Liquidity Alert: Projected balance after 7-day predicted expenses "
            f"(₹{total_predicted_expenses:,.2f}) is ₹{post_transfer_liquidity:,.2f}, below ₹{MIN_BUFFER:.0f} buffer."
        )
        final_transfer = 0.0
    else:
        guardrail_status = "PASSED"
        guardrail_reason = "Safety Passed: Adequate liquidity buffer maintained."
        final_transfer = proposed_transfer

    # 5. Live TreeSHAP Feature Contributions
    top_features = []
    if shap_explainer is not None:
        sv = np.asarray(shap_explainer.shap_values(x_scaled))[0]
        ranked = sorted(zip(FEATURE_COLS, sv), key=lambda t: abs(t[1]), reverse=True)[:5]
        for feat, val in ranked:
            raw_v = float(latest_dict.get(feat, 0.0))
            val_str = f"₹{raw_v:,.2f}" if any(k in feat for k in ('balance', 'debit', 'credit', 'spending', 'income', 'flow')) else f"{raw_v:.2f}"
            direction = "Increases penalty risk" if val > 0 else "Decreases penalty risk"
            top_features.append({
                "feature": feat,
                "value": val_str,
                "impact": f"SHAP {val:+.3f} — {direction}"
            })
    else:
        top_features = [
            {"feature": "eod_balance", "value": f"₹{eod_balance:,.2f}", "impact": "Primary liquidity signal"},
            {"feature": "balance_ma_7d", "value": f"₹{float(latest_dict.get('balance_ma_7d', 0)):,.2f}", "impact": "7-day rolling balance"},
        ]

    # 6. Penalty History (last 30 days)
    total_days = len(recent_desc)
    penalty_days = sum(1 for r in recent_desc if r["penalty_flag"] == 1)
    no_penalty_days = total_days - penalty_days
    no_penalty_streak = 0
    for r in recent_desc:
        if r["penalty_flag"] == 0:
            no_penalty_streak += 1
        else:
            break

    penalty_history = {
        "total_days": total_days,
        "penalty_days": penalty_days,
        "no_penalty_days": no_penalty_days,
        "no_penalty_streak": no_penalty_streak,
        "daily_flags": [{"date": r["date"], "flag": r["penalty_flag"]} for r in recent_asc]
    }

    # 7. Divergence Insight
    divergence_insight = None
    if not is_overdraft_risk and guardrail_status == "VETOED":
        divergence_insight = {
            "type": "SAFE_BUT_VETOED",
            "title": "Why XGBoost says SAFE but Guardrail says VETOED",
            "xgb_explanation": f"XGBoost predicts penalty_flag (bank penalty charges). In the last {total_days} days, {no_penalty_streak} consecutive days had no penalty — so the model predicts only {round(risk_proba * 100, 2)}% chance of a new penalty.",
            "guardrail_explanation": f"Guardrail checks absolute liquidity: ₹{eod_balance:,.2f} (balance) − ₹{proposed_transfer:,.2f} (transfer) − ₹{total_predicted_expenses:,.2f} (7-day expenses) = ₹{post_transfer_liquidity:,.2f}, which is below the ₹{MIN_BUFFER:.0f} safety buffer.",
            "summary": "XGBoost asks 'Will the bank penalize?' (No). Guardrail asks 'Can the customer afford expenses?' (No). Different questions → different answers."
        }
    elif is_overdraft_risk and guardrail_status == "PASSED":
        divergence_insight = {
            "type": "RISKY_BUT_PASSED",
            "title": "Why XGBoost flags risk but Guardrail passes",
            "xgb_explanation": f"XGBoost detects a {round(risk_proba * 100, 2)}% probability of a penalty event based on historical patterns.",
            "guardrail_explanation": f"Guardrail confirms adequate liquidity buffer of ₹{post_transfer_liquidity:,.2f} after proposed transfer.",
            "summary": "XGBoost sees statistical risk patterns, but Guardrail confirms the customer has enough liquidity. The transfer proceeds with caution."
        }

    if is_overdraft_risk or guardrail_status == "VETOED":
        action_text = f"⚠️ HIGH RISK ALERT: Predicted spending of ₹{total_predicted_expenses:,.2f} over next 7 days. Automated transfer paused by Guardrail Engine to protect balance."
    else:
        action_text = f"✅ SAFE TO SAVE: Automated transfer of ₹{final_transfer:.2f} scheduled. Account maintains ₹{post_transfer_liquidity:,.2f} safety buffer."

    return {
        "customer_id": customer_id,
        "profile_type": profile["profile_type"],
        "eod_balance": eod_balance,
        "overdraft_risk_probability": round(risk_proba * 100, 2),
        "risk_level": "CRITICAL" if risk_proba > 0.6 else "MODERATE" if risk_proba > 0.3 else "SAFE",
        "lstm_forecast_7d": forecast_7d,
        "total_predicted_expenses": round(total_predicted_expenses, 2),
        "proposed_rl_transfer": proposed_transfer,
        "final_transfer": final_transfer,
        "guardrail_status": guardrail_status,
        "guardrail_reason": guardrail_reason,
        "action_recommendation": action_text,
        "shap_top_features": top_features,
        "penalty_history": penalty_history,
        "divergence_insight": divergence_insight
    }


@app.get("/api/metrics")
def get_system_metrics():
    return ALL_METRICS


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", response_class=HTMLResponse)
def read_root():
    return FileResponse(os.path.join(STATIC_DIR, 'index.html'))


if __name__ == "__main__":
    import uvicorn
    print("Starting FastAPI server on http://localhost:8000 ...")
    uvicorn.run(app, host="127.0.0.1", port=8000)
