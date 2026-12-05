"""
02_model_training.py  (Semester 4 revision)
============================================
AI-Powered Financial Wellness Agent
by Aman Purohit (24MDA007) | Guide: Dr. Sunil Saumya | IIIT Dharwad

Pipeline:
  1. LSTM spending forecaster (PyTorch) + ARIMA and SMA baselines
  2. Savings agent: PPO (Stable-Baselines3) on a Gymnasium environment,
     with tabular Q-learning and a fixed rule as baselines
  3. Deterministic guardrail engine (Phase 2 report, Eq. 9)
  4. Penalty risk classifier (XGBoost) + Random Forest / Logistic Regression baselines
  5. SHAP explainability

Semester 4 changes (see diary/semester4_week2_journal.md):
  - Global seeding (Python, NumPy, PyTorch, SB3) so every run gives identical results.
  - LSTM: temporal train / validation / test split. Early stopping and the LR
    schedule use the validation set only; scalers are fitted on training data only.
  - ARIMA: rolling one-step-ahead forecasts, i.e. the same information the LSTM
    and SMA receive (previously a flat multi-step forecast).
  - Savings agent: the Phase III agent was tabular Q-learning described as PPO.
    It is now a genuine PPO agent; Q-learning is kept as a baseline.
  - Agent evaluation: realised spending comes from the held-out data, while the
    agent and guardrail only see the LSTM forecast (no perfect foresight).
  - Classifier: rows whose 7-day label window runs past the end of the data are
    removed; train/test are split by customer AND time with a 7-day gap; real
    Random Forest and Logistic Regression baselines; ablation without
    balance-level features; Phase III row-order split reported for comparison.
"""

import os
import copy
import json
import pickle
import random
import platform
import warnings
warnings.simplefilter('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import gymnasium as gym
from gymnasium import spaces
import stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

import sklearn
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from statsmodels.tsa.arima.model import ARIMA

# ============================================================
# SETUP & REPRODUCIBILITY
# ============================================================
SEED = 42


def set_global_seed(seed):
    """Seed every source of randomness used in this script."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


set_global_seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

print("=" * 70)
print("  AI-Powered Financial Wellness Agent - Model Training Pipeline")
print("  Aman Purohit (24MDA007) | IIIT Dharwad | Semester 4 revision")
print(f"  Seed = {SEED}")
print("=" * 70)

# ============================================================
# LOAD DATA
# ============================================================
print("\n[1/7] Loading preprocessed data...")
daily_df = pd.read_csv(os.path.join(DATA_DIR, 'daily_features.csv'))
daily_df['date'] = pd.to_datetime(daily_df['date'])
print(f"  Loaded daily features: {daily_df.shape}")


# ============================================================
# MODEL 1: LSTM SPENDING FORECASTER (Phase 2, Sec 4.1)
# ============================================================
print("\n" + "=" * 70)
print("[2/7] MODEL 1: LSTM-Based Spending Prediction")
print("=" * 70)

# Aggregate daily series across customers (average customer)
ts_daily = daily_df.groupby('date').agg({
    'daily_debits': 'mean',
    'daily_credits': 'mean',
    'eod_balance': 'mean',
    'num_transactions': 'sum',
    'net_flow': 'mean'
}).reset_index().sort_values('date')

ts_daily['day_of_week'] = ts_daily['date'].dt.dayofweek / 6.0
ts_daily['day_of_month'] = ts_daily['date'].dt.day / 31.0
ts_daily['is_month_start'] = (ts_daily['date'].dt.day <= 5).astype(float)
ts_daily['is_month_end'] = (ts_daily['date'].dt.day >= 25).astype(float)

feature_cols_lstm = ['daily_debits', 'daily_credits', 'eod_balance',
                     'day_of_week', 'day_of_month', 'is_month_start', 'is_month_end']
target_col_lstm = 'daily_debits'

feature_data = ts_daily[feature_cols_lstm].values
target_data = ts_daily[target_col_lstm].values

WINDOW_SIZE = 30  # 30-day lookback (Phase 2 report)

# Temporal split on sequence index. Sequence i uses days [i, i+30) to predict day i+30.
n_seq = len(feature_data) - WINDOW_SIZE
val_start = int(n_seq * 0.7)   # 70% train
test_start = int(n_seq * 0.8)  # 10% validation, 20% test

# Fit scalers on the training period only (no information from val/test)
train_rows_end = val_start + WINDOW_SIZE
scaler_features = MinMaxScaler().fit(feature_data[:train_rows_end])
scaler_target = MinMaxScaler().fit(target_data[:train_rows_end].reshape(-1, 1))
features_normalized = scaler_features.transform(feature_data)
target_normalized = scaler_target.transform(target_data.reshape(-1, 1)).flatten()


def create_sequences(features, target, window_size):
    X, y = [], []
    for i in range(len(features) - window_size):
        X.append(features[i:i + window_size])
        y.append(target[i + window_size])
    return np.array(X), np.array(y)


X_seq, y_seq = create_sequences(features_normalized, target_normalized, WINDOW_SIZE)
X_train, y_train = X_seq[:val_start], y_seq[:val_start]
X_val, y_val = X_seq[val_start:test_start], y_seq[val_start:test_start]
X_test, y_test = X_seq[test_start:], y_seq[test_start:]

print(f"  Sequences: train={len(X_train)}, val={len(X_val)}, test={len(X_test)} "
      f"(window={WINDOW_SIZE}, features={X_train.shape[2]})")


class LSTMSpendingPredictor(nn.Module):
    """2-layer LSTM with dropout and a small fully connected head."""

    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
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


to_t = lambda a: torch.tensor(a, dtype=torch.float32)
X_train_t, y_train_t = to_t(X_train), to_t(y_train)
X_val_t, y_val_t = to_t(X_val), to_t(y_val)
X_test_t = to_t(X_test)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=32, shuffle=True,
                          generator=torch.Generator().manual_seed(SEED))

model_lstm = LSTMSpendingPredictor(input_size=X_train.shape[2])
criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(model_lstm.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

EPOCHS = 100
PATIENCE = 20
train_losses, val_losses = [], []
best_val_loss, best_epoch, patience_counter = float('inf'), 0, 0
best_state = None

print(f"\n  Training LSTM (max {EPOCHS} epochs, early stopping on VALIDATION set)...")
for epoch in range(EPOCHS):
    model_lstm.train()
    epoch_loss = 0.0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        loss = criterion(model_lstm(batch_X), batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_lstm.parameters(), max_norm=1.0)
        optimizer.step()
        epoch_loss += loss.item()
    train_losses.append(epoch_loss / len(train_loader))

    model_lstm.eval()
    with torch.no_grad():
        val_loss = criterion(model_lstm(X_val_t), y_val_t).item()
    val_losses.append(val_loss)
    scheduler.step(val_loss)

    if val_loss < best_val_loss:
        best_val_loss, best_epoch, patience_counter = val_loss, epoch + 1, 0
        best_state = copy.deepcopy(model_lstm.state_dict())
    else:
        patience_counter += 1

    if (epoch + 1) % 20 == 0:
        print(f"    Epoch {epoch+1:3d}: train={train_losses[-1]:.6f}  val={val_loss:.6f}")
    if patience_counter >= PATIENCE:
        print(f"    Early stopping at epoch {epoch+1} (best epoch {best_epoch})")
        break

model_lstm.load_state_dict(best_state)
model_lstm.eval()
torch.save(best_state, os.path.join(MODEL_DIR, 'lstm_best.pth'))

inv = lambda a: scaler_target.inverse_transform(np.asarray(a).reshape(-1, 1)).flatten()
with torch.no_grad():
    y_pred_train_actual = inv(model_lstm(X_train_t).numpy())
    y_pred_lstm_actual = inv(model_lstm(X_test_t).numpy())
y_train_actual = inv(y_train)
y_test_actual = inv(y_test)

lstm_history = {'train_loss': train_losses, 'val_loss': val_losses, 'best_epoch': best_epoch}


def regression_metrics(y_true, y_pred):
    return {
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'mae': float(mean_absolute_error(y_true, y_pred)),
        'mape': float(np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100),
        'r2': float(r2_score(y_true, y_pred)),
    }


lstm_m = regression_metrics(y_test_actual, y_pred_lstm_actual)

# ---- ARIMA baseline: rolling one-step-ahead forecasts ----
print("\n  Fitting ARIMA(5,1,2) on train+validation days (rolling one-step forecasts on test)...")
test_day_start = test_start + WINDOW_SIZE  # index of first test day in target_data
test_len = len(y_test_actual)
try:
    arima_fit = ARIMA(target_data[:test_day_start], order=(5, 1, 2)).fit()
    # Same parameters, full history: in-sample predictions are one-step-ahead forecasts
    arima_full = arima_fit.apply(target_data)
    arima_forecast = np.asarray(arima_full.predict(start=test_day_start, end=len(target_data) - 1))
    arima_method = 'rolling one-step-ahead (parameters fitted on train+validation)'
except Exception as e:  # pragma: no cover
    print(f"    ARIMA failed ({e}); falling back to persistence forecast")
    arima_forecast = target_data[test_day_start - 1:len(target_data) - 1]
    arima_method = 'fallback: persistence (ARIMA failed)'
arima_m = regression_metrics(y_test_actual, arima_forecast)

# ---- SMA baseline (30-day moving average of past days) ----
sma_forecast = np.array([np.mean(target_data[max(0, test_day_start + i - 30):test_day_start + i])
                         for i in range(test_len)])
sma_m = regression_metrics(y_test_actual, sma_forecast)

print(f"\n  Forecasting results on {test_len} held-out test days (Rs.):")
print(f"  {'Model':<22} {'MAE':>9} {'RMSE':>9} {'MAPE%':>8} {'R2':>8}")
for name, m in [('SMA(30)', sma_m), ('ARIMA(5,1,2)', arima_m), ('LSTM (proposed)', lstm_m)]:
    print(f"  {name:<22} {m['mae']:>9.2f} {m['rmse']:>9.2f} {m['mape']:>8.2f} {m['r2']:>8.4f}")


# ============================================================
# MODEL 2: SAVINGS AGENT - PPO vs Q-LEARNING (Phase 2, Sec 4.2)
# ============================================================
print("\n" + "=" * 70)
print("[3/7] MODEL 2: Savings Agent (PPO, Stable-Baselines3) + Guardrail")
print("=" * 70)

ACTIONS = [0, 25, 50, 100, 200, 500]  # daily transfer options (Rs.)
MIN_BUFFER = 500.0                     # guardrail buffer (Rs.)


class SavingsEnv(gym.Env):
    """
    Daily savings-sweep environment (Phase 2 report, Eq. 7).

    actual_spend   : realised daily spending, taken from the data
    forecast_spend : LSTM one-step-ahead forecast of each day's spending; this is
                     all the agent and the guardrail know about the future
    monthly_income : credited every 30 days

    Observation: [checking, savings, forecast 7-day spend, days to next income, last spend]
    Reward     : alpha * transfer/100 - beta * max(0, buffer - balance)/1000
    """
    metadata = {'render_modes': []}

    def __init__(self, actual_spend, forecast_spend, monthly_income, initial_checking=5000.0,
                 initial_savings=1000.0, min_threshold=MIN_BUFFER, alpha=1.0, beta=3.0,
                 guardrail=False):
        super().__init__()
        self.actual = np.asarray(actual_spend, dtype=float)
        self.forecast = np.asarray(forecast_spend, dtype=float)
        self.income = float(monthly_income)
        self.initial_checking = initial_checking
        self.initial_savings = initial_savings
        self.min_threshold = min_threshold
        self.alpha, self.beta = alpha, beta
        self.guardrail = guardrail
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(5,), dtype=np.float32)

    def forecast_7d(self):
        """7-day spend estimate available at the start of day t (next-day forecast x 7)."""
        return 7.0 * self.forecast[min(self.t, len(self.forecast) - 1)]

    def _obs(self):
        days_to_income = (30 - self.t % 30) % 30
        obs = np.array([self.checking / 10000, self.savings / 10000, self.forecast_7d() / 10000,
                        days_to_income / 30, self.last_spend / 10000], dtype=np.float32)
        return np.clip(obs, -10.0, 10.0)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.checking = self.initial_checking + self.income  # income credited on day 0
        self.savings = self.initial_savings
        self.last_spend = float(self.forecast[0])
        return self._obs(), {}

    def guardrail_blocks(self, transfer):
        """Phase 2 Eq. 9: Balance - Transfer - PredictedSpend_7d must stay >= buffer."""
        return transfer > 0 and (self.checking - transfer - self.forecast_7d()) < self.min_threshold

    def step(self, action):
        proposed = ACTIONS[int(action)]
        vetoed = self.guardrail and self.guardrail_blocks(proposed)
        transfer = 0 if vetoed else proposed

        self.checking -= transfer
        self.savings += transfer
        spend = self.actual[self.t]
        self.checking -= spend
        self.last_spend = spend

        # Bounded daily shortfall penalty (Phase 2 Eq. 7) keeps RL value targets stable
        shortfall = min(max(0.0, self.min_threshold - self.checking), 5000.0)
        reward = self.alpha * (transfer / 100) - self.beta * (shortfall / 1000)
        info = {
            'proposed': proposed, 'transfer': transfer, 'vetoed': vetoed,
            'overdraft': self.checking < 0,
            'buffer_breach': self.checking < self.min_threshold,
            'agent_induced': transfer > 0 and self.checking < self.min_threshold,
        }

        self.t += 1
        terminated = self.t >= len(self.actual)
        if not terminated and self.t % 30 == 0:
            self.checking += self.income
        return self._obs(), reward, terminated, False, info


# Training period = LSTM training days (in-sample forecasts); evaluation = held-out test days
train_actual, train_forecast = y_train_actual, y_pred_train_actual
eval_actual, eval_forecast = y_test_actual, y_pred_lstm_actual
# Stylised tight budget: monthly income = 1.1 x average monthly spend in the training period
MONTHLY_INCOME = 1.1 * 30 * float(np.mean(train_actual))
print(f"  Training days: {len(train_actual)} | Evaluation (held-out) days: {len(eval_actual)}")
print(f"  Monthly income: Rs.{MONTHLY_INCOME:,.0f} | Guardrail buffer: Rs.{MIN_BUFFER:.0f}")

# ---- PPO agent ----
PPO_TIMESTEPS = 80_000
ppo_train_env = Monitor(SavingsEnv(train_actual, train_forecast, MONTHLY_INCOME))
ppo_agent = PPO('MlpPolicy', ppo_train_env, seed=SEED, device='cpu', verbose=0,
                learning_rate=3e-4, n_steps=1024, batch_size=64, gamma=0.99, ent_coef=0.01)
print(f"\n  Training PPO agent ({PPO_TIMESTEPS:,} timesteps)...")
ppo_agent.learn(total_timesteps=PPO_TIMESTEPS)
ppo_training_rewards = [float(r) for r in ppo_train_env.get_episode_rewards()]
ppo_agent.save(os.path.join(MODEL_DIR, 'ppo_savings_agent'))
print(f"    Episodes: {len(ppo_training_rewards)} | "
      f"mean reward (last 20): {np.mean(ppo_training_rewards[-20:]):.2f}")


# ---- Tabular Q-learning baseline (the Phase III agent) ----
class TabularQLearningAgent:
    """Epsilon-greedy tabular Q-learning on a discretised state (Phase III agent)."""

    def __init__(self, n_actions, lr=0.01, gamma=0.99, seed=SEED):
        self.n_actions, self.lr, self.gamma = n_actions, lr, gamma
        self.epsilon, self.epsilon_decay, self.epsilon_min = 1.0, 0.995, 0.05
        self.q_table = {}
        self.rng = np.random.default_rng(seed)
        self.training_rewards = []

    def _key(self, s):
        return tuple(np.round(np.asarray(s) * 10).astype(int))

    def _q(self, s):
        return self.q_table.setdefault(self._key(s), np.zeros(self.n_actions))

    def act(self, s, training=False):
        if training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self._q(s)))

    def train(self, env, episodes=500):
        for _ in range(episodes):
            s, _ = env.reset()
            done, total = False, 0.0
            while not done:
                a = self.act(s, training=True)
                s2, r, done, _, _ = env.step(a)
                target = r + (0 if done else self.gamma * np.max(self._q(s2)))
                self._q(s)[a] += self.lr * (target - self._q(s)[a])
                s, total = s2, total + r
            self.training_rewards.append(total)
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


print("\n  Training tabular Q-learning baseline (500 episodes)...")
q_agent = TabularQLearningAgent(len(ACTIONS))
q_agent.train(SavingsEnv(train_actual, train_forecast, MONTHLY_INCOME), episodes=500)


# ---- Evaluation on held-out days ----
def evaluate_policy(policy_fn, guardrail):
    env = SavingsEnv(eval_actual, eval_forecast, MONTHLY_INCOME, guardrail=guardrail)
    obs, _ = env.reset(seed=SEED)
    done = False
    stats = {'overdraft_days': 0, 'buffer_breach_days': 0, 'agent_induced': 0, 'vetoes': 0, 'reward': 0.0}
    while not done:
        obs, r, done, _, info = env.step(policy_fn(obs, env))
        stats['overdraft_days'] += int(info['overdraft'])
        stats['buffer_breach_days'] += int(info['buffer_breach'])
        stats['agent_induced'] += int(info['agent_induced'])
        stats['vetoes'] += int(info['vetoed'])
        stats['reward'] += r
    result = {
        'savings': float(env.savings - env.initial_savings),
        'overdrafts': stats['agent_induced'],  # transfers that left the balance below the buffer
        'overdraft_days': stats['overdraft_days'],
        'buffer_breach_days': stats['buffer_breach_days'],
        'total_reward': float(stats['reward']),
    }
    if guardrail:
        result['guardrail_interventions'] = stats['vetoes']
    return result


policies = {
    'no_transfer': (lambda o, e: 0, False),
    'rule_based': (lambda o, e: ACTIONS.index(50) if e.t % 7 == 0 else 0, False),  # Rs.50/week
    'qlearning_no_guardrail': (lambda o, e: q_agent.act(o), False),
    'qlearning_with_guardrail': (lambda o, e: q_agent.act(o), True),
    'rl_no_guardrail': (lambda o, e: int(ppo_agent.predict(o, deterministic=True)[0]), False),
    'rl_with_guardrail': (lambda o, e: int(ppo_agent.predict(o, deterministic=True)[0]), True),
}
agent_results = {name: evaluate_policy(fn, g) for name, (fn, g) in policies.items()}

print(f"\n  Agent evaluation on {len(eval_actual)} held-out days "
      f"(realised spend = actual data; agent/guardrail see LSTM forecast only):")
print(f"  {'Policy':<28} {'Savings':>9} {'Agent-induced':>14} {'Overdraft days':>15} {'Vetoes':>7}")
for name, r in agent_results.items():
    print(f"  {name:<28} {r['savings']:>9,.0f} {r['overdrafts']:>14d} {r['overdraft_days']:>15d} "
          f"{r.get('guardrail_interventions', '-'):>7}")


# ============================================================
# MODEL 3: PENALTY RISK CLASSIFIER (XGBoost)
# ============================================================
print("\n" + "=" * 70)
print("[4/7] MODEL 3: Penalty Risk Classifier (7-day horizon)")
print("=" * 70)

feature_cols = [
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
BALANCE_LEVEL_FEATURES = ['eod_balance', 'balance_ma_7d', 'balance_ma_14d', 'balance_ma_30d',
                          'low_balance_flag']
target_col = 'penalty_flag'  # 1 if any penalty in days t+1 .. t+7

# The label needs 7 future days; for the final 7 days of the data it is undefined
# (it was filled with 0 in preprocessing), so those rows are removed.
last_date = daily_df['date'].max()
model_df = daily_df[daily_df['date'] <= last_date - pd.Timedelta(days=7)].copy()
model_df[feature_cols] = model_df[feature_cols].fillna(0)
print(f"  Labelled rows: {len(model_df):,} (dropped {len(daily_df) - len(model_df):,} rows "
      f"with incomplete 7-day label window)")

# Split by customer AND time: unseen customers, later period, 7-day gap
customers = np.sort(model_df['customer_id'].unique())
test_customers = set(np.random.default_rng(SEED).permutation(customers)[:int(len(customers) * 0.2)])
dates = np.sort(model_df['date'].unique())
time_cutoff = pd.Timestamp(dates[int(len(dates) * 0.75)])
gap_end = time_cutoff + pd.Timedelta(days=7)  # train labels look ahead up to cutoff+7

is_test_cust = model_df['customer_id'].isin(test_customers)
train_mask = (~is_test_cust) & (model_df['date'] <= time_cutoff)
test_mask = is_test_cust & (model_df['date'] > gap_end)

X_tr_raw = model_df.loc[train_mask, feature_cols].values
y_tr = model_df.loc[train_mask, target_col].values
X_te_raw = model_df.loc[test_mask, feature_cols].values
y_test_clf = model_df.loc[test_mask, target_col].values
print(f"  Train: {len(y_tr):,} rows ({len(customers) - len(test_customers)} customers, "
      f"dates <= {time_cutoff.date()}) | positive rate {y_tr.mean():.3f}")
print(f"  Test : {len(y_test_clf):,} rows ({len(test_customers)} unseen customers, "
      f"dates > {gap_end.date()}) | positive rate {y_test_clf.mean():.3f}")

scaler_clf = StandardScaler().fit(X_tr_raw)
X_tr = scaler_clf.transform(X_tr_raw)
X_te = scaler_clf.transform(X_te_raw)
scale_pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)


def make_xgb():
    return xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                             subsample=0.8, colsample_bytree=0.8,
                             scale_pos_weight=scale_pos_weight,
                             eval_metric='logloss', random_state=SEED)


def clf_metrics(y_true, y_pred, y_proba):
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'auc_roc': float(roc_auc_score(y_true, y_proba)) if len(np.unique(y_true)) > 1 else 0.0,
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
    }


print("  Training XGBoost (proposed)...")
xgb_model = make_xgb().fit(X_tr, y_tr)
y_pred_proba = xgb_model.predict_proba(X_te)[:, 1]
y_pred_clf = (y_pred_proba >= 0.5).astype(int)
xgb_metrics = clf_metrics(y_test_clf, y_pred_clf, y_pred_proba)

print("  Training Random Forest baseline...")
rf_model = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5,
                                  class_weight='balanced', n_jobs=-1, random_state=SEED)
rf_model.fit(X_tr, y_tr)
rf_proba = rf_model.predict_proba(X_te)[:, 1]
rf_metrics = clf_metrics(y_test_clf, (rf_proba >= 0.5).astype(int), rf_proba)

print("  Training Logistic Regression baseline...")
lr_model = LogisticRegression(max_iter=2000, class_weight='balanced')
lr_model.fit(X_tr, y_tr)
lr_proba = lr_model.predict_proba(X_te)[:, 1]
lr_metrics = clf_metrics(y_test_clf, (lr_proba >= 0.5).astype(int), lr_proba)

# Ablation: how much of the performance rests on balance-level features?
print("  Ablation: XGBoost without balance-level features...")
keep_idx = [i for i, c in enumerate(feature_cols) if c not in BALANCE_LEVEL_FEATURES]
xgb_ablation = make_xgb().fit(X_tr[:, keep_idx], y_tr)
abl_proba = xgb_ablation.predict_proba(X_te[:, keep_idx])[:, 1]
ablation_metrics = clf_metrics(y_test_clf, (abl_proba >= 0.5).astype(int), abl_proba)

# Comparison: the Phase III row-order 80/20 split on the same cleaned rows
X_all = model_df[feature_cols].values
y_all = model_df[target_col].values
cut = int(len(X_all) * 0.8)
sc_old = StandardScaler().fit(X_all[:cut])
xgb_old = make_xgb().fit(sc_old.transform(X_all[:cut]), y_all[:cut])
old_proba = xgb_old.predict_proba(sc_old.transform(X_all[cut:]))[:, 1]
phase3_split_metrics = clf_metrics(y_all[cut:], (old_proba >= 0.5).astype(int), old_proba)

print(f"\n  Classification results on unseen customers / later period:")
print(f"  {'Model':<34} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7}")
for name, m in [('XGBoost (proposed)', xgb_metrics), ('Random Forest', rf_metrics),
                ('Logistic Regression', lr_metrics),
                ('XGBoost w/o balance-level feats', ablation_metrics),
                ('XGBoost, Phase III row split', phase3_split_metrics)]:
    print(f"  {name:<34} {m['accuracy']:>7.4f} {m['precision']:>7.4f} {m['recall']:>7.4f} "
          f"{m['f1']:>7.4f} {m['auc_roc']:>7.4f}")

feature_importance = dict(sorted(zip(feature_cols, map(float, xgb_model.feature_importances_)),
                                 key=lambda x: x[1], reverse=True))
top2 = list(feature_importance.items())[:2]
print(f"\n  Top features: {top2[0][0]} ({top2[0][1]:.3f}), {top2[1][0]} ({top2[1][1]:.3f})")


# ============================================================
# [5/7] SHAP EXPLAINABILITY (Phase 2, Sec 4.3)
# ============================================================
print("\n" + "=" * 70)
print("[5/7] SHAP Explainability (XAI Module)")
print("=" * 70)

shap_values = None
try:
    import shap
    explainer = shap.TreeExplainer(xgb_model)
    X_sample = X_te[:min(500, len(X_te))]
    shap_values = np.asarray(explainer.shap_values(X_sample))
    np.save(os.path.join(MODEL_DIR, 'shap_values.npy'), shap_values)
    print(f"  SHAP values saved {shap_values.shape}")
except ImportError:
    print("  SHAP not installed; skipping (feature importance still available).")


# ============================================================
# [6/7] INTEGRATED AGENT DEMO (computed, not scripted)
# ============================================================
print("\n" + "=" * 70)
print("[6/7] Integrated Agent Demo (highest-risk test case)")
print("=" * 70)

case = int(np.argmax(y_pred_proba))
print(f"  XGBoost penalty risk (next 7 days): {y_pred_proba[case]:.2%} | actual label: {y_test_clf[case]}")
if shap_values is not None and case < len(shap_values):
    contrib = sorted(zip(feature_cols, shap_values[case]), key=lambda x: abs(x[1]), reverse=True)[:3]
    for feat, val in contrib:
        print(f"    SHAP {feat:<26} {val:+.4f} ({'raises' if val > 0 else 'lowers'} risk)")
demo_env = SavingsEnv(eval_actual, eval_forecast, MONTHLY_INCOME, guardrail=True)
obs, _ = demo_env.reset(seed=SEED)
a = int(ppo_agent.predict(obs, deterministic=True)[0])
blocked = demo_env.guardrail_blocks(ACTIONS[a])
print(f"  PPO proposal on first held-out day: Rs.{ACTIONS[a]} -> guardrail "
      f"{'VETOED' if blocked else 'PASSED'} (balance Rs.{demo_env.checking:,.0f}, "
      f"7-day forecast Rs.{demo_env.forecast_7d():,.0f})")


# ============================================================
# [7/7] SAVE MODELS AND METRICS
# ============================================================
print("\n" + "=" * 70)
print("[7/7] Saving All Models and Metrics")
print("=" * 70)

pickle.dump(xgb_model, open(os.path.join(MODEL_DIR, 'xgb_overdraft_classifier.pkl'), 'wb'))
pickle.dump(rf_model, open(os.path.join(MODEL_DIR, 'rf_penalty_classifier.pkl'), 'wb'))
pickle.dump(scaler_clf, open(os.path.join(MODEL_DIR, 'scaler_classifier.pkl'), 'wb'))
pickle.dump(scaler_features, open(os.path.join(MODEL_DIR, 'scaler_lstm_features.pkl'), 'wb'))
pickle.dump(scaler_target, open(os.path.join(MODEL_DIR, 'scaler_lstm_target.pkl'), 'wb'))


def to_jsonable(obj):
    if isinstance(obj, (np.integer,)): return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, (np.bool_,)): return bool(obj)
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, dict): return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [to_jsonable(i) for i in obj]
    return obj


all_metrics = to_jsonable({
    'run_config': {
        'seed': SEED,
        'python': platform.python_version(),
        'versions': {'numpy': np.__version__, 'pandas': pd.__version__, 'torch': torch.__version__,
                     'xgboost': xgb.__version__, 'scikit-learn': sklearn.__version__,
                     'stable-baselines3': stable_baselines3.__version__, 'gymnasium': gym.__version__},
        'lstm_split': {'train': len(X_train), 'val': len(X_val), 'test': len(X_test),
                       'window': WINDOW_SIZE},
        'classifier_split': {
            'method': 'customer-held-out + temporal with 7-day gap',
            'train_rows': int(len(y_tr)), 'test_rows': int(len(y_test_clf)),
            'test_customers': len(test_customers), 'time_cutoff': str(time_cutoff.date()),
            'test_start_after': str(gap_end.date()),
            'train_positive_rate': float(y_tr.mean()), 'test_positive_rate': float(y_test_clf.mean()),
        },
        'agent': {'train_days': len(train_actual), 'eval_days': len(eval_actual),
                  'monthly_income': MONTHLY_INCOME, 'min_buffer': MIN_BUFFER,
                  'ppo_timesteps': PPO_TIMESTEPS, 'actions': ACTIONS},
        'arima_method': arima_method,
    },
    'lstm_forecaster': lstm_m,
    'arima_baseline': arima_m,
    'sma_baseline': sma_m,
    'classifier': {
        'xgboost': xgb_metrics,
        'random_forest': rf_metrics,
        'logistic_regression': lr_metrics,
        'xgboost_without_balance_features': ablation_metrics,
        'xgboost_phase3_row_split': phase3_split_metrics,
        'feature_importance': feature_importance,
    },
    'rl_agent': {
        'algorithm': 'PPO (Stable-Baselines3, MlpPolicy)',
        **agent_results,
        'training_rewards': ppo_training_rewards,
        'qlearning_training_rewards': q_agent.training_rewards,
    },
    'lstm_history': lstm_history,
    'predictions': {
        'y_test_actual': y_test_actual,
        'y_pred_lstm_actual': y_pred_lstm_actual,
        'arima_forecast': arima_forecast,
        'sma_forecast': sma_forecast,
        'y_test_clf': y_test_clf,
        'y_pred_clf': y_pred_clf,
        'y_pred_proba': y_pred_proba,
        'rf_pred_proba': rf_proba,
    },
})

with open(os.path.join(MODEL_DIR, 'all_metrics.json'), 'w') as f:
    json.dump(all_metrics, f, indent=2)

print("\n  Saved models and metrics:")
for f_name in sorted(os.listdir(MODEL_DIR)):
    print(f"    {f_name} ({os.path.getsize(os.path.join(MODEL_DIR, f_name)) / 1024:.1f} KB)")

print("\n" + "=" * 70)
print("  MODEL TRAINING PIPELINE COMPLETE!")
print("=" * 70)
