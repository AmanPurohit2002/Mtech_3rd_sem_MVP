# Weekly Journal: Semester 4 (Phase IV)

## Week 2: Reflecting on Implementation and Technical Decisions

**Project:** AI-Powered Financial Wellness Agent for Penalty Charge Prevention and Cash Flow Optimization in Digital Banking  
**Student:** Aman Purohit (24MDA007) | **Guide:** Dr. Sunil Saumya | **Institute:** IIIT Dharwad  
**Week:** 2, [dd Mon] – [dd Mon yyyy]

---

### 1. Recent Technical Decisions

This week I implemented five core decisions:

- kept PyTorch for the LSTM forecaster and XGBoost for the 7-day penalty classifier;
- kept the deterministic guardrail as a separate safety layer;
- replaced tabular Q-learning with PPO (Stable-Baselines3, Gymnasium);
- wired FastAPI for live LSTM, PPO, XGBoost, and TreeSHAP inference;
- enforced global seeding (`SEED=42`), a stricter train/validation/test split, and automated tests.

### 2. Alternatives Considered

- **Forecasting:** TensorFlow/Keras, MLP, rolling ARIMA(5,1,2), and SMA(30).
- **Classification:** Random Forest and Logistic Regression (trained as real baselines).
- **Savings agent:** tabular Q-learning or DQN.
- **Safety:** relying only on a shortfall penalty inside the RL reward.

### 3. Evidence and Reasoning

PyTorch runs reliably on Python 3.13, unlike TensorFlow earlier. With a 34-day validation set for early stopping, the LSTM achieved ₹23.16 MAE (R² 0.9582) on 67 test days, beating rolling ARIMA (₹82.46) and SMA (₹99.88).

XGBoost handles imbalance via `scale_pos_weight` and supports fast TreeSHAP explanations, reaching 97.91% accuracy (AUC 0.9905) on unseen customers.

The held-out simulation supports the guardrail: unconstrained Q-learning saved ₹14,725 with 17 agent-induced breaches; the guardrail vetoed 14 unsafe transfers, cutting breaches to zero while retaining ₹7,650. PPO learned a conservative zero-overdraft policy saving ₹1,675 (3.35× the ₹500 fixed rule).

### 4. Earlier Decisions That Proved Weak

Four Phase III choices were fixed this week:

- the agent described as PPO was actually tabular Q-learning;
- the LSTM used the test set for early stopping;
- the guardrail simulation treated forecasts as actual spending (perfect foresight);
- two figures used placeholder offsets or simulated loss curves.

All four are now corrected, verified with six automated tests, and synced across the reports.

### 5. Issue Needing the Most Attention

Even with a customer-held-out temporal split (100 unseen customers, 7-day gap) and without balance features, all classifiers still exceed 0.989 AUC because the synthetic generator uses clean rules. Moving to realistic data (Account Aggregator sandbox or a public dataset) introduces harder challenges: noisy, uncategorized UPI entries and sudden emergency shocks; missing values, delayed settlements, and sparse penalty labels; and non-stationary temporal dependencies—festival spikes, irregular gig income, and shifting bank fee policies—missed by our generator. Handling this domain shift, alongside tuning PPO's reward balance to capture more safe surplus, now needs careful attention.
