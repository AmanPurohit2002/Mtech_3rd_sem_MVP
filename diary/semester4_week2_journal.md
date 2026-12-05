# Weekly Journal: Semester 4 (Phase IV)

## Week 2: Reflecting on Implementation and Technical Decisions

**Project:** AI-Powered Financial Wellness Agent for Penalty Charge Prevention and Cash Flow Optimization in Digital Banking  
**Student:** Aman Purohit (24MDA007) | **Guide:** Dr. Sunil Saumya | **Institute:** IIIT Dharwad  
**Week:** 2, [dd Mon] – [dd Mon yyyy]

---

### 1. Recent Technical Decisions

This week I made and implemented five core technical decisions:

- kept PyTorch for the LSTM spending forecaster and XGBoost for the 7-day penalty risk classifier;
- kept the deterministic guardrail as a separate safety layer;
- replaced the tabular Q-learning savings agent with Proximal Policy Optimization (PPO) using Stable-Baselines3 and a custom Gymnasium environment;
- wired the FastAPI dashboard to run live inference with the trained LSTM, PPO, XGBoost, and TreeSHAP models;
- enforced global seeding (`SEED = 42`), a stricter train/validation/test evaluation protocol, and automated tests.

### 2. Alternatives Considered

- **Forecasting:** TensorFlow/Keras, an MLP surrogate, rolling ARIMA(5,1,2), and a 30-day moving average.
- **Classification:** Random Forest and Logistic Regression (now trained as real baselines).
- **Savings agent:** keeping tabular Q-learning, or using DQN.
- **Safety:** relying only on a shortfall penalty inside the RL reward.

### 3. Evidence and Reasoning

PyTorch runs reliably on Python 3.13, unlike TensorFlow in Semester 3. With a separate 34-day validation set for early stopping, the LSTM achieved an MAE of ₹23.16 (R² 0.9582) on 67 held-out test days, beating rolling ARIMA (₹82.46) and SMA (₹99.88).

XGBoost handles class imbalance via `scale_pos_weight` and supports fast, exact TreeSHAP explanations for the dashboard, reaching 97.91% accuracy (AUC 0.9905) on unseen customers.

The held-out simulation supports keeping the guardrail: unconstrained Q-learning saved ₹14,725 but caused 17 agent-induced buffer breaches; adding the guardrail vetoed 14 unsafe transfers and reduced breaches to zero while retaining ₹7,650. Meanwhile, PPO learned a conservative zero-overdraft policy saving ₹1,675 (3.35× the ₹500 rule-based baseline).

### 4. Earlier Decisions That Proved Weak

Four Phase III choices proved weak and were fixed this week:

- the agent described as PPO was actually tabular Q-learning;
- the LSTM used the test set for early stopping;
- the guardrail simulation treated forecasts as actual spending (perfect foresight);
- two figures used placeholder offsets or simulated loss curves.

All four have now been corrected, verified with six automated tests, and synced across the README and reports.

### 5. Issue Needing the Most Attention

Even after enforcing a customer-held-out temporal split (100 unseen customers, 7-day gap) and removing balance-level features, XGBoost, Random Forest, and Logistic Regression all still exceed 0.989 AUC because our synthetic generator uses clean statistical penalty rules. Validating the pipeline on realistic data (Account Aggregator sandbox or a public banking dataset) and tuning PPO's reward balance to capture more safe surplus now need the most careful attention.
