# Weekly Journal: Semester 4 (Phase IV)

## Week 2: Reflecting on Implementation and Technical Decisions

**Project:** AI-Powered Financial Wellness Agent for Penalty Charge Prevention and Cash Flow Optimization in Digital Banking  
**Student:** Aman Purohit (24MDA007) | **Guide:** Dr. Sunil Saumya | **Institute:** IIIT Dharwad  
**Week:** 2, [dd Mon] – [dd Mon yyyy]

---

### 1. Recent Technical Decisions

This week I made four main decisions:

- keep PyTorch for the LSTM spending forecaster;
- keep XGBoost as the penalty risk classifier;
- keep the deterministic guardrail as a separate safety layer;
- replace the tabular Q-learning savings agent with Proximal Policy Optimization (PPO), built with Stable-Baselines3 and a Gymnasium environment.

I also adopted a stricter evaluation protocol: separate training, validation and test periods, with some customers held out entirely.

### 2. Alternatives Considered

- **Forecasting:** TensorFlow/Keras, a simple MLP and ARIMA.
- **Classification:** Random Forest and logistic regression.
- **Savings agent:** keeping Q-learning, or using DQN.
- **Safety:** relying only on an overdraft penalty inside the RL reward.

### 3. Evidence and Reasoning

PyTorch works reliably on Python 3.13, whereas TensorFlow caused compatibility problems in Semester 3. The LSTM reached an MAE of ₹18.64, against roughly ₹100 for ARIMA and the moving average.

XGBoost handles class imbalance through `scale_pos_weight` and supports fast, exact TreeSHAP explanations, which the dashboard needs.

The simulation supports keeping the guardrail. Without it, the agent caused 121 overdrafts; with it, the agent caused none. A reward penalty alone only discourages unsafe transfers; it cannot guarantee safety.

I chose PPO because turning the state into a Q-table index throws away information, and PPO is a stable, well-documented standard that I can report accurately.

### 4. Earlier Decisions That Proved Weak

Three earlier choices are now unsuitable:

- The agent was described as PPO but is actually Q-learning.
- The LSTM used the test set to decide when to stop training, which inflated its score.
- The guardrail was tested on forecasts that the simulation also treated as actual spending, so it effectively knew the future.

I will replace the agent, add a proper validation set, and simulate actual spending with realistic forecast error. I will also regenerate two placeholder figures from measured results.

### 5. Issue Needing the Most Attention

The classifier needs the most careful attention. Two balance features, `eod_balance` and `balance_ma_7d`, account for about 88% of feature importance. In addition, the 80/20 split follows row order rather than separating both time periods and customers. The 97% accuracy may therefore reflect leakage rather than genuine predictive power. Before building anything new, I will re-split the data, remove same-day shortcuts such as `low_balance_flag` where appropriate, and report the corrected results honestly.

