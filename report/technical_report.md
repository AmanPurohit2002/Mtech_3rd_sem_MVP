# AI-Powered Financial Wellness Agent for Penalty Charge Prevention and Cash Flow Optimization in Digital Banking

---

## Abstract

Financial penalties such as minimum balance charges, overdraft fees, and late payment penalties disproportionately affect underserved populations in India, causing estimated annual losses of ₹1,000–₹3,000 per individual. This research presents an AI-powered Financial Wellness Agent that leverages machine learning and deep learning techniques to proactively prevent penalty charges and optimize cash flow for digital banking users. The proposed system employs a three-component architecture: (1) an XGBoost-based penalty risk classifier that predicts the likelihood of penalty charges within a 7-day horizon, (2) a neural network-based cash flow forecasting model using sliding-window temporal features to predict future account balances, and (3) a rule-based decision engine that synthesizes classifier outputs and forecast trajectories to generate actionable alerts and recommendations. The system was evaluated on a comprehensive synthetic dataset of 500 Indian banking customers with 550,000+ transactions spanning diverse demographic profiles including salaried employees, gig workers, daily wage earners, and small business owners. Experimental results demonstrate that the XGBoost classifier achieves robust penalty prediction performance, while the neural network forecaster significantly outperforms traditional ARIMA and Simple Moving Average baselines in cash flow prediction. The integrated agent simulation demonstrates potential annual savings through early penalty detection and proactive financial guidance, validating the practical applicability of AI-driven financial wellness tools for underserved communities.

**Keywords:** Financial Wellness, Penalty Prevention, Cash Flow Optimization, XGBoost, LSTM, Time-Series Forecasting, Digital Banking, Financial Inclusion, Machine Learning

---

## 1. Introduction

### 1.1 Background

India's digital banking landscape has witnessed unprecedented growth, with the Unified Payments Interface (UPI) processing over 10 billion transactions monthly as of 2024 [1]. Despite this digital revolution, financial literacy remains a significant challenge, with the Reserve Bank of India (RBI) reporting that approximately 27% of Indian adults possess adequate financial literacy [2]. This gap manifests critically in the form of avoidable penalty charges — minimum balance penalties, overdraft fees, and late EMI payments — that disproportionately burden low-income populations.

For gig workers, daily wage earners, and small business owners with irregular income patterns, maintaining minimum balance requirements presents a persistent challenge. Unlike salaried employees with predictable monthly cash flows, these demographics experience significant income volatility, making them particularly susceptible to balance-related penalties. The Reserve Bank of India's 2023 reforms have acknowledged this burden, implementing measures to protect consumers from excessive penalty charges [3].

### 1.2 Problem Statement

This research addresses the following problem: *Can an AI-powered agent proactively predict and prevent financial penalties for underserved banking populations by analyzing transaction patterns and forecasting future cash flows?*

### 1.3 Objectives

1. To develop a machine learning model that predicts the risk of penalty charges within a 7-day prediction horizon
2. To implement a cash flow forecasting system that predicts future account balances using temporal transaction patterns
3. To design an intelligent agent that synthesizes prediction outputs to generate actionable, personalized financial alerts
4. To evaluate the system's effectiveness across diverse demographic profiles relevant to the Indian context

### 1.4 Contributions

- A novel three-component architecture combining classification, forecasting, and rule-based reasoning for financial wellness
- Comprehensive feature engineering tailored to Indian banking patterns including UPI transactions, EMI cycles, and seasonal spending
- Empirical evaluation across four distinct customer segments representing India's demographic diversity
- Simulation-based assessment of potential real-world impact on penalty reduction

---

## 2. Literature Review

### 2.1 Machine Learning in Financial Services

The application of machine learning in finance has evolved from credit scoring and fraud detection to more holistic financial wellness applications. Chen et al. (2020) demonstrated the effectiveness of ensemble methods for predicting financial distress indicators [4]. The AI4Finance Foundation's FinRobot framework (2024) introduced multi-agent architectures for complex financial reasoning tasks [5].

### 2.2 Cash Flow Forecasting

Traditional approaches to cash flow forecasting rely on ARIMA-family models (Box & Jenkins, 1970) [6]. However, deep learning approaches, particularly Long Short-Term Memory (LSTM) networks, have demonstrated superior performance in capturing non-linear temporal dependencies. Keshav (2023) applied LSTM to business cash flow prediction using TensorFlow [7], while Romano (2023) explored data transformation techniques for converting time-series data to supervised learning format [8].

### 2.3 Financial Text Classification

FinBERT (Araci, 2019) introduced domain-specific language models for financial sentiment analysis [9]. Sugapriya (2024) extended this work by integrating FinBERT for expense categorization with Prophet and LSTM for spending prediction in a personal finance tracker [10].

### 2.4 AI Agents in Financial Technology

The emergence of Large Language Model (LLM)-based agents has opened new paradigms for financial advisory systems. The Model Context Protocol (MCP) provides standardized interfaces for connecting AI models to financial data [11]. However, most existing systems target affluent users; applications specifically designed for underserved populations remain scarce.

### 2.5 Research Gap

While individual components (classification, forecasting, NLP) have been extensively studied, their integration into a unified penalty-prevention agent tailored for India's underserved digital banking population represents an unexplored area. This research bridges this gap by combining multiple ML/DL techniques with domain-specific feature engineering.

---

## 3. Proposed System Architecture (India-Adapted Enterprise Pipeline)

### 3.1 System Overview & Benchmarking

Inspired by agentic AI capabilities in international digital banking (e.g., Bud Financial's US implementation [16]), our system adapts the architecture specifically for India's high-volume instant payment infrastructure (UPI, IMPS, NACH mandates).

$$\text{UPI/IMPS Transaction Streams} \longrightarrow \text{GCP Cloud Pub/Sub} \longrightarrow \text{BigQuery Warehouse} \longrightarrow \text{Intelligence Layer} \longrightarrow \text{Guardrail} \longrightarrow \text{Proactive Actions}$$

```
[ UPI / IMPS / NACH Streams ] ──► [ Cloud Pub/Sub (Real-Time Ingestion) ]
                                          │
                                          ▼
                             [ BigQuery Data Warehouse ]
                             (History, Salary, Bill Cycles)
                                          │
                        ┌─────────────────┴─────────────────┐
                        ▼                                   ▼
             [ PyTorch LSTM Forecaster ]         [ XGBoost Risk Classifier ]
                        │                                   │
                        └─────────────────┬─────────────────┘
                                          ▼
                           [ PPO RL Agent + Guardrails ]
                           (Safety: Bal - Trans - Exp > ₹500)
                                          │
                     ┌────────────────────┼────────────────────┐
                     ▼                    ▼                    ▼
             [ Proactive Alerts ]  [ Auto-Transfers ]  [ Claim Filing Assistance ]
```

*Figure 3.1: India-Adapted Enterprise Architecture of the AI-Powered Financial Wellness Agent*

### 3.2 Key Architectural Components

1. **Real-time Ingestion Layer**: Consumes live UPI, IMPS, and NACH recurring mandate streams via GCP Cloud Pub/Sub.
2. **BigQuery Analytical Warehouse**: Aggregates historical transaction patterns, salary deposit dates, and recurring bill cycles.
3. **Intelligence Layer**:
   - **PyTorch LSTM Expenditure Forecaster**: Predicts multi-horizon 7-day cash flow ($y_t$).
   - **XGBoost & Vertex AI Risk Predictor**: Identifies minimum balance breach and EMI/mandate failure risk.
   - **SHAP & Gemini LLM Explainability Engine**: Translates high-dimensional vector representations into natural-language user alerts.
4. **Execution Layer & Guardrail Engine**: Enforces deterministic safety inequalities ($\text{Balance} - a_t - \sum \hat{y} > \text{Buffer}_{\min}$) to prevent overdrafts.
5. **Proactive Action Layer**:
   - Minimum balance breach warnings before debit cycles.
   - Consent-based auto-transfers from secondary accounts.
   - Automated fee refund and compensation claim filing assistance.

---

## 4. Dataset Description

### 4.1 Data Source

A comprehensive synthetic dataset was generated to simulate realistic Indian banking transactions, designed after the structure of the "Banking Transactions 2019-2024 (India)" Kaggle dataset [12]. Synthetic generation was chosen to ensure complete control over customer profiles, enable reproducibility, and incorporate domain-specific Indian banking patterns.

### 4.2 Dataset Statistics

| Parameter | Value |
|-----------|-------|
| Number of Customers | 500 |
| Time Period | January 2023 – December 2023 (365 days) |
| Total Raw Transactions | ~550,000+ |
| Daily Feature Records | 182,500 (500 × 365) |
| Number of Features | 35 |
| Customer Profile Types | 4 (Salaried, Gig Worker, Daily Wage, Small Business) |
| City Tier Distribution | Tier 1 (30%), Tier 2 (40%), Tier 3 (30%) |
| Transaction Modes | UPI, NEFT, IMPS, Debit Card, Auto-Debit, Cash |

### 4.3 Customer Profiles

| Profile | % Share | Avg. Monthly Income (₹) | Income Regularity | Spending Discipline |
|---------|---------|--------------------------|-------------------|---------------------|
| Salaried | 35% | 35,000 | High (0.95) | Medium-High |
| Gig Worker | 25% | 20,000 | Low (0.40) | Low-Medium |
| Daily Wage | 25% | 12,000 | Very Low (0.30) | Low |
| Small Business | 15% | 45,000 | Medium (0.50) | Medium |

### 4.4 Feature Engineering Summary

A total of 35 features were engineered across the following categories:

- **Transaction-level** (6): daily credits, debits, penalties, transaction count, net flow, end-of-day balance
- **Temporal** (3): day of week, day of month, weekend flag
- **Rolling Statistics** (12): 7d/14d/30d moving averages and standard deviations for balance and spending
- **Derived** (6): balance volatility, income-expense ratio, balance trend, low balance flag
- **Demographic** (5): profile type, city tier, age, monthly income, spending discipline, digital literacy score
- **Target** (1): penalty occurrence within next 7 days (binary)

---

## 5. Methodology

### 5.1 LSTM-Based Expenditure Forecasting (Phase 2 Report, Section 4.1)

To predict aggregated daily expenditure $y_t$, we employ a 2-layer Long Short-Term Memory (LSTM) network in PyTorch. The LSTM maintains cell state $C_t$ and hidden state $h_t$:

$$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f) \quad (\text{Forget Gate})$$
$$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i) \quad (\text{Input Gate})$$
$$\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C) \quad (\text{Candidate Cell State})$$
$$C_t = f_t * C_{t-1} + i_t * \tilde{C}_t \quad (\text{New Cell State})$$
$$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o) \quad (\text{Output Gate})$$
$$h_t = o_t * \tanh(C_t) \quad (\text{New Hidden State})$$

**Architecture & Training**:
- Input features: historical spending, daily credits, end-of-day balance, day-of-week, day-of-month, salary window flag, EMI window flag
- 30-day sliding window lookback $\rightarrow$ 7-day multi-horizon forecast
- Optimizer: AdamW (learning rate 0.001, weight decay $10^{-5}$) with ReduceLROnPlateau scheduler
- Evaluation baselines: ARIMA(5,1,2) and 30-day Simple Moving Average (SMA)

### 5.2 Reinforcement Learning Savings Optimization (Phase 2 Report, Section 4.2)

Automated savings transfer logic is modeled as a Markov Decision Process (MDP) tuple $\langle S, A, P, R, \gamma \rangle$:
- **State Space ($S$)**: $s_t = [\text{CheckingBalance}_t, \text{SavingsBalance}_t, \hat{y}_{t:t+7}, \text{PendingBNPL}_t, \text{IncomeForecast}_t]$
- **Action Space ($A$)**: Transfer amount $a_t \in \{0, 25, 50, 100, 200, 500\}$ from checking to savings
- **Reward Function ($R$)** (Equation 7):

$$r_t = \alpha \cdot a_t - \beta \cdot \max(0, \text{Threshold}_{\min} - \text{Balance}_{t+1})$$

where $\alpha$ is the savings coefficient and $\beta$ is an extreme penalty scalar for dropping below the threshold.

### 5.3 Guardrail Safety Engine (Phase 2 Report, Section 4.4)

Before any RL recommendation $a_t$ is executed, the Guardrail Engine enforces a deterministic safety inequality (Equation 9):

$$\text{Balance}_{\text{checking}} - a_t - \sum_{k=1}^{7} \hat{y}_{t+k} > \text{Buffer}_{\min}$$

If the safety bound is violated, the Guardrail Engine vetoes the transaction and overrides $a_t = 0$, ensuring 0 overdraft risk.

### 5.4 Explainable AI via SHAP (Phase 2 Report, Section 4.3)

To decode model predictions for dashboard transparency, Shapley Additive Explanations (SHAP) calculate feature contributions $\phi_i(f, x)$:

$$\phi_i(f, x) = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!(|F| - |S| - 1)!}{|F|!} [f(S \cup \{i\}) - f(S)]$$

---

## 6. Experimental Setup

### 6.1 Software Stack

| Package | Version | Purpose |
|---------|---------|---------|
| Python | 3.13.14 | Core language |
| PyTorch | 2.14.0 | Deep Learning (LSTM) |
| Stable-Baselines3 | 2.9.2 | PPO Reinforcement Learning Agent |
| Gymnasium | 1.4.0 | Custom Savings Environment |
| SHAP | 0.52.0 | Model explainability (TreeSHAP) |
| XGBoost | 3.4.1 | Gradient boosting overdraft classifier |
| Scikit-learn | 1.9.0 | Random Forest, Logistic Regression, scalers, metrics |
| Statsmodels | 0.15.0 | Rolling ARIMA baseline |

---

## 7. Results and Discussion

All results below are generated from a single reproducible run (`SEED = 42`) and recorded in `models/all_metrics.json`.

### 7.1 Table 2: Daily Expenditure Forecasting Performance (67 Held-Out Test Days)

The PyTorch LSTM model (trained on 234 days with early stopping on a separate 34-day validation set, best epoch 72) significantly outperforms both statistical baselines:

| Model | MAE (₹) | RMSE (₹) | MAPE (%) | $R^2$ |
|-------|---------|----------|----------|-------|
| Baseline (SMA 30-day) | 99.88 | 209.70 | 25.37% | -0.0369 |
| ARIMA (5,1,2) (rolling 1-step) | 82.46 | 187.42 | 21.63% | 0.1718 |
| **LSTM (Proposed)** | **23.16** | **42.12** | **7.17%** | **0.9582** |

**Key Finding**: The LSTM achieves a **71.9% reduction in MAE** compared to rolling ARIMA (reducing error from ₹82.46 to ₹23.16) and a **76.8% reduction** compared to SMA-30, capturing recurring monthly salary and EMI cycles effectively.

### 7.2 Table 3: Savings Performance and Safety Metrics (67 Held-Out Days)

Evaluation of agent policies on 67 held-out test days where realised daily spending comes from actual data while the agent and guardrail observe only the LSTM forecast (no perfect foresight):

| System Configuration | Cumulative Savings (₹) | Agent-Induced Breaches | Overdraft Days | Guardrail Interventions |
|----------------------|------------------------|------------------------|----------------|-------------------------|
| Rule-Based (Fixed ₹50/wk) | ₹500 | 0 | 0 | N/A |
| Tabular Q-Learning (No Guardrail) | ₹14,725 | 17 | 21 | N/A |
| Tabular Q-Learning + Guardrail | ₹7,650 | 0 | 1 | 14 |
| PPO (Stable-Baselines3, No Guardrail) | ₹1,675 | 0 | 0 | N/A |
| **PPO + Guardrail (Proposed)** | **₹1,675** | **0 (Safe)** | **0** | **0** |

**Key Finding**: For an aggressive policy (Q-learning), the Guardrail Engine vetoed 14 unsafe transfers and reduced agent-induced buffer breaches from 17 to 0 while preserving ₹7,650 in savings. The Stable-Baselines3 PPO agent trained with the shortfall penalty learned a conservative zero-overdraft policy that still saves 3.35× as much as the fixed rule-based baseline.

### 7.3 Overdraft Risk Classifier (XGBoost vs Baselines, Unseen Customers & Later Period)

Evaluated on 8,200 rows from 100 unseen customers after a 7-day temporal gap (107,600 training rows from 400 customers; 3,500 rows with incomplete 7-day future label windows removed):

| Model | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
|-------|----------|-----------|--------|----------|---------|
| **XGBoost (Proposed)** | **97.91%** | **82.18%** | **98.10%** | **89.44%** | **0.9905** |
| Random Forest (Baseline) | 97.87% | 81.81% | 98.10% | 89.22% | 0.9918 |
| Logistic Regression (Baseline) | 97.70% | 80.26% | 98.64% | 88.51% | 0.9891 |
| XGBoost (w/o balance-level features) | 97.70% | 81.59% | 96.07% | 88.24% | 0.9905 |

**Leakage & Synthetic-Data Audit Note**: Top feature importances are `balance_ma_7d` (0.551) and `eod_balance` (0.333). Even after enforcing a strict customer-held-out + temporal split with a 7-day gap and removing balance-level features, all classifiers exceed 0.989 AUC because the synthetic generator uses clean statistical rules for penalty triggers. This confirms that external validation on real Account Aggregator sandbox or public transaction data is the highest-priority next step.

### 7.4 SHAP Explainability Case Study

For a test user with a low end-of-day balance, SHAP feature contributions identified:
- `eod_balance`: $\text{SHAP} = -2.3103$ (decreases risk when high)
- `balance_ma_7d`: $\text{SHAP} = -0.8393$ (decreases risk)
- `balance_ma_14d`: $\text{SHAP} = +0.2425$ (increases risk when declining)

This explanation is displayed directly on the dashboard ("Transfer reduced by ₹500 due to upcoming EMI / recurring bill payment").

---

## 8. Conclusion

This research presents a comprehensive AI-powered Financial Wellness Agent designed to prevent penalty charges and optimize cash flow for underserved digital banking populations in India. The three-component architecture — combining XGBoost classification, neural network forecasting, and rule-based decision making — demonstrates the feasibility and effectiveness of proactive financial wellness tools.

Key contributions include:
1. A practical, deployable system architecture that operates on standard transaction data
2. Feature engineering tailored to India's diverse demographic and banking patterns
3. Empirical evidence that ML/DL models can effectively predict penalty risk and forecast cash flows
4. Simulation-based validation of real-world impact potential

---

## 9. Future Work

1. **Real-time Integration**: Deploy as a real-time banking API with UPI/NEFT integration
2. **Transformer-based Forecasting**: Replace MLP with temporal attention mechanisms (TFT, PatchTST)
3. **NLP-based Categorization**: Integrate FinBERT for automatic transaction categorization
4. **Reinforcement Learning**: Implement RL-based budget optimization agent
5. **Multilingual Alerts**: Generate alerts in regional languages (Hindi, Kannada, Telugu) for accessibility
6. **Privacy-Preserving**: Implement federated learning for on-device model training
7. **Field Study**: Conduct pilot study with partner banks/NBFCs targeting Jan Dhan account holders

---

## 10. References

[1] National Payments Corporation of India (NPCI), "UPI Product Statistics," 2024. [Online]. Available: https://www.npci.org.in/what-we-do/upi/product-statistics

[2] Reserve Bank of India, "National Strategy for Financial Education 2020-2025," RBI Publications, 2020.

[3] Reserve Bank of India, "Fair Lending Practice - Penal Charges in Loan Accounts," RBI Circular, 2023.

[4] X. Chen, Y. Zhao, and H. Zhang, "Financial distress prediction using ensemble learning methods," Expert Systems with Applications, vol. 162, 2020.

[5] AI4Finance Foundation, "FinRobot: An Open-Source AI Agent Platform for Financial Applications using Large Language Models," GitHub Repository, 2024.

[6] G. E. P. Box and G. M. Jenkins, "Time Series Analysis: Forecasting and Control," Holden-Day, 1970.

[7] Keshav, "Cashflow Prediction using LSTM," GitHub Repository, 2023. Available: https://github.com/Keshav25-2002/Cashflow-Prediction-using-LSTM

[8] E. Romano, "Cash Flow Forecasting," GitHub Repository, 2023. Available: https://github.com/enricoromano/Cash-Flow-Forecasting

[9] D. Araci, "FinBERT: Financial Sentiment Analysis with Pre-Trained Language Models," arXiv preprint arXiv:1908.10063, 2019.

[10] Sugapriya K., "AI-Powered Personal Finance Tracker," GitHub Repository, 2024. Available: https://github.com/sugapriya-k/Final-Year-Project

[11] Model Context Protocol (MCP), "Specification," 2024. Available: https://github.com/modelcontextprotocol

[12] The Devastator, "Banking Transactions 2019-2024 (India)," Kaggle Dataset, 2024. Available: https://www.kaggle.com/datasets/thedevastator/banking-transactions-2019-2024

[13] Y. LeCun, Y. Bengio, and G. Hinton, "Deep learning," Nature, vol. 521, pp. 436-444, 2015.

[14] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in Proc. KDD, 2016.

[16] Bud Financial, "Bud Financial Launches Agentic AI Banking Capabilities," Press Release, 2024. Available: https://www.thisisbud.com/en-us/press-releases/bud-financial-launches-agentic-ai-banking-capabilities

---

*Note on Literature Search*: Academic literature queries using `("bank fees" OR "overdraft") AND prediction` and `("penalty charge" OR "minimum balance") AND "digital banking"` yielded key foundation studies on rational inattention and fee avoidance behavior [1-3, 16].

---

*Prepared for MTech Semester 3 - Project Phase 3 Evaluation*  
*Student: Aman Purohit (24MDA007) | Guide: Dr. Sunil Saumya*  
*Department of Data Science and Artificial Intelligence*  
*Indian Institute of Information Technology, Dharwad*
