# AI-Powered Financial Wellness Agent for Penalty Charge Prevention and Cash Flow Optimization

**M.Tech Project (Semester 3 — Phase III MVP Implementation)**  
* **Student**: Aman Purohit (Roll No: 24MDA007)  
* **Supervisor / Guide**: Dr. Sunil Saumya  
* **Institution**: Indian Institute of Information Technology Dharwad (IIIT Dharwad)  

---

## 📌 Executive Summary & Problem Statement

Millions of low-to-moderate income individuals, gig economy workers, and micro-entrepreneurs in India face severe recurring bank penalties (overdraft fees, minimum balance non-maintenance charges, and ECS/NACH bounce fees) due to cash flow volatility. 

This project implements an **end-to-end, multi-agent AI Financial Wellness System** integrating:
1. **XGBoost Classifier**: Predicts binary overdraft and penalty risk over a 7-day forward window on unseen customers and a later time period (7-day gap) with **97.91% Accuracy**, **98.10% Recall**, and **0.9905 ROC-AUC** (compared against real Random Forest and Logistic Regression baselines).
2. **PyTorch LSTM Neural Forecaster**: Predicts granular daily expenditures ($y_t$) with **₹23.16 MAE**, **₹42.12 RMSE**, and **$R^2 = 0.9582$** on 67 held-out test days (outperforming rolling ARIMA & SMA baselines).
3. **PPO Reinforcement Learning Agent (Stable-Baselines3)**: Formulates optimal daily autonomous micro-savings transfer policies ($a_t \in \{0, 25, 50, 100, 200, 500\}$) on a Gymnasium environment, benchmarked against tabular Q-learning and a fixed weekly rule.
4. **Deterministic Guardrail Safety Engine**: Enforces mathematical safety constraints ($(\text{Balance} - \text{Transfer} - \text{Predicted Spend}) \ge ₹500$) under realistic forecast error to guarantee **zero agent-induced buffer breaches**.
5. **Explainable AI (SHAP Module)**: Computes live `TreeExplainer` feature contributions for full algorithmic transparency.
6. **FastAPI & Real-Time Interactive Web Dashboard**: Web interface running live XGBoost, PyTorch LSTM, PPO, Guardrail, and SHAP inference across customer personas.

---

## 🏛️ System Architecture

```
                                  [ Open Banking / Account Aggregator API / UPI Stream ]
                                                           │
                                                           ▼
                                         [ Feature Engineering Pipeline ]
                                        (31 Rolling & Behavioral Features)
                                         /               │               \
                                        /                │                \
                                       ▼                 ▼                 ▼
                       ┌───────────────────────┐ ┌───────────────┐ ┌──────────────────────┐
                       │  PyTorch LSTM Network │ │  XGBoost XAI  │ │ PPO Savings Agent    │
                       │ 7-Day Spend Forecast  │ │ Risk Scoring  │ │ Micro-Sweep Policy   │
                       └───────────┬───────────┘ └───────┬───────┘ └──────────┬───────────┘
                                   │                     │                    │
                                   └───────────────┐     │     ┌──────────────┘
                                                   ▼     ▼     ▼
                                     ┌───────────────────────────────────┐
                                     │   Deterministic Guardrail Engine  │
                                     │  (Buffer Check: Liquidity > ₹500) │
                                     └─────────────────┬─────────────────┘
                                                       │
                                        ┌──────────────┴──────────────┐
                                        ▼                             ▼
                              [ 🛡️ VETO: Action=₹0 ]        [ 🛡️ PASS: Action=₹a_t ]
                              (High-Risk Alert to User)    (Auto-Sweep to Savings Vault)
```

---

## 📂 Repository Structure

```
Mtech_3rd_sem_MVP/
├── app.py                                # FastAPI backend server with REST APIs
├── run_all.py                            # Master automated execution pipeline
├── update_pptx.py                        # Automated PPTX presentation updater
│
├── notebooks/                            # Core Machine Learning & Simulation Scripts
│   ├── 01_data_preprocessing.py          # Synthetic data generator & 31-feature pipeline
│   ├── 02_model_training.py              # XGBoost, LSTM, ARIMA, SMA, PPO, & SHAP training
│   └── 03_results_visualization.py       # Generation of 12 publication-quality figures
│
├── static/                               # Modern Web Application Dashboard
│   └── index.html                        # Chart.js, dynamic persona simulator, SHAP explanations
│
├── data/                                 # Data Storage & SQLite Database
│   ├── financial_wellness.db             # SQLite production database
│   ├── customer_profiles.csv             # 500 heterogeneous customer demographic profiles
│   ├── raw_transactions.csv             # 306,964 transactional records (12 months)
│   └── daily_features.csv               # 182,500 engineered daily feature records (31 model features)
│
├── models/                               # Serialized Trained Model Artifacts
│   ├── xgb_overdraft_classifier.pkl      # Trained XGBoost binary classifier
│   ├── rf_penalty_classifier.pkl         # Trained Random Forest baseline classifier
│   ├── ppo_savings_agent.zip             # Trained Stable-Baselines3 PPO savings agent
│   ├── scaler_classifier.pkl             # StandardScaler for classification features
│   ├── lstm_best.pth                     # Trained PyTorch LSTM neural network weights
│   ├── scaler_lstm_features.pkl          # Feature scaler for LSTM sequence input
│   ├── scaler_lstm_target.pkl            # Target scaler for expenditure prediction
│   └── all_metrics.json                  # Single source of truth for all evaluation metrics
│
├── figures/                              # 12 Publication-Quality Charts (300 DPI)
│   ├── fig1_risk_distribution.png        # Overdraft probability distribution across profiles
│   ├── fig2_feature_importance.png       # Global feature importance ranking
│   ├── fig3_roc_pr_curves.png            # ROC and Precision-Recall evaluation curves
│   ├── fig4_confusion_matrix.png         # Normalized test confusion matrix
│   ├── fig5_lstm_vs_baselines.png        # PyTorch LSTM vs ARIMA vs SMA benchmark
│   ├── fig6_forecast_trajectories.png    # 7-day ahead expenditure forecast trajectories
│   ├── fig7_rl_savings_trajectory.png    # PPO agent cumulative savings growth
│   ├── fig8_guardrail_safety.png         # Guardrail veto activation analysis
│   ├── fig9_shap_summary.png             # SHAP beeswarm feature attribution plot
│   ├── fig10_shap_waterfall.png          # Local individual prediction explanation
│   ├── fig11_profile_comparison.png      # Cross-demographic metric comparison
│   └── fig12_system_architecture.png     # End-to-end multi-agent system diagram
│
├── diary/                                # Academic Documentation
│   └── weekly_technical_diary.md         # 12-Week comprehensive technical progress diary
│
├── presentation/                         # Presentation Assets & Speaker Notes
│   ├── presentation_guide_and_notes.md   # Slide-by-slide script, timing, & viva Q&A defense
│   └── slides.html                       # Standalone HTML slide deck
│
├── MTech_Phase3_Project_Presentation.pptx# Official 12-Slide Phase 3 PowerPoint Presentation
└── README.md                             # Comprehensive project documentation
```

---

## 📊 Key Experimental Results

All metrics below are reproduced from a single seeded run (`SEED = 42`) and stored in [`models/all_metrics.json`](models/all_metrics.json).

### 1. Overdraft & Penalty Classification (7-Day Horizon, Unseen Customers & Later Period)
Evaluated on 8,200 rows from 100 unseen customers after a 7-day temporal gap (107,600 training rows from 400 customers):

| Model | Accuracy | Recall | Precision | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression Baseline | 97.70% | 98.64% | 80.26% | 88.51% | 0.9891 |
| Random Forest Baseline | 97.87% | 98.10% | 81.81% | 89.22% | 0.9918 |
| **XGBoost (Proposed)** | **97.91%** | **98.10%** | **82.18%** | **89.44%** | **0.9905** |
| XGBoost (w/o balance-level features) | 97.70% | 96.07% | 81.59% | 88.24% | 0.9905 |

### 2. Daily Expenditure Forecasting ($y_t$, 67 Held-Out Test Days)
| Model | MAE (₹) | RMSE (₹) | MAPE (%) | $R^2$ Score |
| :--- | :---: | :---: | :---: | :---: |
| Simple Moving Average (SMA-30) | ₹99.88 | ₹209.70 | 25.37% | -0.0369 |
| ARIMA (5,1,2) (rolling 1-step) | ₹82.46 | ₹187.42 | 21.63% | 0.1718 |
| **PyTorch LSTM (Proposed)** | **₹23.16** | **₹42.12** | **7.17%** | **0.9582** |

### 3. Micro-Savings Agent & Guardrail Performance (67 Held-Out Days, Realistic Forecast Error)
| Policy | Cumulative Savings (₹) | Agent-Induced Breaches | Overdraft Days | Guardrail Vetoes |
| :--- | :---: | :---: | :---: | :---: |
| Rule-Based (Fixed ₹50/wk) | ₹500 | 0 | 0 | N/A |
| Tabular Q-Learning (No Guardrail) | ₹14,725 | 17 | 21 | N/A |
| Tabular Q-Learning + Guardrail | ₹7,650 | 0 | 1 | 14 |
| PPO (Stable-Baselines3, No Guardrail) | ₹1,675 | 0 | 0 | N/A |
| **PPO + Guardrail (Proposed)** | **₹1,675** | **0** | **0** | **0** |

* **Key Finding**: Under realistic forecast error (agent and guardrail observe only LSTM predictions while actual spending comes from held-out data), the Guardrail Engine eliminates all agent-induced buffer breaches (17 → 0 for Q-learning via 14 timely vetoes), while PPO trained with the shortfall penalty learns a conservative zero-overdraft policy yielding 3.35× the rule-based savings.

---

## 🚀 Quick Start & Installation

### Prerequisites
* Python 3.10+ (Tested on Python 3.11 & 3.13)
* Standard C/C++ compiler (for XGBoost & Torch)

### Step 1: Install Dependencies
```bash
pip install torch numpy pandas scikit-learn xgboost statsmodels shap gymnasium stable-baselines3 matplotlib seaborn fastapi uvicorn python-pptx
```

### Step 2: Run Full Automated Pipeline
To execute data regeneration, model training, metric serialization, and figure generation in one command:
```bash
python run_all.py
```

### Step 3: Launch Live Interactive Web Dashboard
```bash
python app.py
```
Open your browser and navigate to:
```
http://localhost:8000
```

---

## 🌐 Web Dashboard Features

* **Interactive Persona Switching**: Test live predictions across diverse demographic personas (*Daily Wage Worker, Gig Economy Worker, Salaried Employee, Small Business Owner*).
* **Real-time PyTorch LSTM Forecast**: Dynamic Chart.js interactive expenditure curve with the ₹500 minimum buffer line.
* **Deterministic Guardrail Inspector**: Visual badges for **PASSED** vs **VETOED** states with exact mathematical explanations.
* **Local SHAP Feature Importance**: Explains why a particular risk score was assigned in plain language.
* **Open Banking Transaction Feed**: Real-time ledger view of debits, credits, and penalty prevention history.

---

## 📖 Citation & Academic Context

```bibtex
@mastersthesis{purohit2026financialwellness,
  author       = {Aman Purohit},
  title        = {AI-Powered Financial Wellness Agent for Penalty Charge Prevention and Cash Flow Optimization},
  school       = {Indian Institute of Information Technology Dharwad},
  year         = {2026},
  note         = {M.Tech Thesis Phase III, Guided by Dr. Sunil Saumya}
}
```
