# AI-Powered Financial Wellness Agent for Penalty Charge Prevention and Cash Flow Optimization

**M.Tech Project (Semester 3 — Phase III MVP Implementation)**  
* **Student**: Aman Purohit (Roll No: 24MDA007)  
* **Supervisor / Guide**: Dr. Sunil Saumya  
* **Institution**: Indian Institute of Information Technology Dharwad (IIIT Dharwad)  

---

## 📌 Executive Summary & Problem Statement

Millions of low-to-moderate income individuals, gig economy workers, and micro-entrepreneurs in India face severe recurring bank penalties (overdraft fees, minimum balance non-maintenance charges, and ECS/NACH bounce fees) due to cash flow volatility. 

This project implements an **end-to-end, multi-agent AI Financial Wellness System** integrating:
1. **XGBoost Classifier**: Predicts binary overdraft and penalty risk over a 7-day forward window with **97.32% Accuracy** and **0.9873 ROC-AUC**.
2. **PyTorch LSTM Neural Forecaster**: Predicts granular daily expenditures ($y_t$) with **₹22.76 MAE** and **$R^2 = 0.9639$** (outperforming ARIMA & SMA baselines).
3. **PPO Reinforcement Learning Agent**: Formulates optimal daily autonomous micro-savings transfer policies ($a_t \in [0, 500]$).
4. **Deterministic Guardrail Safety Engine**: Enforces mathematical safety constraints ($(\text{Balance} - \text{Transfer} - \text{Predicted Spend}) \ge ₹500$) to guarantee **zero agent-induced penalties**.
5. **Explainable AI (SHAP Module)**: Generates human-interpretable feature contribution breakdowns for full algorithmic transparency.
6. **FastAPI & Real-Time Interactive Web Dashboard**: Production-ready web interface simulating different customer personas in real time.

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
│   ├── raw_transactions.csv             # 432,000+ transactional records (12 months)
│   └── daily_features.csv               # 182,500 engineered daily feature records
│
├── models/                               # Serialized Trained Model Artifacts
│   ├── xgb_overdraft_classifier.pkl      # Trained XGBoost binary classifier
│   ├── scaler_classifier.pkl             # StandardScaler for classification features
│   ├── lstm_best.pth                     # Trained PyTorch LSTM neural network weights
│   ├── scaler_lstm_features.pkl          # Feature scaler for LSTM sequence input
│   ├── scaler_lstm_target.pkl            # Target scaler for expenditure prediction
│   └── all_metrics.json                  # Exhaustive JSON evaluation results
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

### 1. Overdraft & Penalty Classification (7-Day Horizon)
| Model | Accuracy | Recall | Precision | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest Baseline | 95.88% | 94.20% | 76.50% | 84.43% | 0.9610 |
| **XGBoost (Proposed)** | **97.32%** | **98.07%** | **82.11%** | **89.39%** | **0.9873** |

### 2. 7-Day Expenditure Forecasting ($y_t$)
| Model | MAE (₹) | RMSE (₹) | MAPE (%) | $R^2$ Score |
| :--- | :---: | :---: | :---: | :---: |
| Simple Moving Average (SMA-30) | ₹168.42 | ₹245.10 | 28.4% | 0.6120 |
| ARIMA (5,1,2) | ₹106.71 | ₹184.32 | 18.2% | 0.7815 |
| **PyTorch LSTM (Proposed)** | **₹22.76** | **₹39.12** | **4.8%** | **0.9639** |

### 3. Micro-Savings & Guardrail Performance
* **Penalty Reduction**: **100% reduction** in overdraft occurrences during testing (0 violations with Guardrail active vs 18.4% baseline).
* **Average Autonomous Savings**: **₹1,450 – ₹4,800 per month** safely accumulated across profiles without liquidity stress.

---

## 🚀 Quick Start & Installation

### Prerequisites
* Python 3.10+ (Tested on Python 3.11 & 3.13)
* Standard C/C++ compiler (for XGBoost & Torch)

### Step 1: Install Dependencies
```bash
pip install torch numpy pandas scikit-learn xgboost statsmodels shap matplotlib seaborn fastapi uvicorn python-pptx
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
