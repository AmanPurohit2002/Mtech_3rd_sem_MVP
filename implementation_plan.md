# AI-Powered Financial Wellness Agent for Penalty Prevention & Cash Flow Optimization — MVP Plan

> **⏰ Deadline: Tomorrow morning presentation | Time available: ~8-10 hours**

## Problem Statement

*"AI-Powered Financial Wellness Agent for Penalty Charge / Overdraft Prevention and Cash Flow Optimization in Digital Banking"* — targeting underserved populations in India who lose ₹1,000–₹3,000/year in avoidable penalties.

---

## Reference Repositories & Datasets

### GitHub Repos (for code reference)
| Repo | What to take from it |
|------|---------------------|
| [Cashflow-Prediction-using-LSTM](https://github.com/Keshav25-2002/Cashflow-Prediction-using-LSTM) | LSTM model architecture for cash flow forecasting |
| [Cash-Flow-Forecasting](https://github.com/enricoromano/Cash-Flow-Forecasting) | Data transformation pipeline (time-series → supervised learning) |
| [sugapriya-k/Final-Year-Project](https://github.com/sugapriya-k/Final-Year-Project) | FinBERT expense categorization + LSTM forecasting + budget optimization |
| [AI4Finance-Foundation/FinRobot](https://github.com/AI4Finance-Foundation/FinRobot) | Agent-based financial workflows (reference for architecture diagram) |

### Kaggle Datasets
| Dataset | Purpose |
|---------|---------|
| [Banking Transactions 2019–2024 (India)](https://www.kaggle.com/datasets/thedevastator/banking-transactions-2019-2024) | **Primary dataset** — 550K+ rows of Indian retail banking transactions |
| [India Customer Financial Profiles & Transactions](https://www.kaggle.com/datasets/thedevastator/india-customer-financial-profiles-transactions) | **Secondary** — synthetic customer profiles for demographic analysis |

---

## Proposed Deliverables (mapped to evaluation rubric)

### 📊 1. Model Implementation / Simulation — 30%

We will build **3 ML/DL models** in a single Jupyter Notebook pipeline:

#### [NEW] `notebooks/01_data_preprocessing.ipynb`
- Load the Banking Transactions 2019-2024 dataset from Kaggle
- Clean, aggregate daily transactions per customer
- **Feature Engineering:**
  - `daily_balance` — running account balance
  - `balance_volatility` — rolling 7-day std deviation
  - `txn_frequency` — transactions per week
  - `days_to_next_penalty` — derived target variable
  - `balance_below_threshold` — binary flag (simulated penalty trigger)
  - `spending_category` — transaction categorization
- Train/test split (80/20)

#### [NEW] `notebooks/02_penalty_prediction_model.ipynb`
**Model 1: Penalty Risk Classifier (XGBoost/Random Forest)**
- Binary classification: Will user incur a penalty in next 7 days?
- Features: balance_volatility, txn_frequency, avg_daily_balance, spending patterns
- Metrics: Accuracy, Precision, Recall, F1-Score, AUC-ROC

**Model 2: Cash Flow Forecaster (LSTM)**
- Time-series forecasting: Predict next 30 days of cash flow
- Architecture: LSTM(64) → Dropout(0.2) → LSTM(32) → Dense(1)
- Trained on sliding window of 60 days → predict next day
- Metrics: RMSE, MAE, MAPE

#### [NEW] `notebooks/03_financial_agent.ipynb`
**Model 3: Rule-Based + ML Agent (Decision Engine)**
- Combines LSTM forecast + penalty classifier to generate alerts
- Simple agent logic:
  - IF predicted_balance < threshold within 7 days → ALERT
  - IF penalty_risk_score > 0.7 → URGENT ALERT + suggest action
  - Suggest optimal transfer amount/timing
- Demo visualization: Dashboard showing predictions + alerts

### 📈 2. Results & Performance Analysis — 25%

#### [NEW] `notebooks/04_results_analysis.ipynb`
- **Penalty Classifier Results:**
  - Confusion Matrix (heatmap)
  - ROC Curve + AUC Score
  - Precision-Recall curve
  - Feature importance plot (SHAP or built-in)
  - Classification report table
- **LSTM Forecasting Results:**
  - Actual vs Predicted cash flow plot (line chart)
  - RMSE/MAE/MAPE comparison table
  - Training loss curve
  - Residual distribution plot
- **Comparative Analysis:**
  - LSTM vs ARIMA vs Simple Moving Average comparison table
  - Ablation study: Model performance with/without key features
- **Agent Effectiveness:**
  - Simulated savings: "₹X saved per user per year by avoiding Y% of penalties"
  - Alert accuracy metrics

### 📝 3. Technical Report / Research Paper — 25%

#### [NEW] `report/technical_report.md` (Markdown → easily convert to PDF/LaTeX)
Structure:
1. **Abstract** (~200 words)
2. **Introduction** — Financial literacy gap in India, penalty burden on underserved
3. **Literature Survey** — LSTM forecasting, XGBoost classification, AI agents in fintech
4. **Proposed System Architecture** — Block diagram (Mermaid)
5. **Dataset Description** — Source, statistics, preprocessing steps
6. **Methodology**
   - Feature engineering rationale
   - Model architectures (with diagrams)
   - Agent decision logic
7. **Experimental Setup** — Hardware, software, hyperparameters
8. **Results & Discussion** — Tables + figures from notebooks
9. **Conclusion & Future Work**
10. **References** (IEEE format)

### 🎤 4. Final Presentation — 10%

#### [NEW] `presentation/slides.md`
- 12-15 slides covering:
  - Problem statement & motivation
  - Literature review summary
  - System architecture diagram
  - Dataset & preprocessing
  - Model architectures
  - Results (key charts)
  - Demo (screenshots from notebook)
  - Conclusion & future work
- Will be created as an HTML presentation using reveal.js (looks professional)

### 📓 5. Weekly Technical Diary — 10%

#### [NEW] `diary/weekly_technical_diary.md`
- 12-week diary entries (Semester 3 = ~12-14 weeks)
- Each entry: Date, Tasks Done, Challenges, Next Steps
- Covers the full project lifecycle: literature survey → implementation → testing → report

---

## Architecture Diagram (for presentation)

```
┌──────────────────────────────────────────────────┐
│           AI Financial Wellness Agent            │
├──────────────────────────────────────────────────┤
│                                                  │
│  ┌──────────┐   ┌───────────┐   ┌────────────┐  │
│  │  Kaggle   │──→│   Data    │──→│  Feature   │  │
│  │  Dataset  │   │ Cleaning  │   │ Engineering│  │
│  └──────────┘   └───────────┘   └─────┬──────┘  │
│                                       │          │
│                    ┌──────────────────┤          │
│                    ▼                  ▼          │
│           ┌──────────────┐  ┌──────────────┐    │
│           │   XGBoost    │  │    LSTM      │    │
│           │   Penalty    │  │  Cash Flow   │    │
│           │  Classifier  │  │ Forecaster   │    │
│           └──────┬───────┘  └──────┬───────┘    │
│                  │                 │             │
│                  ▼                 ▼             │
│           ┌──────────────────────────────┐      │
│           │    Decision Engine / Agent    │      │
│           │  (Rule-based + ML scoring)   │      │
│           └──────────┬───────────────────┘      │
│                      │                          │
│                      ▼                          │
│           ┌──────────────────────────────┐      │
│           │   Alerts & Recommendations   │      │
│           │  • Penalty Warning           │      │
│           │  • Optimal Transfer Timing   │      │
│           │  • Spending Insights         │      │
│           └──────────────────────────────┘      │
│                                                  │
└──────────────────────────────────────────────────┘
```

---

## Execution Timeline (Tonight → Morning)

| Time | Task | Duration |
|------|------|----------|
| 11:00 PM – 12:00 AM | Setup environment, download dataset, data preprocessing notebook | 1 hr |
| 12:00 AM – 2:00 AM | Build XGBoost penalty classifier + LSTM cash flow model | 2 hrs |
| 2:00 AM – 3:00 AM | Build agent logic + results analysis notebook | 1 hr |
| 3:00 AM – 4:30 AM | Generate all plots, performance metrics, comparison tables | 1.5 hrs |
| 4:30 AM – 6:00 AM | Write technical report | 1.5 hrs |
| 6:00 AM – 7:00 AM | Create presentation slides | 1 hr |
| 7:00 AM – 7:30 AM | Write weekly technical diary | 0.5 hr |
| 7:30 AM – 8:00 AM | Final review, test run all notebooks | 0.5 hr |

---

## User Review Required

> [!IMPORTANT]
> **Dataset Access**: You'll need to download the Kaggle dataset. Do you have a Kaggle account? If not, I can use a synthetic dataset that mimics the same structure.

> [!IMPORTANT]
> **Python Environment**: I'll need to install packages like `tensorflow/keras`, `xgboost`, `scikit-learn`, `pandas`, `matplotlib`, `seaborn`, `shap`. Should I set up a virtual environment or use your existing Python installation?

> [!WARNING]
> **GPU Availability**: LSTM training will be faster with GPU. Do you have CUDA-enabled GPU, or should I keep the model small enough for CPU training (~5-10 min)?

## Open Questions

1. **Semester duration**: How many weeks was your Sem 3? (I'll create diary entries accordingly — assuming 12 weeks for now)
2. **Guide/Supervisor name**: Should I include your guide's name in the report? If so, what's the name?
3. **Previous phases**: Since this is "Phase 3", do you have any artifacts from Phase 1 (literature survey) and Phase 2 (initial design) that I should reference or build upon?
4. **Presentation format preference**: HTML (reveal.js — looks sleek) or PowerPoint-style? Or would you prefer just a PDF?

---

## Verification Plan

### Automated Tests
- Run all 4 notebooks end-to-end without errors
- Verify model metrics are reasonable (accuracy > 75%, RMSE < reasonable threshold)
- Ensure all plots render correctly

### Manual Verification
- Review technical report for coherence and completeness
- Check presentation flow and visual quality
- Verify diary dates align with semester timeline
