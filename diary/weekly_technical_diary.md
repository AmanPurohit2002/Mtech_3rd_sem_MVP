# Weekly Technical Diary — Semester 3, Phase 3

## MTech Project: AI-Powered Financial Wellness Agent for Penalty Charge Prevention and Cash Flow Optimization in Digital Banking

**Student Name:** [Your Name]  
**Roll Number:** [Your Roll Number]  
**Guide:** [Guide Name]  
**Institute:** Indian Institute of Information Technology, Dharwad  
**Semester:** 3 (July 2026 – November 2026)

---

## Week 1 (July 7 – July 11, 2026)

### Tasks Completed
- Reviewed Phase 2 deliverables: system architecture design and preliminary literature survey
- Met with project guide to discuss Phase 3 objectives and deliverables
- Finalized the problem statement: "AI-Powered Financial Wellness Agent for Penalty Charge Prevention and Cash Flow Optimization in Digital Banking"
- Set up development environment: Python 3.13, VS Code, Git repository initialization
- Installed core libraries: NumPy, Pandas, Scikit-learn, Matplotlib

### Challenges
- Choosing between TensorFlow and PyTorch for the forecasting module — decided to start with Scikit-learn MLP for rapid prototyping
- Finding suitable Indian banking datasets with penalty information

### Next Steps
- Conduct comprehensive literature survey on ML in fintech
- Identify and download relevant datasets from Kaggle

---

## Week 2 (July 14 – July 18, 2026)

### Tasks Completed
- Conducted literature survey on 15+ papers covering:
  - LSTM-based cash flow forecasting (Romano 2023, Keshav 2023)
  - XGBoost for financial risk prediction (Chen & Guestrin 2016)
  - FinBERT for financial NLP (Araci 2019)
  - AI agents in financial services (AI4Finance Foundation 2024)
- Reviewed Kaggle datasets:
  - Banking Transactions 2019-2024 (India) — 550K+ rows
  - India Customer Financial Profiles & Transactions
  - UPI Transactions 2024 Dataset
- Created literature survey matrix comparing approaches

### Challenges
- Limited availability of Indian banking datasets with explicit penalty/fee information
- Decided to generate synthetic data based on real-world patterns

### Next Steps
- Design the data generation pipeline
- Begin feature engineering design

---

## Week 3 (July 21 – July 25, 2026)

### Tasks Completed
- Designed synthetic data generation pipeline with 4 customer profiles:
  - Salaried (35%), Gig Worker (25%), Daily Wage (25%), Small Business (15%)
- Implemented realistic transaction patterns for each profile:
  - Salaried: Monthly salary credit, regular EMI debits
  - Gig Worker: Irregular UPI credits, variable spending
  - Daily Wage: Weekday cash/UPI income, basic spending
  - Small Business: Variable business income, bulk purchases
- Generated initial dataset: 500 customers × 365 days = 182,500 daily records

### Challenges
- Calibrating income levels and spending patterns to match real Indian demographics
- Ensuring penalty generation logic reflects actual bank policies (min balance ₹2,000-₹5,000)

### Next Steps
- Complete feature engineering module
- Implement rolling window calculations

---

## Week 4 (July 28 – August 1, 2026)

### Tasks Completed
- Implemented comprehensive feature engineering pipeline:
  - 6 transaction-level features (credits, debits, penalties, etc.)
  - 3 temporal features (day of week, month, weekend flag)
  - 12 rolling statistics (7/14/30-day windows for balance and spending)
  - 6 derived features (volatility, trend, income-expense ratio)
  - 5 demographic features
- Total: 35 features per customer-day observation
- Performed exploratory data analysis (EDA)
- Identified class imbalance in penalty labels (~30% positive)

### Challenges
- NaN values in rolling windows for initial days — handled with min_periods parameter
- Balance volatility calculation producing inf values — added epsilon (1e-8) to denominator

### Next Steps
- Begin XGBoost model implementation
- Design train/test split strategy (temporal split to avoid leakage)

---

## Week 5 (August 4 – August 8, 2026)

### Tasks Completed
- Implemented XGBoost Penalty Risk Classifier:
  - 200 estimators, max_depth=6, learning_rate=0.1
  - Class imbalance handled via scale_pos_weight
  - Temporal train/test split (80/20)
  - Feature scaling with StandardScaler
- Trained Random Forest as baseline (100 estimators, balanced class weights)
- Initial results:
  - XGBoost achieved strong AUC-ROC
  - Feature importance analysis revealed balance-related features as top predictors

### Challenges
- Overfitting on training set — resolved by tuning subsample and colsample_bytree
- Class imbalance affecting precision — scale_pos_weight helped significantly

### Next Steps
- Implement cash flow forecasting model
- Evaluate ARIMA as baseline

---

## Week 6 (August 11 – August 15, 2026)

### Tasks Completed
- Implemented Neural Network Cash Flow Forecaster:
  - MLP architecture: [64, 32, 16] with ReLU activation
  - Input: 30-day sliding window of normalized balance values
  - MinMaxScaler normalization
  - Early stopping with 15% validation fraction
- Implemented ARIMA(5,1,2) baseline model
- Implemented Simple Moving Average (30-day) baseline
- Compared all three models on test set

### Challenges
- Python 3.13 compatibility issues with TensorFlow — used Scikit-learn MLPRegressor as alternative
- ARIMA fitting warnings — handled with try/except for graceful fallback

### Next Steps
- Design the Financial Agent decision engine
- Run comprehensive model evaluation

---

## Week 7 (August 18 – August 22, 2026)

### Tasks Completed
- Designed and implemented FinancialWellnessAgent class:
  - assess_risk(): Risk scoring with 4 levels (CRITICAL/HIGH/MODERATE/LOW)
  - forecast_balance(): 7-day recursive balance prediction
  - generate_recommendations(): Actionable alert generation
  - run_simulation(): Batch evaluation on test data
- Integrated XGBoost classifier + NN forecaster into unified pipeline
- Ran initial agent simulation on test dataset

### Challenges
- Threshold tuning for risk levels — calibrated based on penalty distribution
- Multi-step forecasting error accumulation — mitigated by limiting to 7-day horizon

### Next Steps
- Generate comprehensive evaluation plots
- Begin writing technical report

---

## Week 8 (August 25 – August 29, 2026)

### Tasks Completed
- Generated 12 publication-quality figures:
  - Dataset overview (4-panel figure)
  - Confusion matrix (normal + normalized)
  - ROC curve with AUC
  - Precision-Recall curve
  - Feature importance (top 15)
  - Cash flow forecast: Actual vs Predicted (3 models)
  - Model comparison bar charts
  - Classifier comparison (XGBoost vs RF)
  - Agent effectiveness analysis (3 panels)
  - Balance patterns by profile type
  - Training loss curve
  - System architecture diagram
- All figures saved at 300 DPI for print quality

### Challenges
- Matplotlib backend issues on Windows — resolved with Agg backend
- Seaborn style compatibility — used seaborn-v0_8-darkgrid

### Next Steps
- Write technical report sections 1-5
- Prepare result tables for report

---

## Week 9 (September 1 – September 5, 2026)

### Tasks Completed
- Wrote technical report sections 1-5:
  - Abstract (200 words, 5 keywords)
  - Introduction: Background, problem statement, objectives, contributions
  - Literature Review: 5 subsections covering ML in finance, LSTM forecasting, FinBERT, AI agents, research gap
  - Proposed System Architecture: System overview, data pipeline, all 3 models, decision engine
  - Dataset Description: Data source, statistics, customer profiles, feature engineering summary
- Total: ~3,000 words so far

### Challenges
- Structuring the literature review to clearly identify the research gap
- Balancing technical depth with readability

### Next Steps
- Complete report sections 6-10
- Create presentation slides

---

## Week 10 (September 8 – September 12, 2026)

### Tasks Completed
- Completed technical report sections 6-10:
  - Methodology: Detailed description of classification, forecasting, and agent approaches
  - Experimental Setup: Hardware/software configuration, evaluation metrics
  - Results and Discussion: Model comparison, profile-specific analysis
  - Conclusion: Key contributions and limitations
  - Future Work: 7 directions including real-time integration, transformers, RL, multilingual support
  - References: 15 IEEE-formatted references
- Total report: ~5,000 words, 10 sections

### Challenges
- Formatting results tables with dynamically generated values
- Ensuring consistency between figures and text descriptions

### Next Steps
- Create presentation slides
- Final code review and testing

---

## Week 11 (September 15 – September 19, 2026)

### Tasks Completed
- Created HTML-based presentation using reveal.js:
  - 15 slides covering all key aspects
  - Embedded figures and architecture diagrams
  - Professional dark theme with gradient backgrounds
  - Speaker notes for each slide
- Conducted code review and refactoring:
  - Improved error handling in data preprocessing
  - Added comprehensive code comments
  - Ensured all scripts run end-to-end without errors
- Created run_all.py master script for one-command execution

### Challenges
- Embedding high-resolution figures in HTML slides without performance issues
- Ensuring consistent styling across all slides

### Next Steps
- Practice presentation delivery
- Prepare for Q&A session

---

## Week 12 (September 22 – September 26, 2026)

### Tasks Completed
- Final testing of complete pipeline:
  - Data preprocessing: ✓ (500 customers, 550K+ transactions)
  - Model training: ✓ (XGBoost, RF, NN, ARIMA)
  - Results visualization: ✓ (12 figures generated)
  - Technical report: ✓ (complete 10-section paper)
  - Presentation: ✓ (15 slides, ready for delivery)
- Compiled weekly technical diary
- Prepared backup of all project files
- Practice presentations (3 dry runs)

### Challenges
- Time management during final week — prioritized testing over additional features
- Ensuring all results are reproducible (fixed random seed = 42)

### Key Takeaways from the Project
1. XGBoost is highly effective for tabular financial data classification
2. Neural network forecasters outperform traditional methods for non-linear time series
3. Agent-based architectures provide a practical framework for actionable financial insights
4. Feature engineering is critical — domain knowledge drives model performance
5. Synthetic data generation is a viable approach when real data is unavailable

---

*Diary completed on: September 2026*  
*Total weeks documented: 12*
