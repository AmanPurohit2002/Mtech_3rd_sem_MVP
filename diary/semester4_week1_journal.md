# Weekly Journal: Semester 4 (Phase IV)

## Week 1: Taking Stock and Planning the Final Semester

**Project:** AI-Powered Financial Wellness Agent for Penalty Charge Prevention and Cash Flow Optimization in Digital Banking  
**Student:** Aman Purohit (24MDA007) | **Guide:** Dr. Sunil Saumya | **Institute:** IIIT Dharwad  
**Week:** 1, [dd Mon] – [dd Mon yyyy]

---

### 1. Completed Work and Evidence

Semester 3 delivered a working end-to-end prototype. A synthetic data pipeline generates 500 customers across four personas, 306,964 transactions and 182,500 daily records with 31 engineered features. I have implemented an XGBoost penalty risk classifier (97.32% accuracy, ROC-AUC 0.9873), a PyTorch LSTM spending forecaster (MAE ₹18.64, R² 0.9685), a guardrail-protected savings agent, SHAP explanations and a FastAPI dashboard. The evidence includes trained model files, the metrics file, twelve figures, the project reports, and the Phase III presentation. However, this week's audit found that the documents quote outdated numbers and that two figures use placeholder values rather than measured results.

### 2. Remaining Work

First, the results must be made trustworthy. This means fixing random seeds, regenerating all figures, training a real Random Forest baseline, checking the classifier for data leakage, using a separate validation set for the LSTM, and simulating the guardrail with realistic forecast error. Second, the system needs validation on realistic data, a genuine PPO agent in place of the current Q-learning method, and transformer-based forecasting baselines. Finally, the research paper and dissertation remain to be written.

### 3. Critical Path

The critical path runs from a reproducible, leakage-free baseline to validation on realistic data, then improved models, frozen results, and finally writing and the defense. Access to the Account Aggregator sandbox is the most uncertain link because it depends on external approval. The voice interface, federated learning and field pilot are kept off the critical path as stretch goals.

### 4. Priorities for the Next Six Weeks

My guiding principle is credibility before novelty.

- **Week 1:** set up Git, back up the project and apply for sandbox access.
- **Week 2:** make the pipeline reproducible and correct all documents.
- **Week 3:** audit the evaluation for leakage.
- **Week 4:** validate the system on realistic data.
- **Week 5:** implement PPO and compare the models.
- **Week 6:** freeze the results, draft the paper and review progress with my guide.

Verified results must precede new features, since later chapters depend on them.

### 5. Risks

The main risks are:

- delayed sandbox access;
- weaker results after the leakage audit;
- scope creep from an ambitious roadmap;
- ethics delays for the field pilot;
- slow model training;
- loss of work.

I will reduce these risks by preparing a public fallback dataset, reporting results honestly, agreeing the scope with my guide, running a smaller usability study, using free cloud GPUs, keeping Git backups and writing continuously.
