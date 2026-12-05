# M.Tech Phase 3 Presentation Guide & Slide-by-Slide Speaker Notes

**Project Title:** AI-Powered Financial Wellness Agent for Penalty Charge Prevention & Cash Flow Optimization in Digital Banking  
**Candidate:** Aman Purohit (24MDA007), M.Tech (Data Science & AI)  
**Guide:** Dr. Sunil Saumya, Assistant Professor, Department of Data Science and AI, IIIT Dharwad  
**Evaluation:** Semester 3 (Phase III Review)

---

## 🎯 Presentation Files Overview

| Deliverable | Location | Description |
| :--- | :--- | :--- |
| **PowerPoint / Google Slides Deck** | [`presentation/MTech_Phase3_Project_Presentation.pptx`](file:///c:/Mtech_IIITDWD/Mtech_3rd_sem_MVP/presentation/MTech_Phase3_Project_Presentation.pptx) | **Native 16:9 PPTX Deck** (Upload to Google Drive $\rightarrow$ Open in Google Slides) |
| **Web Presentation** | [`presentation/slides.html`](file:///c:/Mtech_IIITDWD/Mtech_3rd_sem_MVP/presentation/slides.html) | Interactive full-screen browser presentation |
| **Root Copy** | [`MTech_Phase3_Project_Presentation.pptx`](file:///c:/Mtech_IIITDWD/Mtech_3rd_sem_MVP/MTech_Phase3_Project_Presentation.pptx) | Root copy for quick access |

---

## 🚀 How to Import into Google Slides (Takes 5 Seconds)

1. Open **[Google Drive](https://drive.google.com/)** in your browser.
2. Click **+ New** $\rightarrow$ **File upload**.
3. Select [`MTech_Phase3_Project_Presentation.pptx`](file:///c:/Mtech_IIITDWD/Mtech_3rd_sem_MVP/MTech_Phase3_Project_Presentation.pptx).
4. Double-click the uploaded file in Google Drive, and click **Open with Google Slides**.
5. *(Optional)* Click **File** $\rightarrow$ **Save as Google Slides** if you wish to edit formatting directly in the cloud.

---

## 🗣️ Slide-by-Slide Speaker Script (What to say to your Professor)

### Slide 1: Title Slide
> *"Respected Professor, good morning. Today I am presenting my M.Tech Phase-III project entitled 'AI-Powered Financial Wellness Agent for Penalty Charge Prevention and Cash Flow Optimization in Digital Banking', conducted under the guidance of Dr. Sunil Saumya at the Department of Data Science and Artificial Intelligence, IIIT Dharwad."*

### Slide 2: Context & Motivation (The Digital Banking Paradox)
> *"While India leads the world with over 10 billion monthly UPI transactions, only 27% of adults possess adequate financial literacy according to RBI. Economically vulnerable segments—such as gig delivery workers and daily wagers—suffer avoidable annual losses of Rs. 1,000 to Rs. 3,000 in minimum balance fines and auto-debit bounce penalties due to irregular cash flows. Current banking apps are purely reactive; our goal is to build an autonomous proactive agent."*

### Slide 3: Problem Statement & Phase III Objectives
> *"The core research question of Phase III is: Can an AI agent forecast cash flows, anticipate penalty risks 7 days in advance, and automate safe micro-savings? To answer this, we set four concrete milestones: synthesizing realistic Indian multi-channel transaction data, training an XGBoost risk classifier, developing a PyTorch LSTM forecaster, and designing an RL decision engine with deterministic safety guardrails."*

### Slide 4: Proposed System Architecture (India-Adapted Enterprise Pipeline)
> *"Our architecture is modeled for India's high-velocity infrastructure: streaming UPI/IMPS events pass through GCP Cloud Pub/Sub into BigQuery. The Multi-Model Intelligence layer runs dual AI engines—an LSTM for multi-horizon balance forecasting and XGBoost for risk scoring. Crucially, before any automated savings transfer is executed, our Guardrail Engine mathematically verifies that the account balance will remain safely above the minimum threshold after upcoming scheduled debits."*

### Slide 5: Data Preparation & 35-Feature Engineering
> *"To rigorously evaluate our agent, we generated a comprehensive 365-day benchmark modeled on Kaggle Indian banking distributions, spanning 500 customers across 4 distinct demographics: Salaried, Gig Workers, Daily Wagers, and Small Merchants, totaling 550,000+ transactions. We engineered 35 features capturing calendar cycles, 7-day, 14-day, and 30-day rolling liquidity statistics, and volatility ratios."*

### Slide 6: Module 1 — Overdraft Risk Classifier (XGBoost)
> *"For our penalty risk classifier, XGBoost achieved an outstanding Accuracy of 97.32%, AUC-ROC of 0.9873, a Recall of 98.07%, Precision of 82.11%, and an F1-Score of 89.39%. In financial wellness, High Recall is critical because missing a penalty event (False Negative) causes direct monetary loss to the user. Our model caught over 98% of actual penalty occurrences while maintaining high discriminatory precision."*

### Slide 7: Module 2 — PyTorch LSTM Cash Flow Forecaster
> *"For cash flow forecasting, our 2-layer PyTorch LSTM sequence model achieved a Mean Absolute Error (MAE) of Rs. 22.76, an RMSE of Rs. 39.12, and an R² of 0.9639. When benchmarked against traditional ARIMA(5,1,2) (MAE Rs. 106.71) and 30-day Moving Averages (MAE Rs. 168.42), the LSTM achieved a 78.67% reduction in prediction error, accurately tracking non-linear salary inflows and volatile weekend spending surges."*

### Slide 8: Module 3 & 4 — Decision Engine & Deterministic Guardrails
> *"Automated micro-savings is formulated as a Reinforcement Learning MDP using PPO with discrete action steps from Rs. 0 to Rs. 500 daily. However, pure RL agents risk over-transferring during sudden debit spikes. We instituted a deterministic mathematical safety inequality: Checking Balance minus Transfer minus 7-day Forecasted Debits must be greater than or equal to the Minimum Safety Buffer (Rs. 500). If violated, the Guardrail vetoes the transfer, guaranteeing zero algorithm-induced overdrafts."*

### Slide 9: Module 5 — Explainable AI (SHAP) & Contextual Guidance
> *"To ensure transparency, we compute local TreeSHAP values for every prediction. For example, for a gig worker with volatile balances, the model identifies low balance and high spending velocity as top risk drivers, automatically translating these feature attributions into plain English alerts advising the user to hold funds or deposit a specific amount before scheduled debits."*

### Slide 10: Held-Out Multi-Agent Simulation Results (67 Days, Realistic Forecast Error)
> *"In our 67-day held-out simulation—where the agent and guardrail see only the LSTM forecast while actual spending comes from held-out data—a fixed rule saved Rs. 500. An unconstrained Q-learning agent saved Rs. 14,725 but caused 17 agent-induced buffer breaches and 21 overdraft days; adding the Guardrail vetoed 14 unsafe transfers, eliminating all agent-induced breaches while preserving Rs. 7,650 in savings. Our Stable-Baselines3 PPO agent learned a conservative policy that saved Rs. 1,675 (3.35x the fixed rule) with zero overdrafts."*

### Slide 11: Summary of Work Done in Phase III
> *"To summarize Semester 3: We have successfully accomplished the literature survey, data synthesis, dual ML/DL model training, guardrail safety mathematical formulation, SHAP explainability, live FastAPI dashboard prototyping, and complete documentation in our Technical Report and LaTeX Report."*

### Slide 12: Challenges Encountered & Technical Solutions
> *"During Phase III, we tackled four key technical hurdles: severe positive-class penalty imbalance (solved via scale_pos_weight tuning), recursive multi-step forecasting drift (solved via rolling lookback feature conditioning), extreme income non-stationarity in informal gig labor (solved via epsilon-stabilized coefficient of variation), and transfer overdraft risk (solved via deterministic guardrails)."*

### Slide 13: Phase IV Roadmap (5 Key Thrust Areas for Semester 4)
> *"For Semester 4 (Phase IV), we will transition this MVP into a deployable production platform across 5 thrusts: (1) Integrating with live Account Aggregator (AA) sandbox APIs; (2) Upgrading forecasting to Temporal Fusion Transformers (TFT) and PatchTST; (3) Integrating vernacular LLM voice agents in Hindi and Kannada; (4) Designing on-device federated learning; and (5) Conducting a field pilot with a regional financial institution."*

### Slide 14: Phase IV Execution Timeline & Milestones
> *"Our Month-by-Month plan for Semester 4 is structured as: Month 1 (Jan 2027) AA sandbox API integration; Month 2 (Feb 2027) Transformer modeling and first research paper draft; Month 3 (Mar 2027) Vernacular voice LLM UI; Month 4 (Apr 2027) Federated learning and 100-user field pilot; Month 5 (May 2027) Final dissertation defense and IEEE conference submission."*

### Slide 15: Conclusion & Q&A
> *"In conclusion, this project proves that proactive AI agents can safeguard vulnerable Indian banking populations against unnecessary penalty fees while safely building savings. Thank you, and I am now open to your questions, feedback, and guidance."*

---

## 🎓 Key Viva Questions & Answers (Defense Preparation)

### Q1: What is ROC-AUC and what does 0.9905 mean?
* **Answer**: ROC-AUC stands for **Area Under the Receiver Operating Characteristic Curve**. It measures the classifier's ability to discriminate between penalty risk cases and safe cases across all probability decision thresholds. A score of **0.9905 (out of 1.0)** on unseen customers and a later time period means that for 99.05% of random pairs (one actual penalty case, one safe case), the model ranks the penalty case with a higher risk score.

### Q2: Why is Recall (98.10%) more important than Precision for this use case?
* **Answer**: In financial penalty prevention, a **False Negative** (failing to predict an overdraft) costs the user a direct monetary penalty (e.g. ₹350–₹750 bounce fee). A **False Positive** (over-cautious alert) only causes a temporary pause on automated savings with no financial loss. Hence, maximizing Recall protects the user from monetary harm.

### Q3: Why combine LSTM, XGBoost, and Guardrails instead of a single model?
* **Answer**: Each component handles a distinct mathematical modality:
  1. **PyTorch LSTM**: Sequential non-linear time-series regression for daily expense forecasting.
  2. **XGBoost**: Tabular risk classification on 31 engineered behavioral features.
  3. **PPO RL**: Sequential decision-making policy for daily savings optimization.
  4. **Guardrail Engine**: Strict deterministic safety constraint verifying $(\text{Balance} - \text{Transfer} - \text{Spend}) \ge ₹500$ to guarantee 0% AI-induced penalties.
