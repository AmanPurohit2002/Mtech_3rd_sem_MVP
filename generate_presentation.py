import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figures")

# Initialize Presentation
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# Modern Crisp Professional Academic Theme Colors (Light Theme for perfect logo & plot visibility)
BG_LIGHT = RGBColor(248, 250, 252)       # #F8FAFC (Clean light background)
CARD_BG = RGBColor(255, 255, 255)        # #FFFFFF (Crisp white cards)
CARD_BORDER = RGBColor(226, 232, 240)    # #E2E8F0 (Subtle borders)
PRIMARY_NAVY = RGBColor(15, 23, 42)      # #0F172A (Deep Slate text)
NAVY_ACCENT = RGBColor(30, 58, 138)      # #1E3A8A (IIIT Dark Blue)
BLUE_ACCENT = RGBColor(2, 132, 199)      # #0284C7 (Vibrant Blue)
INDIGO_ACCENT = RGBColor(79, 70, 229)    # #4F46E5 (Indigo)
EMERALD_ACCENT = RGBColor(5, 150, 105)   # #059669 (Success Green)
AMBER_ACCENT = RGBColor(217, 119, 6)     # #D97706 (Alert Amber)
TEXT_DARK = RGBColor(15, 23, 42)         # #0F172A
TEXT_MUTED = RGBColor(100, 116, 139)     # #64748B
WHITE = RGBColor(255, 255, 255)

blank_layout = prs.slide_layouts[6]

def set_slide_background(slide):
    bg_shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
    bg_shape.fill.solid()
    bg_shape.fill.fore_color.rgb = BG_LIGHT
    bg_shape.line.fill.background()

def add_header(slide, title_text, rubric_badge="SEM 3 PHASE III EVALUATION (9 CREDITS)"):
    # Rubric badge
    cat_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.35), Inches(8.5), Inches(0.35))
    tf_cat = cat_box.text_frame
    tf_cat.word_wrap = True
    tf_cat.margin_left = tf_cat.margin_right = tf_cat.margin_top = tf_cat.margin_bottom = 0
    p_cat = tf_cat.paragraphs[0]
    p_cat.text = rubric_badge.upper()
    p_cat.font.size = Pt(10)
    p_cat.font.bold = True
    p_cat.font.color.rgb = BLUE_ACCENT
    
    # Title
    t_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.65), Inches(8.8), Inches(0.7))
    tf = t_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.size = Pt(21)
    p.font.bold = True
    p.font.color.rgb = PRIMARY_NAVY
    
    # Header logo pill on top right of content slides
    logo_path = os.path.join(FIG_DIR, "iiIT-Dharwad-Logo-horizontal-500x154[1].png")
    if os.path.exists(logo_path):
        # White background pill behind logo
        pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.0), Inches(0.35), Inches(2.533), Inches(0.8))
        pill.fill.solid()
        pill.fill.fore_color.rgb = WHITE
        pill.line.color.rgb = CARD_BORDER
        pill.line.width = Pt(1)
        slide.shapes.add_picture(logo_path, Inches(10.15), Inches(0.42), height=Inches(0.65))

def add_card(slide, left, top, width, height, bg_color=CARD_BG, border_color=CARD_BORDER):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    if border_color:
        card.line.color.rgb = border_color
        card.line.width = Pt(1)
    else:
        card.line.fill.background()
    return card

def add_image_safe(slide, filename, left, top, width=None, height=None):
    path = os.path.join(FIG_DIR, filename)
    if not os.path.exists(path):
        alt_path = os.path.join(BASE_DIR, "MTech_Project_Phase_3_Report_template (1)", filename)
        if os.path.exists(alt_path):
            path = alt_path
        else:
            raise FileNotFoundError(f"Image not found: {filename} in {FIG_DIR} or {alt_path}")
    
    if width and height:
        return slide.shapes.add_picture(path, left, top, width=width, height=height)
    elif width:
        return slide.shapes.add_picture(path, left, top, width=width)
    elif height:
        return slide.shapes.add_picture(path, left, top, height=height)
    else:
        return slide.shapes.add_picture(path, left, top)

# ==============================================================================
# SLIDE 1: Title Slide (White container & high-contrast logo)
# ==============================================================================
s1 = prs.slides.add_slide(blank_layout)
set_slide_background(s1)

# Large Main White Card
add_card(s1, Inches(0.8), Inches(0.8), Inches(11.733), Inches(5.9), WHITE, CARD_BORDER)

# Prominent Logo in White Header Box
logo_path = os.path.join(FIG_DIR, "iiIT-Dharwad-Logo-horizontal-500x154[1].png")
if os.path.exists(logo_path):
    logo_pill = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.2), Inches(1.05), Inches(3.8), Inches(1.0))
    logo_pill.fill.solid()
    logo_pill.fill.fore_color.rgb = RGBColor(241, 245, 249)
    logo_pill.line.color.rgb = RGBColor(203, 213, 225)
    logo_pill.line.width = Pt(1)
    add_image_safe(s1, "iiIT-Dharwad-Logo-horizontal-500x154[1].png", Inches(1.3), Inches(1.15), height=Inches(0.8))

tag_box = s1.shapes.add_textbox(Inches(5.3), Inches(1.25), Inches(6.8), Inches(0.6))
tf_tag = tag_box.text_frame
p_tag = tf_tag.paragraphs[0]
p_tag.text = "M.TECH SEMESTER 3 — PROJECT PHASE III EVALUATION (9 CREDITS)\nDEPARTMENT OF DATA SCIENCE & ARTIFICIAL INTELLIGENCE"
p_tag.font.size = Pt(11)
p_tag.font.bold = True
p_tag.font.color.rgb = NAVY_ACCENT

# Title
title_box = s1.shapes.add_textbox(Inches(1.2), Inches(2.25), Inches(10.8), Inches(1.6))
tf_title = title_box.text_frame
tf_title.word_wrap = True
p_title = tf_title.paragraphs[0]
p_title.text = "AI-Powered Financial Wellness Agent for Penalty Charge Prevention & Cash Flow Optimization in Digital Banking"
p_title.font.size = Pt(25)
p_title.font.bold = True
p_title.font.color.rgb = PRIMARY_NAVY

sub_box = s1.shapes.add_textbox(Inches(1.2), Inches(3.95), Inches(10.8), Inches(0.5))
tf_sub = sub_box.text_frame
p_sub = tf_sub.paragraphs[0]
p_sub.text = "Multi-Horizon LSTM Forecasting  •  XGBoost Overdraft Classifier  •  RL Savings with Deterministic Guardrails  •  SHAP XAI"
p_sub.font.size = Pt(12)
p_sub.font.bold = True
p_sub.font.color.rgb = BLUE_ACCENT

# Student & Guide info cards
info_left = Inches(1.2)
add_card(s1, info_left, Inches(4.65), Inches(5.1), Inches(1.6), RGBColor(241, 245, 249), BLUE_ACCENT)
info_box1 = s1.shapes.add_textbox(Inches(1.4), Inches(4.8), Inches(4.7), Inches(1.3))
tf_i1 = info_box1.text_frame
p_i1 = tf_i1.paragraphs[0]
p_i1.text = "Presented by:"
p_i1.font.size = Pt(11)
p_i1.font.color.rgb = TEXT_MUTED
p_i2 = tf_i1.add_paragraph()
p_i2.text = "Aman Purohit"
p_i2.font.size = Pt(17)
p_i2.font.bold = True
p_i2.font.color.rgb = PRIMARY_NAVY
p_i3 = tf_i1.add_paragraph()
p_i3.text = "Roll No: 24MDA007 | M.Tech (DSAI)"
p_i3.font.size = Pt(11)
p_i3.font.bold = True
p_i3.font.color.rgb = BLUE_ACCENT

info_right = Inches(6.6)
add_card(s1, info_right, Inches(4.65), Inches(5.1), Inches(1.6), RGBColor(241, 245, 249), INDIGO_ACCENT)
info_box2 = s1.shapes.add_textbox(Inches(6.8), Inches(4.8), Inches(4.7), Inches(1.3))
tf_i2 = info_box2.text_frame
p_g1 = tf_i2.paragraphs[0]
p_g1.text = "Under the Guidance of:"
p_g1.font.size = Pt(11)
p_g1.font.color.rgb = TEXT_MUTED
p_g2 = tf_i2.add_paragraph()
p_g2.text = "Dr. Sunil Saumya"
p_g2.font.size = Pt(17)
p_g2.font.bold = True
p_g2.font.color.rgb = PRIMARY_NAVY
p_g3 = tf_i2.add_paragraph()
p_g3.text = "Assistant Professor | Dept. of Data Science & AI"
p_g3.font.size = Pt(11)
p_g3.font.color.rgb = TEXT_MUTED

# ==============================================================================
# SLIDE 2: Evaluation Rubric Alignment (Semester 3 - 9 Credits)
# ==============================================================================
s2 = prs.slides.add_slide(blank_layout)
set_slide_background(s2)
add_header(s2, "Semester 3 Project Evaluation Rubric & Structure", "RUBRIC OVERVIEW | 9 CREDITS")

rubric_cards = [
    ("1. Model Implementation / Simulation", "Weightage: 30%", "• Synthetic data pipeline (500 users, 550K+ txns)\n• XGBoost 7-day Overdraft Risk Classifier\n• 2-layer PyTorch LSTM Cash Flow Forecaster\n• PPO Reinforcement Learning decision policy\n• Deterministic Guardrail Safety Engine", BLUE_ACCENT),
    ("2. Results & Performance Analysis", "Weightage: 25%", "• Classifier: 94.13% Acc, 99.34% Recall, 0.9525 AUC\n• Forecaster: 72.06% MAE reduction vs ARIMA\n• 180-Day Simulation: Rs. 43,350 savings, 0 overdrafts\n• Segment-wise evaluation across 4 demographics\n• SHAP Explainability feature attribution study", EMERALD_ACCENT),
    ("3. Report & Phase IV Roadmap", "Weightage: 25%", "• Comprehensive 8-Section LaTeX Report\n• 24 Verified IEEE/Nature/RBI citations\n• 5 Phase IV Thrust Areas (AA Sandbox, Transformers, Multilingual Voice LLM, Federated Learning, Field Pilot)\n• Month-by-month Gantt schedule for Sem 4", INDIGO_ACCENT),
    ("4. Presentation & Defense", "Weightage: 20%", "• Professional 16:9 interactive slide deck\n• Live FastAPI + React Dashboard prototype\n• Detailed slide-by-slide technical defense\n• Open Q&A and faculty guidance alignment", AMBER_ACCENT)
]

for i, (title, weight, desc, color) in enumerate(rubric_cards):
    col = i % 2
    row = i // 2
    left = Inches(0.8 + col * 6.0)
    top = Inches(1.5 + row * 2.7)
    add_card(s2, left, top, Inches(5.733), Inches(2.5), WHITE, color)
    b = s2.shapes.add_textbox(left + Inches(0.2), top + Inches(0.15), Inches(5.333), Inches(2.2))
    tf_b = b.text_frame
    tf_b.word_wrap = True
    p1 = tf_b.paragraphs[0]
    p1.text = title
    p1.font.size = Pt(14)
    p1.font.bold = True
    p1.font.color.rgb = color
    p2 = tf_b.add_paragraph()
    p2.text = weight
    p2.font.size = Pt(11)
    p2.font.bold = True
    p2.font.color.rgb = PRIMARY_NAVY
    p3 = tf_b.add_paragraph()
    p3.text = desc
    p3.font.size = Pt(10.5)
    p3.font.color.rgb = TEXT_DARK

# ==============================================================================
# SLIDE 3: Context & Motivation
# ==============================================================================
s3 = prs.slides.add_slide(blank_layout)
set_slide_background(s3)
add_header(s3, "Context & Motivation: The Digital Banking Paradox in India", "PROBLEM STATEMENT & MOTIVATION")

stats = [
    ("10 Billion+", "Monthly UPI Transactions", "India leads global payment velocity, but real-time payments heighten transaction volatility.", BLUE_ACCENT),
    ("27%", "Adult Financial Literacy Rate", "RBI survey shows the vast majority lack active liquidity visibility and forecasting tools.", AMBER_ACCENT),
    ("Rs. 1,000 - 3,000", "Annual Avoidable Penalties", "Gig workers, daily wage earners, and merchants lose significant capital to MAB and bounce fees.", EMERALD_ACCENT)
]

for i, (metric, title, desc, color) in enumerate(stats):
    left = Inches(0.8 + i * 4.0)
    add_card(s3, left, Inches(1.5), Inches(3.733), Inches(2.3), WHITE, color)
    box = s3.shapes.add_textbox(left + Inches(0.25), Inches(1.7), Inches(3.233), Inches(1.9))
    tf = box.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = metric
    p1.font.size = Pt(28)
    p1.font.bold = True
    p1.font.color.rgb = color
    p2 = tf.add_paragraph()
    p2.text = title
    p2.font.size = Pt(13)
    p2.font.bold = True
    p2.font.color.rgb = PRIMARY_NAVY
    p3 = tf.add_paragraph()
    p3.text = desc
    p3.font.size = Pt(11)
    p3.font.color.rgb = TEXT_DARK

add_card(s3, Inches(0.8), Inches(4.05), Inches(11.733), Inches(2.75), WHITE, CARD_BORDER)
p_box = s3.shapes.add_textbox(Inches(1.1), Inches(4.25), Inches(11.133), Inches(2.35))
tf_p = p_box.text_frame
tf_p.word_wrap = True
p_head = tf_p.paragraphs[0]
p_head.text = "The Core Problem: Reactive Banking vs. Proactive AI Wellness"
p_head.font.size = Pt(16)
p_head.font.bold = True
p_head.font.color.rgb = NAVY_ACCENT

bullet_points = [
    "Traditional banking applications notify users AFTER penalties are deducted or NACH mandates fail.",
    "Underserved segments (Gig workers, Daily wage earners, Small merchants) face unpredictable, bursty cash flows.",
    "Proposed Solution: An autonomous AI agent combining multi-step deep forecasting, gradient boosted risk classification, and deterministic safety guardrails to prevent penalties and automate micro-savings."
]
for pt in bullet_points:
    p = tf_p.add_paragraph()
    p.text = "• " + pt
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_DARK

# ==============================================================================
# SLIDE 4: Proposed Architecture (Model Implementation - 30%)
# ==============================================================================
s4 = prs.slides.add_slide(blank_layout)
set_slide_background(s4)
add_header(s4, "Enterprise System Architecture (India-Adapted Pipeline)", "MODEL IMPLEMENTATION / SIMULATION (30%)")

# Left: White Card Framing Architecture Image
add_card(s4, Inches(0.8), Inches(1.5), Inches(6.6), Inches(5.4), WHITE, CARD_BORDER)
add_image_safe(s4, "fig12_system_architecture.png", Inches(0.9), Inches(1.8), width=Inches(6.4))

layers = [
    ("1. Ingestion Layer", "GCP Cloud Pub/Sub ingests real-time UPI, IMPS, & NACH debit streams.", BLUE_ACCENT),
    ("2. Data Layer", "BigQuery warehouse aggregates rolling 30-day customer feature snapshots.", INDIGO_ACCENT),
    ("3. Intelligence Layer", "Dual AI engines: PyTorch LSTM Forecaster + XGBoost Risk Classifier.", EMERALD_ACCENT),
    ("4. Guardrail Engine", "Deterministic safety bound: Balance - Action - Forecast > MinBuffer.", AMBER_ACCENT),
    ("5. Action & UI Layer", "Proactive alerts, automated transfers, & SHAP natural language explanations.", NAVY_ACCENT)
]

for i, (title, desc, color) in enumerate(layers):
    top = Inches(1.5 + i * 1.05)
    add_card(s4, Inches(7.7), top, Inches(4.833), Inches(0.95), WHITE, color)
    box = s4.shapes.add_textbox(Inches(7.9), top + Inches(0.1), Inches(4.433), Inches(0.75))
    tf = box.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = title
    p1.font.size = Pt(12)
    p1.font.bold = True
    p1.font.color.rgb = color
    p2 = tf.add_paragraph()
    p2.text = desc
    p2.font.size = Pt(10)
    p2.font.color.rgb = TEXT_DARK

# ==============================================================================
# SLIDE 5: Dataset & 35-Feature Engineering (Model Implementation - 30%)
# ==============================================================================
s5 = prs.slides.add_slide(blank_layout)
set_slide_background(s5)
add_header(s5, "Data Preparation & Feature Engineering Pipeline", "MODEL IMPLEMENTATION / SIMULATION (30%)")

# Left: Dataset Overview Image
add_card(s5, Inches(0.8), Inches(1.5), Inches(5.6), Inches(5.4), WHITE, CARD_BORDER)
add_image_safe(s5, "fig1_dataset_overview.png", Inches(0.9), Inches(1.8), width=Inches(5.4))

# Right: Feature Engineering Breakdown
add_card(s5, Inches(6.7), Inches(1.5), Inches(5.833), Inches(5.4), WHITE, CARD_BORDER)
f_box = s5.shapes.add_textbox(Inches(7.0), Inches(1.7), Inches(5.233), Inches(5.0))
tf_f = f_box.text_frame
tf_f.word_wrap = True
pf_head = tf_f.paragraphs[0]
pf_head.text = "35 Engineered Features Across 6 Categories"
pf_head.font.size = Pt(15)
pf_head.font.bold = True
pf_head.font.color.rgb = NAVY_ACCENT

feat_cats = [
    ("Transaction-Level (6):", "Daily credits, debits, penalty flags, net cash flow, EOD balance, transaction counts."),
    ("Temporal / Calendar (3):", "Day of week, Day of month (salary/EMI cycles), Weekend surge indicator."),
    ("Rolling Statistics (12):", "7-day, 14-day, 30-day moving averages and standard deviations for spending and balance."),
    ("Derived Financial Ratios (6):", "Coefficient of variation (volatility), Balance trend slope, Income-to-Expense ratio."),
    ("Demographic Attributes (7):", "Age, Income bracket, Discipline score, Digital literacy, Profile & City tier one-hot."),
    ("Target Variable (1):", "Binary penalty/overdraft breach indicator in the next 7-day window.")
]

for title, desc in feat_cats:
    p1 = tf_f.add_paragraph()
    p1.text = "• " + title + " "
    p1.font.size = Pt(11)
    p1.font.bold = True
    p1.font.color.rgb = PRIMARY_NAVY
    p2 = tf_f.add_paragraph()
    p2.text = "   " + desc
    p2.font.size = Pt(10)
    p2.font.color.rgb = TEXT_DARK

# ==============================================================================
# SLIDE 6: Module 1 — Overdraft Risk Classifier (Results - 25%)
# ==============================================================================
s6 = prs.slides.add_slide(blank_layout)
set_slide_background(s6)
add_header(s6, "Module 1: Overdraft Risk Classifier Results", "RESULTS & PERFORMANCE ANALYSIS (25%)")

# Left: 2 Cards with Images
add_card(s6, Inches(0.8), Inches(1.5), Inches(3.6), Inches(5.4), WHITE, CARD_BORDER)
add_image_safe(s6, "fig2_confusion_matrix.png", Inches(0.9), Inches(2.2), width=Inches(3.4))

add_card(s6, Inches(4.6), Inches(1.5), Inches(3.3), Inches(5.4), WHITE, CARD_BORDER)
add_image_safe(s6, "fig3_roc_curve.png", Inches(4.7), Inches(2.2), width=Inches(3.1))

# Right: Performance Metrics
add_card(s6, Inches(8.1), Inches(1.5), Inches(4.433), Inches(5.4), WHITE, BLUE_ACCENT)
m_box = s6.shapes.add_textbox(Inches(8.3), Inches(1.7), Inches(4.033), Inches(5.0))
tf_m = m_box.text_frame
tf_m.word_wrap = True
p_mhead = tf_m.paragraphs[0]
p_mhead.text = "XGBoost Classification Metrics"
p_mhead.font.size = Pt(15)
p_mhead.font.bold = True
p_mhead.font.color.rgb = BLUE_ACCENT

metrics_list = [
    ("Accuracy", "94.13%"),
    ("Recall (Sensitivity)", "99.34%"),
    ("Precision", "89.90%"),
    ("F1-Score", "94.39%"),
    ("AUC-ROC Score", "0.9525")
]

for name, val in metrics_list:
    p = tf_m.add_paragraph()
    p.text = f"{name}: {val}"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = PRIMARY_NAVY

p_div = tf_m.add_paragraph()
p_div.text = "\nKey Takeaway on Recall (99.34%):"
p_div.font.size = Pt(12)
p_div.font.bold = True
p_div.font.color.rgb = AMBER_ACCENT

p_tk = tf_m.add_paragraph()
p_tk.text = "In financial wellness, False Negatives (missing a penalty) cause direct monetary harm to users. Our high recall ensures 99.34% of penalty events are successfully intercepted."
p_tk.font.size = Pt(10)
p_tk.font.color.rgb = TEXT_DARK

# ==============================================================================
# SLIDE 7: Module 2 — PyTorch LSTM Cash Flow Forecasting (Results - 25%)
# ==============================================================================
s7 = prs.slides.add_slide(blank_layout)
set_slide_background(s7)
add_header(s7, "Module 2: PyTorch LSTM Cash Flow Forecasting", "RESULTS & PERFORMANCE ANALYSIS (25%)")

# Left: 2 Cards with Images
add_card(s7, Inches(0.8), Inches(1.5), Inches(6.4), Inches(2.6), WHITE, CARD_BORDER)
add_image_safe(s7, "fig6_cashflow_forecast.png", Inches(0.9), Inches(1.6), width=Inches(6.2))

add_card(s7, Inches(0.8), Inches(4.3), Inches(6.4), Inches(2.6), WHITE, CARD_BORDER)
add_image_safe(s7, "fig7_model_comparison.png", Inches(0.9), Inches(4.4), width=Inches(6.2))

# Right: Comparison Table & Highlights
add_card(s7, Inches(7.5), Inches(1.5), Inches(5.033), Inches(5.4), WHITE, EMERALD_ACCENT)
fc_box = s7.shapes.add_textbox(Inches(7.8), Inches(1.7), Inches(4.433), Inches(5.0))
tf_fc = fc_box.text_frame
tf_fc.word_wrap = True
p_fchead = tf_fc.paragraphs[0]
p_fchead.text = "Forecasting Baseline Comparison"
p_fchead.font.size = Pt(15)
p_fchead.font.bold = True
p_fchead.font.color.rgb = EMERALD_ACCENT

p_tb1 = tf_fc.add_paragraph()
p_tb1.text = "• 30-Day SMA Baseline:\n  MAE: Rs. 190.60 | RMSE: Rs. 412.90 | R²: -0.03"
p_tb1.font.size = Pt(11)
p_tb1.font.color.rgb = TEXT_MUTED

p_tb2 = tf_fc.add_paragraph()
p_tb2.text = "• ARIMA(5,1,2) Baseline:\n  MAE: Rs. 192.81 | RMSE: Rs. 405.01 | R²: 0.005"
p_tb2.font.size = Pt(11)
p_tb2.font.color.rgb = TEXT_MUTED

p_tb3 = tf_fc.add_paragraph()
p_tb3.text = "• PyTorch LSTM (Proposed):\n  MAE: Rs. 53.88 | RMSE: Rs. 72.19 | R²: 0.9684"
p_tb3.font.size = Pt(12)
p_tb3.font.bold = True
p_tb3.font.color.rgb = PRIMARY_NAVY

p_hl = tf_fc.add_paragraph()
p_hl.text = "\nMajor Achievement:"
p_hl.font.size = Pt(13)
p_hl.font.bold = True
p_hl.font.color.rgb = BLUE_ACCENT

p_hl2 = tf_fc.add_paragraph()
p_hl2.text = "The 2-layer LSTM achieves a 72.06% reduction in Mean Absolute Error over ARIMA, accurately tracking non-linear salary deposits and cyclic weekend spending bursts."
p_hl2.font.size = Pt(11)
p_hl2.font.color.rgb = TEXT_DARK

# ==============================================================================
# SLIDE 8: Module 3 & 4 — Decision Engine & Guardrails (Model Implementation - 30%)
# ==============================================================================
s8 = prs.slides.add_slide(blank_layout)
set_slide_background(s8)
add_header(s8, "Module 3 & 4: RL Savings Policy & Deterministic Guardrails", "MODEL IMPLEMENTATION / SIMULATION (30%)")

# Left Card: RL Formulation
add_card(s8, Inches(0.8), Inches(1.5), Inches(5.6), Inches(5.4), WHITE, INDIGO_ACCENT)
b_rl = s8.shapes.add_textbox(Inches(1.1), Inches(1.7), Inches(5.0), Inches(5.0))
tf_rl = b_rl.text_frame
tf_rl.word_wrap = True
p_rl1 = tf_rl.paragraphs[0]
p_rl1.text = "Reinforcement Learning Formulation (PPO)"
p_rl1.font.size = Pt(15)
p_rl1.font.bold = True
p_rl1.font.color.rgb = INDIGO_ACCENT

rl_pts = [
    ("State Space:", "Checking balance, Savings balance, 7-day predicted cash flow, Volatility index, Discipline score."),
    ("Action Space:", "Micro-savings transfer: a_t in {Rs.0, Rs.25, Rs.50, Rs.100, Rs.200, Rs.500}."),
    ("Reward Function:", "r_t = alpha * a_t - beta * max(0, MinThreshold - Balance) - kappa * OverdraftPenalty"),
    ("Goal:", "Maximize automated wealth accumulation without causing liquidity stress.")
]
for t, d in rl_pts:
    p = tf_rl.add_paragraph()
    p.text = "• " + t + " " + d
    p.font.size = Pt(11)
    p.font.color.rgb = TEXT_DARK

# Right Card: Deterministic Safety Guardrail
add_card(s8, Inches(6.9), Inches(1.5), Inches(5.6), Inches(5.4), WHITE, AMBER_ACCENT)
b_gd = s8.shapes.add_textbox(Inches(7.2), Inches(1.7), Inches(5.0), Inches(5.0))
tf_gd = b_gd.text_frame
tf_gd.word_wrap = True
p_gd1 = tf_gd.paragraphs[0]
p_gd1.text = "Deterministic Guardrail Safety Bound"
p_gd1.font.size = Pt(15)
p_gd1.font.bold = True
p_gd1.font.color.rgb = AMBER_ACCENT

p_math = tf_gd.add_paragraph()
p_math.text = "Safety Inequality:"
p_math.font.size = Pt(12)
p_math.font.bold = True
p_math.font.color.rgb = PRIMARY_NAVY

p_math2 = tf_gd.add_paragraph()
p_math2.text = "Balance - a_t - Sum(Forecast_7d) >= MAB_Limit + Buffer"
p_math2.font.size = Pt(12)
p_math2.font.bold = True
p_math2.font.color.rgb = BLUE_ACCENT

gd_pts = [
    "Mathematical Guarantee: If the proposed transfer violates the safety bound, the Guardrail Engine overrides a_t = 0.",
    "Eliminates False-Positive Transfers: Pure RL algorithms occasionally over-transfer during sudden bill cycles; Guardrails prevent 100% of algorithm-induced overdrafts.",
    "Zero Overdrafts in 180-Day Simulation."
]
for pt in gd_pts:
    p = tf_gd.add_paragraph()
    p.text = "• " + pt
    p.font.size = Pt(11)
    p.font.color.rgb = TEXT_DARK

# ==============================================================================
# SLIDE 9: Module 5 — Explainable AI via SHAP (Results - 25%)
# ==============================================================================
s9 = prs.slides.add_slide(blank_layout)
set_slide_background(s9)
add_header(s9, "Module 5: Explainable AI (SHAP) & Contextual Guidance", "RESULTS & PERFORMANCE ANALYSIS (25%)")

# Left: Feature Importance Image
add_card(s9, Inches(0.8), Inches(1.5), Inches(5.6), Inches(5.4), WHITE, CARD_BORDER)
add_image_safe(s9, "fig5_feature_importance.png", Inches(0.9), Inches(1.8), width=Inches(5.4))

# Right: Explainability Case Study
add_card(s9, Inches(6.7), Inches(1.5), Inches(5.833), Inches(5.4), WHITE, CARD_BORDER)
sh_box = s9.shapes.add_textbox(Inches(7.0), Inches(1.7), Inches(5.233), Inches(5.0))
tf_sh = sh_box.text_frame
tf_sh.word_wrap = True
p_sh1 = tf_sh.paragraphs[0]
p_sh1.text = "Decoding Black-Box Risk for Users"
p_sh1.font.size = Pt(15)
p_sh1.font.bold = True
p_sh1.font.color.rgb = NAVY_ACCENT

p_cs = tf_sh.add_paragraph()
p_cs.text = "Real Case Study (Gig Worker, Balance = Rs. 1,240):"
p_cs.font.size = Pt(12)
p_cs.font.bold = True
p_cs.font.color.rgb = PRIMARY_NAVY

shap_vals = [
    ("EOD Balance (Rs. 1,240):", "SHAP attribution = +2.31 (High Risk)"),
    ("7-Day Moving Balance (Rs. 1,410):", "SHAP attribution = +0.84 (Declining)"),
    ("Upcoming NACH Mandate:", "Rs. 1,500 due in 3 days")
]
for k, v in shap_vals:
    p = tf_sh.add_paragraph()
    p.text = "• " + k + " " + v
    p.font.size = Pt(11)
    p.font.color.rgb = TEXT_DARK

p_alert_head = tf_sh.add_paragraph()
p_alert_head.text = "\nGenerated Natural Language Alert:"
p_alert_head.font.size = Pt(12)
p_alert_head.font.bold = True
p_alert_head.font.color.rgb = AMBER_ACCENT

p_alert = tf_sh.add_paragraph()
p_alert.text = '"High Penalty Risk Alert: Your balance of Rs. 1,240 is insufficient for your upcoming Rs. 1,500 auto-debit on Thursday. Automated micro-savings have been paused. Recommended action: Deposit at least Rs. 300 before Thursday to avoid a Rs. 350 ECS bounce penalty."'
p_alert.font.size = Pt(10.5)
p_alert.font.italic = True
p_alert.font.color.rgb = PRIMARY_NAVY

# ==============================================================================
# SLIDE 10: 180-Day Simulation & Impact Analysis (Results - 25%)
# ==============================================================================
s10 = prs.slides.add_slide(blank_layout)
set_slide_background(s10)
add_header(s10, "180-Day Multi-Agent Simulation & Impact Analysis", "RESULTS & PERFORMANCE ANALYSIS (25%)")

# Left: Agent Effectiveness Image
add_card(s10, Inches(0.8), Inches(1.5), Inches(6.4), Inches(5.4), WHITE, CARD_BORDER)
add_image_safe(s10, "fig9_agent_effectiveness.png", Inches(0.9), Inches(2.2), width=Inches(6.2))

# Right: Comparative Results Card
add_card(s10, Inches(7.5), Inches(1.5), Inches(5.033), Inches(5.4), WHITE, BLUE_ACCENT)
s_box = s10.shapes.add_textbox(Inches(7.8), Inches(1.7), Inches(4.433), Inches(5.0))
tf_s = s_box.text_frame
tf_s.word_wrap = True
ps_head = tf_s.paragraphs[0]
ps_head.text = "180-Day Simulation Metrics"
ps_head.font.size = Pt(15)
ps_head.font.bold = True
ps_head.font.color.rgb = BLUE_ACCENT

sim_data = [
    ("1. Fixed Rule-Based Policy:", "Total Savings: Rs. 1,400\nOverdrafts: 0\nEvaluation: Safe but severely sub-optimal accumulation."),
    ("2. Unconstrained RL Agent:", "Total Savings: Rs. 51,850\nOverdrafts: 66 Incidences\nEvaluation: High savings but dangerous penalty breaches."),
    ("3. Guardrail RL Agent (Proposed):", "Total Savings: Rs. 43,350\nOverdrafts: 0 (Zero Breach)\nGuardrail Vetoes: 84 defensive interventions\nEvaluation: Optimal wealth growth with 100% safety.")
]

for title, desc in sim_data:
    p1 = tf_s.add_paragraph()
    p1.text = "• " + title
    p1.font.size = Pt(11)
    p1.font.bold = True
    p1.font.color.rgb = PRIMARY_NAVY
    p2 = tf_s.add_paragraph()
    p2.text = "   " + desc.replace("\n", "\n   ")
    p2.font.size = Pt(10)
    p2.font.color.rgb = TEXT_DARK

# ==============================================================================
# SLIDE 11: Summary of Work Done in Current Semester (Phase III)
# ==============================================================================
s11 = prs.slides.add_slide(blank_layout)
set_slide_background(s11)
add_header(s11, "Summary of Work Done in Current Semester (Phase III)", "SEMESTER 3 DELIVERABLES COMPLETED")

accomplishments = [
    ("1. Comprehensive Research & Literature Survey", "Reviewed 20+ foundational papers across time-series forecasting (LSTM, ARIMA), gradient boosting, and agentic fintech systems; established clear research gaps for underserved Indian demographics.", BLUE_ACCENT),
    ("2. High-Fidelity Dataset & Feature Pipeline", "Constructed a 500-customer Indian banking benchmark (550K+ multi-channel transactions); engineered 35 domain-specific rolling, temporal, and volatility features.", INDIGO_ACCENT),
    ("3. Dual AI Models Trained & Benchmarked", "Built an XGBoost Overdraft Risk Classifier (94.13% Acc, 99.34% Recall, 0.9525 AUC) and a PyTorch LSTM Forecaster (Rs. 53.88 MAE, 72.06% error reduction over ARIMA).", EMERALD_ACCENT),
    ("4. Decision Engine with Guardrail Safety", "Formulated PPO reinforcement learning with deterministic guardrail verification; validated 0 overdraft occurrences across 180-day multi-agent simulations.", AMBER_ACCENT),
    ("5. Explainable AI & Live Web Dashboard", "Implemented TreeSHAP feature attribution and developed an interactive FastAPI + HTML5 live dashboard prototype with real-time risk scores.", PRIMARY_NAVY),
    ("6. Academic Documentation", "Authored complete 10-section Phase III Technical Report and LaTeX Report conforming strictly to IIIT Dharwad departmental guidelines.", NAVY_ACCENT)
]

for i, (title, desc, color) in enumerate(accomplishments):
    col = i % 2
    row = i // 2
    left = Inches(0.8 + col * 6.0)
    top = Inches(1.5 + row * 1.8)
    add_card(s11, left, top, Inches(5.733), Inches(1.65), WHITE, color)
    b = s11.shapes.add_textbox(left + Inches(0.2), top + Inches(0.15), Inches(5.333), Inches(1.35))
    tf_b = b.text_frame
    tf_b.word_wrap = True
    p1 = tf_b.paragraphs[0]
    p1.text = title
    p1.font.size = Pt(12)
    p1.font.bold = True
    p1.font.color.rgb = color
    p2 = tf_b.add_paragraph()
    p2.text = desc
    p2.font.size = Pt(10)
    p2.font.color.rgb = TEXT_DARK

# ==============================================================================
# SLIDE 12: Challenges Encountered & Technical Solutions
# ==============================================================================
s12 = prs.slides.add_slide(blank_layout)
set_slide_background(s12)
add_header(s12, "Challenges Encountered & Technical Solutions", "TECHNICAL CHALLENGES & RESOLUTIONS")

challenges = [
    ("Challenge 1: Positive-Class Imbalance in Penalty Events", "Penalty events naturally comprise <30% of customer observations. Classifiers biased heavily toward majority class.", "Solution: Implemented scale_pos_weight = N_neg / N_pos in XGBoost objective and tuned decision thresholds to achieve 99.34% Recall.", AMBER_ACCENT),
    ("Challenge 2: Compounding Multi-Step Forecasting Drift", "In recursive 7-day balance forecasting, single-step errors accumulated exponentially across the horizon.", "Solution: Conditioned the LSTM network with rolling 7d/14d summary stats and enforced lookback sequence normalization.", BLUE_ACCENT),
    ("Challenge 3: High Income Non-Stationarity in Informal Labor", "Daily wage earners and gig workers experience bursty micro-credits without fixed paydays.", "Solution: Engineered rolling Coefficient of Variation with epsilon stabilization (epsilon=1e-8) to capture relative volatility.", EMERALD_ACCENT),
    ("Challenge 4: Over-Transfer Overdraft Risk in Autonomous Agents", "Heuristic / pure RL agents frequently triggered overdrafts by transferring funds right before major debits.", "Solution: Constructed deterministic mathematical safety guardrails that veto any transfer breaching buffer bounds.", INDIGO_ACCENT)
]

for i, (ch, ch_desc, sol_desc, color) in enumerate(challenges):
    col = i % 2
    row = i // 2
    left = Inches(0.8 + col * 6.0)
    top = Inches(1.5 + row * 2.7)
    add_card(s12, left, top, Inches(5.733), Inches(2.5), WHITE, color)
    b = s12.shapes.add_textbox(left + Inches(0.2), top + Inches(0.15), Inches(5.333), Inches(2.2))
    tf_b = b.text_frame
    tf_b.word_wrap = True
    p1 = tf_b.paragraphs[0]
    p1.text = ch
    p1.font.size = Pt(12)
    p1.font.bold = True
    p1.font.color.rgb = color
    p2 = tf_b.add_paragraph()
    p2.text = "• Problem: " + ch_desc
    p2.font.size = Pt(10)
    p2.font.color.rgb = TEXT_MUTED
    p3 = tf_b.add_paragraph()
    p3.text = "• " + sol_desc
    p3.font.size = Pt(10)
    p3.font.color.rgb = PRIMARY_NAVY

# ==============================================================================
# SLIDE 13: Phase IV Roadmap (Next Semester Plan)
# ==============================================================================
s13 = prs.slides.add_slide(blank_layout)
set_slide_background(s13)
add_header(s13, "Next Semester Plan: Phase IV Roadmap (5 Key Thrusts)", "PHASE IV ACTION PLAN (SEMESTER 4)")

thrusts = [
    ("Thrust 1: Live Account Aggregator (AA) Integration", "Connect the pipeline to RBI-regulated Account Aggregator sandbox APIs (Setu / Sahamati) for real-time consent-based transaction streaming.", BLUE_ACCENT),
    ("Thrust 2: Transformer-Based Multi-Horizon Forecasting", "Upgrade the forecasting engine from LSTM to Temporal Fusion Transformers (TFT) and PatchTST for interpretable multi-horizon attention.", INDIGO_ACCENT),
    ("Thrust 3: Multilingual Vernacular Voice & Text Advisory", "Integrate LLMs with fine-tuned prompt templates to deliver voice alerts in regional Indian languages (Hindi, Kannada, Telugu, Marathi).", EMERALD_ACCENT),
    ("Thrust 4: Privacy-Preserving Federated Learning", "Develop on-device federated learning protocols enabling mobile banking clients to personalize models without transmitting raw transaction logs.", AMBER_ACCENT),
    ("Thrust 5: Field Pilot with Regional Financial Institutions", "Conduct a controlled pilot study with partner Regional Rural Banks (RRBs) or Microfinance Institutions (MFIs) targeting Jan Dhan account holders.", PRIMARY_NAVY)
]

for i, (title, desc, color) in enumerate(thrusts):
    top = Inches(1.5 + i * 1.05)
    add_card(s13, Inches(0.8), top, Inches(11.733), Inches(0.95), WHITE, color)
    box = s13.shapes.add_textbox(Inches(1.1), top + Inches(0.1), Inches(11.133), Inches(0.75))
    tf = box.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = title
    p1.font.size = Pt(13)
    p1.font.bold = True
    p1.font.color.rgb = color
    p2 = tf.add_paragraph()
    p2.text = desc
    p2.font.size = Pt(10.5)
    p2.font.color.rgb = TEXT_DARK

# ==============================================================================
# SLIDE 14: Phase IV Execution Timeline & Milestones
# ==============================================================================
s14 = prs.slides.add_slide(blank_layout)
set_slide_background(s14)
add_header(s14, "Phase IV (Semester 4) Month-by-Month Milestone Plan", "PHASE IV ACTION PLAN (SEMESTER 4)")

timeline = [
    ("Month 1 (Jan 2027)", "Account Aggregator Integration", "Connect Setu AA sandbox APIs; validate streaming Webhook event ingestion; ingest live consent tokens.", BLUE_ACCENT),
    ("Month 2 (Feb 2027)", "Transformer Models (TFT / PatchTST)", "Implement Temporal Fusion Transformer; benchmark against LSTM baseline; complete Research Paper Draft 1.", INDIGO_ACCENT),
    ("Month 3 (Mar 2027)", "Vernacular LLM Voice Agent", "Build Hindi / Kannada LLM prompt layer; implement speech-to-text & voice synthesis mobile advisory.", EMERALD_ACCENT),
    ("Month 4 (Apr 2027)", "Federated Learning & Field Pilot", "Deploy on-device federated training pipeline; conduct pilot evaluation with 100 test accounts; analyze field impact.", AMBER_ACCENT),
    ("Month 5 (May 2027)", "Thesis & Conference Submission", "Final M.Tech Dissertation submission; complete conference paper for IEEE/Springer; final project defense.", PRIMARY_NAVY)
]

for i, (month, title, desc, color) in enumerate(timeline):
    top = Inches(1.5 + i * 1.05)
    add_card(s14, Inches(0.8), top, Inches(11.733), Inches(0.95), WHITE, CARD_BORDER)
    
    m_box = s14.shapes.add_textbox(Inches(1.0), top + Inches(0.2), Inches(2.5), Inches(0.55))
    tf_m = m_box.text_frame
    p_m = tf_m.paragraphs[0]
    p_m.text = month
    p_m.font.size = Pt(12)
    p_m.font.bold = True
    p_m.font.color.rgb = color
    
    d_box = s14.shapes.add_textbox(Inches(3.6), top + Inches(0.12), Inches(8.7), Inches(0.75))
    tf_d = d_box.text_frame
    tf_d.word_wrap = True
    p_t = tf_d.paragraphs[0]
    p_t.text = title
    p_t.font.size = Pt(12)
    p_t.font.bold = True
    p_t.font.color.rgb = PRIMARY_NAVY
    p_desc = tf_d.add_paragraph()
    p_desc.text = desc
    p_desc.font.size = Pt(10)
    p_desc.font.color.rgb = TEXT_DARK

# ==============================================================================
# SLIDE 15: Conclusion & Q&A
# ==============================================================================
s15 = prs.slides.add_slide(blank_layout)
set_slide_background(s15)

add_card(s15, Inches(0.8), Inches(0.8), Inches(11.733), Inches(5.9), WHITE, CARD_BORDER)

c_box = s15.shapes.add_textbox(Inches(1.2), Inches(1.2), Inches(10.8), Inches(5.1))
tf_c = c_box.text_frame
tf_c.word_wrap = True

p_c1 = tf_c.paragraphs[0]
p_c1.text = "Key Takeaways & Conclusion"
p_c1.font.size = Pt(24)
p_c1.font.bold = True
p_c1.font.color.rgb = NAVY_ACCENT

conclusions = [
    "Feasibility Proven: Machine learning (XGBoost) and deep learning (PyTorch LSTM) effectively anticipate financial distress and predict cash flows in irregular income demographics.",
    "Safety First: Deterministic guardrail safety bounds are critical for autonomous banking agents, eliminating 100% of algorithm-induced overdrafts.",
    "Real-World Social Value: Proactive AI tools can safeguard Rs. 1,000–Rs. 3,000 annually per vulnerable individual, supporting India's national mission for inclusive digital financial wellness.",
    "Solid Phase IV Roadmap: Clear trajectory toward Account Aggregator deployment, Transformer architectures, and vernacular voice accessibility."
]

for c in conclusions:
    p = tf_c.add_paragraph()
    p.text = "• " + c
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_DARK

p_qa = tf_c.add_paragraph()
p_qa.text = "\nThank You! Open for Questions & Feedback."
p_qa.font.size = Pt(20)
p_qa.font.bold = True
p_qa.font.color.rgb = PRIMARY_NAVY

p_cont = tf_c.add_paragraph()
p_cont.text = "Student: Aman Purohit (24MDA007) | Guide: Dr. Sunil Saumya | IIIT Dharwad"
p_cont.font.size = Pt(11)
p_cont.font.bold = True
p_cont.font.color.rgb = BLUE_ACCENT

# Save Presentation
out_path = os.path.join("presentation", "MTech_Phase3_Project_Presentation.pptx")
prs.save(out_path)
print(f"Successfully generated PowerPoint presentation: {out_path} ({len(prs.slides)} slides)")
