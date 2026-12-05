"""
update_pptx.py
==============
Updates the M.Tech Phase 3 Presentation PPTX with the latest metrics
and figure images after model re-training.
"""

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
import json
import os
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, 'figures')
MODEL_DIR = os.path.join(BASE_DIR, 'models')

PPTX_IN = os.path.join(BASE_DIR, 'MTech_Phase3_Project_Presentation.pptx')
PPTX_OUT = os.path.join(BASE_DIR, 'MTech_Phase3_Project_Presentation.pptx')
PPTX_BACKUP = os.path.join(BASE_DIR, 'MTech_Phase3_Project_Presentation_backup.pptx')

# Load latest metrics
with open(os.path.join(MODEL_DIR, 'all_metrics.json'), 'r') as f:
    metrics = json.load(f)

xgb_m = metrics['classifier']['xgboost']
lstm_m = metrics['lstm_forecaster']
rl_m = metrics['rl_agent']

print("=" * 60)
print("  Updating PPTX with Latest Metrics and Figures")
print("=" * 60)
print(f"\n  New XGBoost: Acc={xgb_m['accuracy']:.2%}, Recall={xgb_m['recall']:.2%}, AUC={xgb_m['auc_roc']:.4f}")
print(f"  New LSTM:    MAE=Rs.{lstm_m['mae']:.2f}, RMSE=Rs.{lstm_m['rmse']:.2f}, R2={lstm_m['r2']:.4f}")
print(f"  New RL:      Savings=Rs.{rl_m['rl_with_guardrail']['savings']:,}, Vetoes={rl_m['rl_with_guardrail']['guardrail_interventions']}")

# Backup first
shutil.copy2(PPTX_IN, PPTX_BACKUP)
print(f"\n  Backup saved: {os.path.basename(PPTX_BACKUP)}")

prs = Presentation(PPTX_IN)


def replace_text_in_shape(shape, old_text, new_text):
    if not shape.has_text_frame:
        return False
    replaced = False
    for para in shape.text_frame.paragraphs:
        for run in para.runs:
            if old_text in run.text:
                run.text = run.text.replace(old_text, new_text)
                replaced = True
    return replaced


def replace_in_slide(slide, old_text, new_text):
    count = 0
    for shape in slide.shapes:
        if replace_text_in_shape(shape, old_text, new_text):
            count += 1
    return count


def replace_all_images_in_slide(slide, new_image_paths):
    pictures = []
    for shape in slide.shapes:
        if shape.shape_type == 13:
            if shape.width < Emu(2500000) and shape.top < Emu(1000000):
                continue
            pictures.append(shape)

    for i, shape in enumerate(pictures):
        if i < len(new_image_paths):
            left, top, width, height = shape.left, shape.top, shape.width, shape.height
            sp = shape._element
            sp.getparent().remove(sp)
            slide.shapes.add_picture(new_image_paths[i], left, top, width, height)
            print(f"    Replaced image {i+1} with {os.path.basename(new_image_paths[i])}")


# ============================================================
# SLIDE 6: XGBoost Results
# ============================================================
print("\n[Slide 6] Updating XGBoost Classifier Results...")
slide6 = prs.slides[5]

acc_pct = f"{xgb_m['accuracy']*100:.2f}%"
rec_pct = f"{xgb_m['recall']*100:.2f}%"
pre_pct = f"{xgb_m['precision']*100:.2f}%"
f1_pct = f"{xgb_m['f1']*100:.2f}%"
auc_val = f"{xgb_m['auc_roc']:.4f}"

old_new_slide6 = [
    ("94.13%", acc_pct),
    ("99.34%", rec_pct),
    ("89.90%", pre_pct),
    ("94.39%", f1_pct),
    ("0.9525", auc_val),
    ("18,000", f"{xgb_m['confusion_matrix'][1][1]:,}"),
    ("119", f"{xgb_m['confusion_matrix'][1][0]}"),
]

for old, new in old_new_slide6:
    n = replace_in_slide(slide6, old, new)
    if n > 0:
        print(f"    Text: '{old}' -> '{new}'")

# Remove old content images (preserve logo)
pics_s6 = [s for s in slide6.shapes if s.shape_type == 13 and not (s.width < Emu(2500000) and s.top < Emu(1000000))]
for p in pics_s6:
    p._element.getparent().remove(p._element)

fig_cm = os.path.join(FIG_DIR, 'fig2_confusion_matrix.png')
fig_roc = os.path.join(FIG_DIR, 'fig3_roc_curve.png')
if os.path.exists(fig_cm):
    slide6.shapes.add_picture(fig_cm, Inches(0.90), Inches(2.00), Inches(3.40), Inches(4.50))
    print(f"    Added fig2_confusion_matrix.png cleanly in Card 1")
if os.path.exists(fig_roc):
    slide6.shapes.add_picture(fig_roc, Inches(4.70), Inches(2.00), Inches(3.10), Inches(4.50))
    print(f"    Added fig3_roc_curve.png cleanly in Card 2")


# ============================================================
# SLIDE 7: LSTM Results
# ============================================================
print("\n[Slide 7] Updating LSTM Forecaster Results...")
slide7 = prs.slides[6]

lstm_mae = f"{lstm_m['mae']:.2f}"
lstm_rmse = f"{lstm_m['rmse']:.2f}"
lstm_r2_4 = f"{lstm_m['r2']:.4f}"
lstm_r2_3 = f"{lstm_m['r2']:.3f}"
improvement = f"{(1 - lstm_m['mae']/106.71)*100:.2f}%"

old_new_slide7 = [
    ("53.88", lstm_mae),
    ("61.33", lstm_rmse),
    ("0.9684", lstm_r2_4),
    ("0.977", lstm_r2_3),
    ("0.9770", lstm_r2_4),
    ("192.81", "106.71"),
    ("72.06%", improvement),
]

for old, new in old_new_slide7:
    n = replace_in_slide(slide7, old, new)
    if n > 0:
        print(f"    Text: '{old}' -> '{new}'")

# Remove old content images on Slide 7 (preserve logo)
pics_s7 = [s for s in slide7.shapes if s.shape_type == 13 and not (s.width < Emu(2500000) and s.top < Emu(1000000))]
for p in pics_s7:
    p._element.getparent().remove(p._element)

fig_forecast = os.path.join(FIG_DIR, 'fig6_cashflow_forecast.png')
fig_comparison = os.path.join(FIG_DIR, 'fig7_model_comparison.png')
if os.path.exists(fig_forecast):
    slide7.shapes.add_picture(fig_forecast, Inches(0.90), Inches(1.60), Inches(6.20), Inches(2.40))
    print(f"    Added fig6_cashflow_forecast.png cleanly in Top Card (no overlap)")
if os.path.exists(fig_comparison):
    slide7.shapes.add_picture(fig_comparison, Inches(0.90), Inches(4.40), Inches(6.20), Inches(2.40))
    print(f"    Added fig7_model_comparison.png cleanly in Bottom Card (no overlap)")


# ============================================================
# SLIDE 8: RL Agent + Guardrail
# ============================================================
print("\n[Slide 8] Updating RL Agent and Guardrail Results...")
slide8 = prs.slides[7]

rl_g = rl_m['rl_with_guardrail']
rl_n = rl_m['rl_no_guardrail']
rl_r = rl_m['rule_based']

old_new_slide8 = [
    ("51,850", f"{rl_n['savings']:,}"),
    ("43,350", f"{rl_g['savings']:,}"),
    ("1,400", f"{rl_r['savings']:,}"),
    ("66", f"{rl_n['overdrafts']}"),
    ("84", f"{rl_g['guardrail_interventions']}"),
]

for old, new in old_new_slide8:
    n = replace_in_slide(slide8, old, new)
    if n > 0:
        print(f"    Text: '{old}' -> '{new}'")


# ============================================================
# SLIDE 10: 180-Day Simulation
# ============================================================
print("\n[Slide 10] Updating 180-Day Simulation Results...")
slide10 = prs.slides[9]

for old, new in old_new_slide8:
    n = replace_in_slide(slide10, old, new)
    if n > 0:
        print(f"    Text: '{old}' -> '{new}'")

fig_agent = os.path.join(FIG_DIR, 'fig9_agent_effectiveness.png')
if os.path.exists(fig_agent):
    replace_all_images_in_slide(slide10, [fig_agent])


# ============================================================
# SLIDE 2: Context / Executive Summary
# ============================================================
print("\n[Slide 2] Updating Executive Summary metrics...")
slide2 = prs.slides[1]
replace_in_slide(slide2, "94.13%", acc_pct)
replace_in_slide(slide2, "99.34%", rec_pct)
replace_in_slide(slide2, "0.9525", auc_val)
replace_in_slide(slide2, "72.06%", improvement)

# ============================================================
# SLIDE 11: Summary
# ============================================================
print("\n[Slide 11] Updating Summary slide...")
slide11 = prs.slides[10]
for old, new in old_new_slide6 + old_new_slide7:
    replace_in_slide(slide11, old, new)

# ============================================================
# SLIDE 12: Technical Challenges & Solutions
# ============================================================
print("\n[Slide 12] Updating Technical Challenges slide...")
slide12 = prs.slides[11]
replace_in_slide(slide12, "99.34%", rec_pct)


# ============================================================
# Update index.html badge
# ============================================================
print("\n[index.html] Updating dashboard badge...")
index_path = os.path.join(BASE_DIR, 'static', 'index.html')
if os.path.exists(index_path):
    with open(index_path, 'r', encoding='utf-8') as f:
        html = f.read()

    old_badge = 'RMSE \u20b961.33 | R\u00b2 0.977'
    new_badge = f'RMSE \u20b9{lstm_m["rmse"]:.2f} | R\u00b2 {lstm_m["r2"]:.3f}'
    if old_badge in html:
        html = html.replace(old_badge, new_badge)
        print(f"    Badge updated")

    with open(index_path, 'w', encoding='utf-8') as f:
        f.write(html)


# ============================================================
# SAVE
# ============================================================
prs.save(PPTX_OUT)
print(f"\n  Updated PPTX saved: {os.path.basename(PPTX_OUT)}")

try:
    pptx_pres = os.path.join(BASE_DIR, 'presentation', 'MTech_Phase3_Project_Presentation.pptx')
    shutil.copy2(PPTX_OUT, pptx_pres)
    print(f"  Copied to: presentation/{os.path.basename(pptx_pres)}")
except Exception as e:
    print(f"  Notice: Could not overwrite presentation/ folder copy (file may be open in PowerPoint): {e}")

print("\n" + "=" * 60)
print("  PPTX UPDATE COMPLETE!")
print("=" * 60)
print(f"\n  Updated Metrics Summary:")
print(f"    XGBoost: Acc={acc_pct}, Recall={rec_pct}, AUC={auc_val}")
print(f"    LSTM:    MAE=Rs.{lstm_mae}, R2={lstm_r2_4}")
print(f"    RL+Guard: Savings=Rs.{rl_g['savings']:,}, Overdrafts={rl_g['overdrafts']}, Vetoes={rl_g['guardrail_interventions']}")
print(f"\n  Re-upload to Google Slides if needed.")
