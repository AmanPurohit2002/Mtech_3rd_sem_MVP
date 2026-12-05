"""
run_all.py
==========
Master script to execute the complete pipeline:
1. Data Preprocessing
2. Model Training  
3. Results Visualization

Run: python run_all.py
"""

import subprocess
import sys
import os
import time

os.environ['PYTHONIOENCODING'] = 'utf-8'

SCRIPTS = [
    ('01_data_preprocessing.py', 'Data Preprocessing'),
    ('04_setup_database.py', 'Setup SQLite Database'),
    ('02_model_training.py', 'Model Training'),
    ('03_results_visualization.py', 'Results Visualization'),
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK_DIR = os.path.join(BASE_DIR, 'notebooks')

print("=" * 60)
print("AI-Powered Financial Wellness Agent - Full Pipeline")
print("=" * 60)

total_start = time.time()

for script, name in SCRIPTS:
    print(f"\n{'=' * 60}")
    print(f"RUNNING: {name} ({script})")
    print(f"{'=' * 60}\n")
    
    start = time.time()
    result = subprocess.run(
        [sys.executable, os.path.join(NOTEBOOK_DIR, script)],
        cwd=BASE_DIR,
        env={**os.environ, 'PYTHONIOENCODING': 'utf-8'}
    )
    elapsed = time.time() - start
    
    if result.returncode != 0:
        print(f"\n[WARNING] {name} exited with code {result.returncode}")
        print("Continuing with next step...")
    else:
        print(f"\n[OK] {name} completed in {elapsed:.1f}s")

total_elapsed = time.time() - total_start
print(f"\n{'=' * 60}")
print(f"PIPELINE COMPLETE! Total time: {total_elapsed:.1f}s")
print(f"{'=' * 60}")
print(f"\nOutput files:")
print(f"  Data:     data/")
print(f"  Models:   models/")
print(f"  Figures:  figures/")
print(f"  Report:   report/technical_report.md")
print(f"  Slides:   presentation/slides.html")
print(f"  Diary:    diary/weekly_technical_diary.md")
