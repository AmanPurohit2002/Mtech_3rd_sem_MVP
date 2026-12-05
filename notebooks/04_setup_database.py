"""
04_setup_database.py
====================
Creates SQLite database `data/financial_wellness.db` and populates tables
from processed CSV files.
"""

import sqlite3
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
DB_PATH = os.path.join(DATA_DIR, 'financial_wellness.db')

print("=" * 60)
print("Setting up SQLite Database for Financial Wellness Agent")
print("=" * 60)

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

# 1. Customer Profiles Table
print("Loading customer profiles...")
customer_df = pd.read_csv(os.path.join(DATA_DIR, 'customer_profiles.csv'))
customer_df.to_sql('customer_profiles', conn, if_exists='replace', index=False)

# 2. Raw Transactions Table
print("Loading raw transactions...")
transactions_df = pd.read_csv(os.path.join(DATA_DIR, 'raw_transactions.csv'))
transactions_df.to_sql('raw_transactions', conn, if_exists='replace', index=False)

# 3. Daily Features Table
print("Loading daily features...")
daily_df = pd.read_csv(os.path.join(DATA_DIR, 'daily_features.csv'))
daily_df.to_sql('daily_features', conn, if_exists='replace', index=False)

# Create indices for fast API queries
cursor.execute("CREATE INDEX IF NOT EXISTS idx_cust_profile ON customer_profiles(customer_id)")
cursor.execute("CREATE INDEX IF NOT EXISTS idx_txn_cust ON raw_transactions(customer_id)")
cursor.execute("CREATE INDEX IF NOT EXISTS idx_daily_cust ON daily_features(customer_id)")

conn.commit()
conn.close()

print(f"[OK] SQLite Database created successfully: {DB_PATH}")
print(f"   Size: {os.path.getsize(DB_PATH) / (1024*1024):.2f} MB")
