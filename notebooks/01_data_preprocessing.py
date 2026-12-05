"""
01_data_preprocessing.py
========================
AI-Powered Financial Wellness Agent for Penalty Prevention & Cash Flow Optimization
Dataset: Synthetic Indian Banking Transactions (mimicking Kaggle Banking Transactions 2019-2024)

This script generates a realistic synthetic dataset of Indian banking transactions,
performs feature engineering, and prepares data for model training.
"""

import numpy as np
import pandas as pd
import os
import warnings
warnings.filterwarnings('ignore')

# Seed for reproducibility
np.random.seed(42)

# ============================================================
# 1. SYNTHETIC DATASET GENERATION
# ============================================================
print("=" * 60)
print("STEP 1: Generating Synthetic Indian Banking Transaction Dataset")
print("=" * 60)

NUM_CUSTOMERS = 500
DAYS = 365  # 1 year of data
START_DATE = pd.Timestamp('2023-01-01')

# Customer profiles (Indian context)
customer_profiles = []
for i in range(NUM_CUSTOMERS):
    profile_type = np.random.choice(['salaried', 'gig_worker', 'daily_wage', 'small_business'], 
                                      p=[0.35, 0.25, 0.25, 0.15])
    
    if profile_type == 'salaried':
        monthly_income = np.random.normal(35000, 10000)  # ₹25K-45K
        income_regularity = 0.95  # Very regular
        spending_discipline = np.random.uniform(0.5, 0.9)
    elif profile_type == 'gig_worker':
        monthly_income = np.random.normal(20000, 8000)   # ₹12K-28K
        income_regularity = 0.4   # Irregular
        spending_discipline = np.random.uniform(0.3, 0.7)
    elif profile_type == 'daily_wage':
        monthly_income = np.random.normal(12000, 5000)   # ₹7K-17K
        income_regularity = 0.3   # Very irregular
        spending_discipline = np.random.uniform(0.2, 0.6)
    else:  # small_business
        monthly_income = np.random.normal(45000, 20000)  # ₹25K-65K
        income_regularity = 0.5   # Somewhat irregular
        spending_discipline = np.random.uniform(0.4, 0.8)
    
    customer_profiles.append({
        'customer_id': f'CUST_{i+1:04d}',
        'profile_type': profile_type,
        'monthly_income': max(monthly_income, 5000),
        'income_regularity': income_regularity,
        'spending_discipline': spending_discipline,
        'age': np.random.randint(21, 60),
        'city_tier': np.random.choice(['Tier1', 'Tier2', 'Tier3'], p=[0.3, 0.4, 0.3]),
        'digital_literacy_score': np.random.uniform(0.2, 1.0)
    })

customer_df = pd.DataFrame(customer_profiles)
print(f"Generated {len(customer_df)} customer profiles")
print(f"Profile distribution:\n{customer_df['profile_type'].value_counts()}")

# Generate transactions
print("\nGenerating daily transactions...")

transaction_categories = {
    'credit': ['salary', 'freelance_payment', 'upi_received', 'refund', 'interest', 'govt_subsidy'],
    'debit': ['rent', 'groceries', 'utilities', 'mobile_recharge', 'emi', 'medical', 
              'education', 'transport', 'food_delivery', 'entertainment', 'shopping', 'insurance']
}

all_transactions = []

for _, customer in customer_df.iterrows():
    balance = customer['monthly_income'] * np.random.uniform(0.5, 2.0)  # Starting balance
    min_balance_required = 2000 if customer['city_tier'] == 'Tier3' else 5000  # Min balance threshold
    
    for day in range(DAYS):
        date = START_DATE + pd.Timedelta(days=day)
        day_of_month = date.day
        day_of_week = date.dayofweek
        
        # Income transactions
        if customer['profile_type'] == 'salaried' and day_of_month == 1:
            amount = customer['monthly_income'] * np.random.uniform(0.95, 1.05)
            all_transactions.append({
                'customer_id': customer['customer_id'],
                'date': date,
                'amount': round(amount, 2),
                'type': 'credit',
                'category': 'salary',
                'mode': 'NEFT',
                'balance_after': round(balance + amount, 2)
            })
            balance += amount
        elif customer['profile_type'] == 'gig_worker':
            if np.random.random() < 0.3:  # ~9 payments/month
                amount = customer['monthly_income'] / 9 * np.random.uniform(0.5, 1.5)
                all_transactions.append({
                    'customer_id': customer['customer_id'],
                    'date': date,
                    'amount': round(amount, 2),
                    'type': 'credit',
                    'category': 'freelance_payment',
                    'mode': np.random.choice(['UPI', 'IMPS', 'NEFT']),
                    'balance_after': round(balance + amount, 2)
                })
                balance += amount
        elif customer['profile_type'] == 'daily_wage':
            if day_of_week < 6 and np.random.random() < 0.7:  # Weekdays, 70% attendance
                amount = customer['monthly_income'] / 22 * np.random.uniform(0.8, 1.2)
                all_transactions.append({
                    'customer_id': customer['customer_id'],
                    'date': date,
                    'amount': round(amount, 2),
                    'type': 'credit',
                    'category': np.random.choice(['upi_received', 'freelance_payment']),
                    'mode': np.random.choice(['UPI', 'Cash']),
                    'balance_after': round(balance + amount, 2)
                })
                balance += amount
        else:  # small_business
            if np.random.random() < 0.5:
                amount = customer['monthly_income'] / 15 * np.random.uniform(0.3, 2.0)
                all_transactions.append({
                    'customer_id': customer['customer_id'],
                    'date': date,
                    'amount': round(amount, 2),
                    'type': 'credit',
                    'category': np.random.choice(['upi_received', 'freelance_payment', 'refund']),
                    'mode': np.random.choice(['UPI', 'IMPS', 'RTGS']),
                    'balance_after': round(balance + amount, 2)
                })
                balance += amount
        
        # Spending transactions (1-3 per day based on spending discipline and available liquidity)
        num_spends = np.random.poisson(max(1, int(2 * (1 - customer['spending_discipline']) + 1)))
        
        # Hard overdraft limits in Indian banking context
        overdraft_limit = -2000 if customer['profile_type'] in ['daily_wage', 'gig_worker'] else -5000

        for _ in range(num_spends):
            # If balance is already critically low or in overdraft, discretionary debit transactions decline (declined by bank or user stops spending)
            if balance <= overdraft_limit:
                continue

            category = np.random.choice(transaction_categories['debit'], 
                                          p=[0.15, 0.20, 0.08, 0.05, 0.12, 0.05, 
                                             0.05, 0.10, 0.08, 0.05, 0.05, 0.02])
            
            # Scale discretionary spending according to customer's monthly income
            inc = customer['monthly_income']
            if category == 'rent' and day_of_month == 5:
                amount = inc * np.random.uniform(0.18, 0.28)
            elif category == 'emi' and day_of_month == 10:
                amount = inc * np.random.uniform(0.10, 0.20)
            elif category == 'groceries':
                amount = np.random.uniform(50, min(800, inc * 0.04))
            elif category == 'utilities' and day_of_month == 15:
                amount = np.random.uniform(200, min(1500, inc * 0.06))
            elif category == 'mobile_recharge':
                amount = np.random.choice([199, 299, 399, 599])
            elif category == 'medical':
                amount = np.random.uniform(100, min(2000, inc * 0.08)) if np.random.random() < 0.08 else 0
            elif category == 'transport':
                amount = np.random.uniform(20, min(250, inc * 0.02))
            elif category == 'food_delivery':
                amount = np.random.uniform(80, min(400, inc * 0.03))
            elif category == 'entertainment':
                amount = np.random.uniform(50, min(600, inc * 0.03))
            elif category == 'shopping':
                amount = np.random.uniform(100, min(1500, inc * 0.05)) if np.random.random() < 0.15 else 0
            elif category == 'insurance' and day_of_month == 20:
                amount = np.random.uniform(300, min(1200, inc * 0.05))
            else:
                amount = np.random.uniform(30, min(300, inc * 0.02))
            
            # If user has insufficient funds for discretionary spend, debit is reduced/skipped
            if balance - amount < overdraft_limit and category not in ['rent', 'emi']:
                amount = max(0, balance - overdraft_limit)

            if amount > 0:
                balance -= amount
                all_transactions.append({
                    'customer_id': customer['customer_id'],
                    'date': date,
                    'amount': round(amount, 2),
                    'type': 'debit',
                    'category': category,
                    'mode': np.random.choice(['UPI', 'Debit_Card', 'NEFT', 'Auto_Debit'], 
                                               p=[0.45, 0.25, 0.15, 0.15]),
                    'balance_after': round(balance, 2)
                })
        
        # Penalty charges (when balance drops below minimum required threshold)
        if balance < min_balance_required and np.random.random() < 0.25:
            penalty = np.random.choice([250, 500, 350, 100])
            balance -= penalty
            all_transactions.append({
                'customer_id': customer['customer_id'],
                'date': date,
                'amount': round(penalty, 2),
                'type': 'penalty',
                'category': 'insufficient_balance_fee' if balance < 0 else 'min_balance_penalty',
                'mode': 'Auto_Debit',
                'balance_after': round(balance, 2)
            })

transactions_df = pd.DataFrame(all_transactions)
transactions_df['date'] = pd.to_datetime(transactions_df['date'])
transactions_df = transactions_df.sort_values(['customer_id', 'date']).reset_index(drop=True)

print(f"\nTotal transactions generated: {len(transactions_df):,}")
print(f"Date range: {transactions_df['date'].min()} to {transactions_df['date'].max()}")
print(f"\nTransaction type distribution:")
print(transactions_df['type'].value_counts())
print(f"\nPayment mode distribution:")
print(transactions_df['mode'].value_counts())


# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================
print("\n" + "=" * 60)
print("STEP 2: Feature Engineering")
print("=" * 60)

# Aggregate daily features per customer
daily_features = []

for cust_id in customer_df['customer_id'].unique():
    cust_txns = transactions_df[transactions_df['customer_id'] == cust_id].copy()
    cust_profile = customer_df[customer_df['customer_id'] == cust_id].iloc[0]
    
    # Create daily aggregation
    date_range = pd.date_range(START_DATE, START_DATE + pd.Timedelta(days=DAYS-1))
    
    for date in date_range:
        day_txns = cust_txns[cust_txns['date'] == date]
        
        credits = day_txns[day_txns['type'] == 'credit']['amount'].sum()
        debits = day_txns[day_txns['type'] == 'debit']['amount'].sum()
        penalties = day_txns[day_txns['type'] == 'penalty']['amount'].sum()
        num_txns = len(day_txns)
        
        # Get end-of-day balance
        if len(day_txns) > 0:
            eod_balance = day_txns.iloc[-1]['balance_after']
        else:
            # Use previous day's balance
            prev_txns = cust_txns[cust_txns['date'] < date]
            eod_balance = prev_txns.iloc[-1]['balance_after'] if len(prev_txns) > 0 else cust_profile['monthly_income']
        
        daily_features.append({
            'customer_id': cust_id,
            'date': date,
            'daily_credits': credits,
            'daily_debits': debits,
            'daily_penalties': penalties,
            'num_transactions': num_txns,
            'eod_balance': eod_balance,
            'net_flow': credits - debits - penalties,
            'day_of_week': date.dayofweek,
            'day_of_month': date.day,
            'is_weekend': 1 if date.dayofweek >= 5 else 0,
            'profile_type': cust_profile['profile_type'],
            'monthly_income': cust_profile['monthly_income'],
            'spending_discipline': cust_profile['spending_discipline'],
            'digital_literacy_score': cust_profile['digital_literacy_score'],
            'city_tier': cust_profile['city_tier'],
            'age': cust_profile['age']
        })

daily_df = pd.DataFrame(daily_features)

# Rolling window features
print("Computing rolling window features...")
for window in [7, 14, 30]:
    daily_df[f'balance_ma_{window}d'] = daily_df.groupby('customer_id')['eod_balance'].transform(
        lambda x: x.rolling(window, min_periods=1).mean()
    )
    daily_df[f'balance_std_{window}d'] = daily_df.groupby('customer_id')['eod_balance'].transform(
        lambda x: x.rolling(window, min_periods=1).std()
    )
    daily_df[f'spending_ma_{window}d'] = daily_df.groupby('customer_id')['daily_debits'].transform(
        lambda x: x.rolling(window, min_periods=1).mean()
    )
    daily_df[f'txn_count_{window}d'] = daily_df.groupby('customer_id')['num_transactions'].transform(
        lambda x: x.rolling(window, min_periods=1).sum()
    )

# Balance volatility (coefficient of variation)
daily_df['balance_cv_7d'] = daily_df['balance_std_7d'] / (daily_df['balance_ma_7d'].abs() + 1)
daily_df['balance_cv_30d'] = daily_df['balance_std_30d'] / (daily_df['balance_ma_30d'].abs() + 1)

# Income-to-expense ratio
daily_df['income_expense_ratio_7d'] = daily_df.groupby('customer_id')['daily_credits'].transform(
    lambda x: x.rolling(7, min_periods=1).sum()
) / (daily_df['spending_ma_7d'] * 7 + 1)

# Balance trend (slope over last 7 days)
daily_df['balance_trend_7d'] = daily_df.groupby('customer_id')['eod_balance'].transform(
    lambda x: x.rolling(7, min_periods=1).apply(lambda w: np.polyfit(range(len(w)), w, 1)[0] if len(w) > 1 else 0)
)

# Penalty flag for target variable
# Target: Will the customer face a penalty in the NEXT 7 days?
daily_df['penalty_next_7d'] = daily_df.groupby('customer_id')['daily_penalties'].transform(
    lambda x: x.rolling(7, min_periods=1).sum().shift(-7)
)
daily_df['penalty_flag'] = (daily_df['penalty_next_7d'] > 0).astype(int)

# Low balance flag
min_balance_threshold = 2000
daily_df['low_balance_flag'] = (daily_df['eod_balance'] < min_balance_threshold).astype(int)

# Encode categorical features
daily_df['profile_encoded'] = daily_df['profile_type'].map({
    'salaried': 0, 'gig_worker': 1, 'daily_wage': 2, 'small_business': 3
})
daily_df['city_encoded'] = daily_df['city_tier'].map({
    'Tier1': 0, 'Tier2': 1, 'Tier3': 2
})

# Fill NaN values
daily_df = daily_df.fillna(0)

print(f"\nDaily features dataset shape: {daily_df.shape}")
print(f"Features created: {len(daily_df.columns)}")
print(f"\nPenalty distribution (next 7 days):")
print(daily_df['penalty_flag'].value_counts(normalize=True))

# ============================================================
# 3. SAVE PROCESSED DATA
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: Saving Processed Data")
print("=" * 60)

data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
os.makedirs(data_dir, exist_ok=True)

# Save raw transactions
transactions_df.to_csv(os.path.join(data_dir, 'raw_transactions.csv'), index=False)
print(f"Saved raw_transactions.csv ({len(transactions_df):,} rows)")

# Save customer profiles
customer_df.to_csv(os.path.join(data_dir, 'customer_profiles.csv'), index=False)
print(f"Saved customer_profiles.csv ({len(customer_df)} rows)")

# Save daily features
daily_df.to_csv(os.path.join(data_dir, 'daily_features.csv'), index=False)
print(f"Saved daily_features.csv ({len(daily_df):,} rows)")

# Print dataset statistics
print("\n" + "=" * 60)
print("DATASET SUMMARY")
print("=" * 60)
print(f"Customers: {NUM_CUSTOMERS}")
print(f"Days: {DAYS}")
print(f"Total raw transactions: {len(transactions_df):,}")
print(f"Daily feature records: {len(daily_df):,}")
print(f"Number of features: {len(daily_df.columns)}")
print(f"\nFeature columns:")
for col in sorted(daily_df.columns):
    print(f"  - {col}: {daily_df[col].dtype}")

print("\n✅ Data preprocessing complete!")
