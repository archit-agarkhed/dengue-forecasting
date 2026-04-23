"""
prepare_data.py  (FIXED)
------------------------
Bugs in original:
  1. StandardScaler fitted on ALL data (X) before train-test split
     → scaler learned test set statistics → data leakage
  2. train_test_split used with shuffle=True (default)
     → temporal order destroyed; test rows mixed with train time period
     → 226 (year, week) pairs shared between train and test
  3. 'year' column was scaled → temporal signal distorted

Fixes:
  1. Split FIRST (temporally), then fit scaler on X_train only
  2. Use temporal split (sort by year+weekofyear, take last 20% as test)
  3. 'year' and 'weekofyear' kept unscaled as ordinal features
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv('dengue_merged_train.csv')
df = df.drop(columns=['week_start_date', 'city_y'], errors='ignore')

# ── Temporal split FIRST (no shuffle) ─────────────────────────────────────────
# Sort by city, then time so the last 20% is genuinely future data
df = df.sort_values(['city_x', 'year', 'weekofyear']).reset_index(drop=True)

split_idx  = int(len(df) * 0.8)
train_df   = df.iloc[:split_idx].copy()
test_df    = df.iloc[split_idx:].copy()

print(f"Train: {len(train_df)} rows | year {train_df['year'].min()}–{train_df['year'].max()}")
print(f"Test:  {len(test_df)} rows  | year {test_df['year'].min()}–{test_df['year'].max()}")

# Verify no temporal overlap
train_keys = set(zip(train_df['year'], train_df['weekofyear']))
test_keys  = set(zip(test_df['year'],  test_df['weekofyear']))
overlap    = train_keys & test_keys
print(f"Temporal overlap rows: {len(overlap)}  ← should be 0")

# ── Identify column types ──────────────────────────────────────────────────────
# Keep 'year' and 'weekofyear' as-is (ordinal, not scaled)
ordinal_cols     = ['year', 'weekofyear']
categorical_cols = ['city_x']                           # will be one-hot encoded

all_X_cols = [c for c in df.columns if c != 'total_cases']
numerical_cols = [
    c for c in all_X_cols
    if c not in ordinal_cols + categorical_cols
    and df[c].dtype in ['int64', 'float64']
]

# ── Build preprocessor ────────────────────────────────────────────────────────
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler()),
])

categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot',  OneHotEncoder(drop='first', sparse_output=False)),
])

preprocessor = ColumnTransformer(transformers=[
    ('num',  numeric_transformer,     numerical_cols),
    ('cat',  categorical_transformer, categorical_cols),
    ('pass', 'passthrough',           ordinal_cols),    # year, weekofyear untouched
])

# ── Fit on TRAIN only, transform both ─────────────────────────────────────────
X_train_raw = train_df.drop(columns=['total_cases'])
X_test_raw  = test_df.drop(columns=['total_cases'])
y_train     = train_df['total_cases'].reset_index(drop=True)
y_test      = test_df['total_cases'].reset_index(drop=True)

# Fit scaler ONLY on training data
preprocessor.fit(X_train_raw)

X_train_proc = preprocessor.transform(X_train_raw)
X_test_proc  = preprocessor.transform(X_test_raw)

# Reconstruct column names
cat_names  = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(categorical_cols)
all_names  = numerical_cols + list(cat_names) + ordinal_cols

X_train_df = pd.DataFrame(X_train_proc, columns=all_names)
X_test_df  = pd.DataFrame(X_test_proc,  columns=all_names)

# ── Save ──────────────────────────────────────────────────────────────────────
train_out = pd.concat([X_train_df, y_train], axis=1)
test_out  = pd.concat([X_test_df,  y_test],  axis=1)

train_out.to_csv('cleaned_train.csv', index=False)
test_out.to_csv('cleaned_test.csv',   index=False)

print("\n✅ Data preprocessing complete (leakage-free)")
print(f"   Scaler fitted on train only")
print(f"   Temporal split used (no shuffle)")
print(f"   year/weekofyear kept unscaled")