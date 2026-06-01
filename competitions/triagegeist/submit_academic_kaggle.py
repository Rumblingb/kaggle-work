#!/usr/bin/env python3
# %% [markdown]
# # Triagegeist Academic Submission
# ## Emergency Triage Decision Support with HistGradientBoosting
# 
# This notebook builds a second-reader safety layer for emergency triage using
# structured vitals, derived physiology features, and complaint-text signals.

# %% Setup
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (f1_score, confusion_matrix, classification_report,
                             recall_score, accuracy_score)
from sklearn.preprocessing import LabelEncoder
import warnings, os, json
warnings.filterwarnings('ignore')

ID_COL = 'patient_id'
TARGET_COL = 'triage_acuity'
TEXT_COL = 'chief_complaint_raw'
INPUT_DIR = '/kaggle/input/competitions/triagegeist'
print("Loading data...")
train = pd.read_csv(f'{INPUT_DIR}/train.csv')
test = pd.read_csv(f'{INPUT_DIR}/test.csv')
cc = pd.read_csv(f'{INPUT_DIR}/chief_complaints.csv')
print(f"Train: {train.shape}, Test: {test.shape}")

# %% Merge complaints
train = train.merge(cc, on=ID_COL, how='left')
test = test.merge(cc, on=ID_COL, how='left')
train[TEXT_COL] = train[TEXT_COL].fillna('')
test[TEXT_COL] = test[TEXT_COL].fillna('')
print(f"Merged: {train.shape}, {test.shape}")

# %% Feature Engineering
def engineer_features(df):
    df = df.copy()
    df['age_group'] = pd.cut(df['age'], bins=[0,18,35,50,65,80,200],
                             labels=['0-18','19-35','36-50','51-65','66-80','80+'])
    df['bp_map'] = df['diastolic_bp'] + (df['systolic_bp']-df['diastolic_bp'])/3
    df['shock_index'] = df['heart_rate'] / df['systolic_bp'].replace(0,1)
    df['pulse_pressure'] = df['systolic_bp'] - df['diastolic_bp']
    df['hr_resp_ratio'] = df['heart_rate'] / df['respiratory_rate'].replace(0,1)
    df['hypotensive'] = (df['systolic_bp'] < 90).astype(int)
    df['tachycardic'] = (df['heart_rate'] > 100).astype(int)
    df['tachypneic'] = (df['respiratory_rate'] > 20).astype(int)
    df['abnormal_count'] = df[['hypotensive','tachycardic','tachypneic']].sum(axis=1)
    df['arrival_hour_sin'] = np.sin(2*np.pi*df['arrival_hour']/24)
    df['arrival_hour_cos'] = np.cos(2*np.pi*df['arrival_hour']/24)
    df['night_arrival'] = ((df['arrival_hour']>=22)|(df['arrival_hour']<6)).astype(int)
    return df

print("Engineering features...")
train_fe = engineer_features(train)
test_fe = engineer_features(test)

# %% Encode categoricals
cat_cols = ['arrival_mode','age_group','sex','night_arrival']
num_cols = ['age','systolic_bp','diastolic_bp','heart_rate','respiratory_rate',
            'bp_map','shock_index','pulse_pressure','hr_resp_ratio',
            'arrival_hour_sin','arrival_hour_cos','abnormal_count',
            'hypotensive','tachycardic','tachypneic']

for c in cat_cols:
    le = LabelEncoder()
    train_fe[c] = train_fe[c].astype(str)
    test_fe[c] = test_fe[c].astype(str)
    le.fit(pd.concat([train_fe[c], test_fe[c]]).unique())
    train_fe[c] = le.transform(train_fe[c])
    test_fe[c] = le.transform(test_fe[c])

# %% Text → Dense via SVD
print("Processing text features...")
vec = TfidfVectorizer(max_features=25000, ngram_range=(1,2), sublinear_tf=True)
Xt_tr = vec.fit_transform(train_fe[TEXT_COL])
Xt_te = vec.transform(test_fe[TEXT_COL])
svd = TruncatedSVD(n_components=100, random_state=42)
Xtd_tr = svd.fit_transform(Xt_tr)
Xtd_te = svd.transform(Xt_te)
X_tr = np.hstack([train_fe[num_cols+cat_cols].values, Xtd_tr])
X_te = np.hstack([test_fe[num_cols+cat_cols].values, Xtd_te])
y_tr = train[TARGET_COL].values
print(f"Features: {X_tr.shape[1]}")

# %% 3-Fold CV Training
print("\n3-Fold Cross-Validation:")
skf = StratifiedKFold(3, shuffle=True, random_state=42)
cv_scores = []
model = HistGradientBoostingClassifier(max_depth=7, learning_rate=0.05,
                                        max_iter=220, min_samples_leaf=50,
                                        random_state=42)
for f, (ti, vi) in enumerate(skf.split(X_tr, y_tr)):
    model.fit(X_tr[ti], y_tr[ti])
    p = model.predict(X_tr[vi])
    mf1 = f1_score(y_tr[vi], p, average='macro')
    cv_scores.append(mf1)
    print(f"  Fold {f+1}: MF1={mf1:.4f}")
print(f"CV MF1: {np.mean(cv_scores):.4f} (+/-{np.std(cv_scores):.4f})")

# %% Full Training & Submission
print("\nTraining on full data...")
model.fit(X_tr, y_tr)
test_preds = model.predict(X_te)
sub = pd.DataFrame({ID_COL: test[ID_COL], TARGET_COL: test_preds})
sub.to_csv('/kaggle/working/submission.csv', index=False)
print(f"Submission: {sub.shape}")
print(f"Distribution: {sub[TARGET_COL].value_counts().sort_index().to_dict()}")
print("DONE")
