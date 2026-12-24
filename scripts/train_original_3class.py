#!/usr/bin/env python
"""Train all models on original 3-class (length-based) labels for comparison."""

import numpy as np
import pandas as pd
import scipy.sparse as sp
import joblib, time, os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import classification_report, f1_score, accuracy_score
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

# Load data
df_feat = pd.read_csv('data/data_features.csv')
df_labels = pd.read_csv('data/data_clean.csv')[['strength', 'password']]  # Original 3-class labels

# Merge: features from data_features, labels from data_clean
df = df_feat.copy()
df['strength'] = df_labels['strength'].values

df['password'] = df['password'].astype(str)

LABELS = ['weak', 'medium', 'strong']
y = df['strength'].values
X_hc_cols = ['length','uppercase','lowercase','digits','special','has_uppercase','has_digit','has_special','ratio_digits','ratio_special','entropy','unique_chars','char_diversity']
X_hc = df[X_hc_cols].values
passwords = df['password'].values

print('3-CLASS (LENGTH-BASED) TRAINING')
print(f'Total: {len(df):,}, Classes: {dict(zip(*np.unique(y, return_counts=True)))}')

# Split
idx = np.arange(len(df))
idx_train, idx_test = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
X_hc_train, X_hc_test = X_hc[idx_train], X_hc[idx_test]
y_train, y_test = y[idx_train], y[idx_test]
pwd_train, pwd_test = passwords[idx_train], passwords[idx_test]

print(f'Train: {len(idx_train):,} | Test: {len(idx_test):,}')

# TF-IDF
tfidf = TfidfVectorizer(analyzer='char', ngram_range=(2,3), max_features=200, min_df=10)
X_tfidf_train = tfidf.fit_transform(pwd_train)
X_tfidf_test = tfidf.transform(pwd_test)

X_train = sp.hstack([sp.csr_matrix(X_hc_train), X_tfidf_train])
X_test = sp.hstack([sp.csr_matrix(X_hc_test), X_tfidf_test])

sample_weights = compute_sample_weight('balanced', y_train)

# Helper
results = {}

def evaluate(name, model, X_t, y_t):
    y_pred = model.predict(X_t)
    report = classification_report(y_t, y_pred, target_names=LABELS, output_dict=True)
    results[name] = {
        'accuracy': report['accuracy'],
        'f1_macro': report['macro avg']['f1-score'],
        'weak_recall': report['weak']['recall'],
        'medium_recall': report['medium']['recall'],
        'strong_recall': report['strong']['recall'],
    }
    print(f'\n=== {name} ===')
    print(classification_report(y_t, y_pred, target_names=LABELS))
    return y_pred

# Baseline 1
dummy = DummyClassifier(strategy='most_frequent', random_state=42)
dummy.fit(X_train, y_train)
evaluate('Baseline-Majority', dummy, X_test, y_test)

# Baseline 2 (rule-based on length)
lengths_test = X_hc_test[:, X_hc_cols.index('length')]
y_rule = np.where(lengths_test < 8, 0, np.where(lengths_test < 14, 1, 2))
report = classification_report(y_test, y_rule, target_names=LABELS, output_dict=True)
results['Baseline-RuleBased'] = {
    'accuracy': report['accuracy'],
    'f1_macro': report['macro avg']['f1-score'],
    'weak_recall': report['weak']['recall'],
    'medium_recall': report['medium']['recall'],
    'strong_recall': report['strong']['recall'],
}
print('\n=== Baseline-RuleBased ===')
print(classification_report(y_test, y_rule, target_names=LABELS))

# LR
t0 = time.time()
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42, n_jobs=-1)
lr.fit(X_train, y_train)
print(f'\nLR train: {time.time()-t0:.1f}s')
evaluate('Logistic Regression', lr, X_test, y_test)

# DT
t0 = time.time()
dt = DecisionTreeClassifier(max_depth=10, class_weight='balanced', random_state=42)
dt.fit(X_train, y_train)
print(f'\nDT train: {time.time()-t0:.1f}s')
evaluate('Decision Tree', dt, X_test, y_test)

# RF
t0 = time.time()
rf = RandomForestClassifier(n_estimators=50, class_weight='balanced', random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
print(f'\nRF train: {time.time()-t0:.1f}s')
evaluate('Random Forest', rf, X_test, y_test)

# XGBoost
t0 = time.time()
xgb = XGBClassifier(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1, eval_metric='mlogloss', verbosity=0)
xgb.fit(X_train, y_train, sample_weight=sample_weights)
print(f'\nXGBoost train: {time.time()-t0:.1f}s')
evaluate('XGBoost', xgb, X_test, y_test)

# SVM
t0 = time.time()
svm = LinearSVC(class_weight='balanced', max_iter=2000, random_state=42)
svm.fit(X_train, y_train)
print(f'\nSVM train: {time.time()-t0:.1f}s')
evaluate('LinearSVC', svm, X_test, y_test)

# Results table
results_df = pd.DataFrame(results).T.round(3)
print('\n\nFINAL RESULTS (3-CLASS, LENGTH-BASED):')
print(results_df.sort_values('f1_macro', ascending=False))
results_df.to_csv('data/model_results_original_3class.csv')
print('\nSaved to data/model_results_original_3class.csv')
