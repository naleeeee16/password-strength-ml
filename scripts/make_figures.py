#!/usr/bin/env python
"""Rebuild the README figures from the saved results. Run from the repo root.

Needs data/ and models/ filled in by the notebooks (including random_forest.pkl).
"""

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

OUT = 'results/figures/'
LABELS = ['very_weak', 'weak', 'medium', 'strong', 'very_strong']
sns.set_theme(style='whitegrid')

# 1. Length by class: original Kaggle labels vs zxcvbn labels
old = pd.read_csv('data/data_clean.csv', usecols=['strength', 'length'])
new = pd.read_csv('data/data_relabeled.csv', usecols=['strength', 'length'])
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for ax, df, names, title in [
    (axes[0], old, ['weak', 'medium', 'strong'], 'Original labels: length decides the class'),
    (axes[1], new, LABELS, 'zxcvbn labels: lengths overlap'),
]:
    d = df[df['length'] <= 30].copy()
    d['cls'] = d['strength'].map(dict(enumerate(names)))
    sns.boxplot(data=d, x='cls', y='length', order=names, hue='cls', hue_order=names,
                palette='RdYlGn', legend=False, ax=ax, whis=(0, 100))
    ax.set(title=title, xlabel='', ylabel='Password length')
plt.tight_layout()
plt.savefig(OUT + 'length_by_class.png', dpi=130)
plt.close()

# 2. Model comparison
res = pd.read_csv('results/model_results.csv', index_col=0).sort_values('f1_macro')
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.barh(res.index, res['f1_macro'], color='steelblue')
ax.bar_label(bars, fmt='%.3f', padding=3)
ax.set(xlim=(0, 0.8), xlabel='Macro F1 on the test set', title='Model comparison (5 classes)')
plt.tight_layout()
plt.savefig(OUT + 'model_comparison.png', dpi=130)
plt.close()

# 3. Confusion matrix of the best model
X_test, y_test = sp.load_npz('data/X_test.npz'), np.load('data/y_test.npy')
pred = joblib.load('models/random_forest.pkl').predict(X_test)
print(f'Random Forest: accuracy {accuracy_score(y_test, pred):.3f}, '
      f'macro F1 {f1_score(y_test, pred, average="macro"):.3f}, n = {len(y_test):,}')
cm = confusion_matrix(y_test, pred, normalize='true')
fig, ax = plt.subplots(figsize=(6.5, 5))
sns.heatmap(cm, annot=True, fmt='.2f', cmap='Blues', xticklabels=LABELS, yticklabels=LABELS, ax=ax)
ax.set(xlabel='Predicted', ylabel='zxcvbn label', title='Random Forest, share of each class')
plt.tight_layout()
plt.savefig(OUT + 'confusion_matrix_rf.png', dpi=130)
