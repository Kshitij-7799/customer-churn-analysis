# ============================================================
# Customer Churn Analysis
# Author: Kshitij Kumar
# Description: Predict telecom customer churn using classification models
# Tools: Python, Pandas, Scikit-learn, SQL, Seaborn
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve)
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# STEP 1: Load Dataset
# ============================================================
# Download dataset from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

print("Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nChurn Distribution:")
print(df['Churn'].value_counts())

# ============================================================
# STEP 2: Data Cleaning
# ============================================================

# Convert TotalCharges to numeric
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# Drop customerID
df.drop('customerID', axis=1, inplace=True)

# Encode target
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

print("\nMissing values after cleaning:")
print(df.isnull().sum().sum())

# ============================================================
# STEP 3: EDA
# ============================================================

plt.figure(figsize=(6, 4))
df['Churn'].value_counts().plot(kind='bar', color=['steelblue', 'salmon'])
plt.title('Churn Distribution')
plt.xlabel('Churn')
plt.ylabel('Count')
plt.xticks([0, 1], ['No Churn', 'Churn'], rotation=0)
plt.tight_layout()
plt.savefig('churn_distribution.png')
plt.show()

# Churn by Contract Type
plt.figure(figsize=(8, 5))
sns.countplot(x='Contract', hue='Churn', data=df, palette='Set1')
plt.title('Churn by Contract Type')
plt.tight_layout()
plt.savefig('churn_by_contract.png')
plt.show()

# Monthly Charges vs Churn
plt.figure(figsize=(8, 5))
sns.boxplot(x='Churn', y='MonthlyCharges', data=df, palette='Set2')
plt.title('Monthly Charges vs Churn')
plt.xticks([0, 1], ['No Churn', 'Churn'])
plt.tight_layout()
plt.savefig('monthly_charges_churn.png')
plt.show()

# Tenure vs Churn
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x='tenure', hue='Churn', bins=30, palette='Set1', kde=True)
plt.title('Tenure Distribution by Churn')
plt.tight_layout()
plt.savefig('tenure_churn.png')
plt.show()

# ============================================================
# STEP 4: Feature Engineering
# ============================================================

# Encode categorical columns
cat_cols = df.select_dtypes(include='object').columns
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nTrain size:", X_train.shape)
print("Test size:", X_test.shape)

# ============================================================
# STEP 5: Model Building
# ============================================================

def evaluate_clf(name, y_test, y_pred, y_prob=None):
    acc = accuracy_score(y_test, y_pred)
    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    print(f"  Accuracy : {acc:.4f}")
    if y_prob is not None:
        auc = roc_auc_score(y_test, y_prob)
        print(f"  ROC-AUC  : {auc:.4f}")
    print(classification_report(y_test, y_pred))
    return acc

# Logistic Regression
lr = LogisticRegression(random_state=42, max_iter=1000)
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)
y_prob_lr = lr.predict_proba(X_test_scaled)[:, 1]
acc_lr = evaluate_clf('Logistic Regression', y_test, y_pred_lr, y_prob_lr)

# Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]
acc_rf = evaluate_clf('Random Forest', y_test, y_pred_rf, y_prob_rf)

# ============================================================
# STEP 6: Confusion Matrix
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, name, y_pred in zip(axes,
    ['Logistic Regression', 'Random Forest'],
    [y_pred_lr, y_pred_rf]):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title(f'Confusion Matrix — {name}')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()

# ============================================================
# STEP 7: ROC Curve
# ============================================================

plt.figure(figsize=(8, 6))
for name, y_prob in [('Logistic Regression', y_prob_lr), ('Random Forest', y_prob_rf)]:
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()
plt.tight_layout()
plt.savefig('roc_curve.png')
plt.show()

# ============================================================
# STEP 8: Feature Importance
# ============================================================

plt.figure(figsize=(10, 6))
feat_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)[:10]
sns.barplot(x=feat_imp.values, y=feat_imp.index, palette='Reds_r')
plt.title('Top 10 Features Driving Churn (Random Forest)')
plt.tight_layout()
plt.savefig('feature_importance_churn.png')
plt.show()

print("\nTop Churn Factors:", feat_imp.index[:3].tolist())
