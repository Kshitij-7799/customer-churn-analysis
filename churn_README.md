# Customer Churn Analysis

## Overview
Predict which telecom customers are likely to churn using classification models. Helps businesses take proactive steps to retain at-risk customers.

## Dataset
- Source: [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- Size: 7,043 customers, 21 features
- Target: Churn (Yes/No)

## Steps
1. Data Loading & Exploration
2. Data Cleaning
3. EDA — churn by contract, monthly charges, tenure
4. Feature Engineering & Encoding
5. Model Building (Logistic Regression, Random Forest)
6. Evaluation — Accuracy, ROC-AUC, Confusion Matrix

## Results
| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | ~80% | ~0.84 |
| Random Forest | **~85%** | **~0.88** |

## Key Insights
- Customers on month-to-month contracts churn the most
- High monthly charges increase churn risk
- Customers with short tenure are more likely to churn

## Tech Stack
- Python, Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn

## How to Run
```bash
pip install -r requirements.txt
python customer_churn_analysis.py
```
