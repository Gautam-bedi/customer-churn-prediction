# Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.x-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-green)
![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-purple)

An end-to-end machine learning project that predicts which telecom customers are likely to churn and explains the factors driving that risk, so a retention team can act before the customer is lost.

## Overview

| | |
|---|---|
| **Problem type** | Binary classification (Churn: Yes / No) |
| **Dataset** | Telco Customer Churn (IBM sample data, Kaggle): ~7,043 customers, 21 columns, ~27% churn |
| **Main challenge** | Class imbalance, so accuracy is not a reliable metric |
| **Primary metrics** | Recall (churn class), F1-score, PR-AUC, ROC-AUC |
| **Models compared** | Logistic Regression, Random Forest, XGBoost |
| **Imbalance techniques** | Class weights, random undersampling, SMOTE, threshold tuning |
| **Explainability** | Built-in feature importance, permutation importance, SHAP |

## Table of Contents

1. [Business Problem](#business-problem)
2. [Methodology](#methodology)
3. [Results](#results)
4. [Key Findings](#key-findings)
5. [Business Recommendations](#business-recommendations)
6. [Project Structure](#project-structure)
7. [Getting Started](#getting-started)
8. [Tech Stack](#tech-stack)
9. [Future Work](#future-work)
10. [Author](#author)
11. [Acknowledgements](#acknowledgements)
    
## Business Problem

Acquiring a new customer costs significantly more than retaining an existing one. Identifying high-risk customers early allows the retention team to respond with targeted offers, support calls or plan upgrades.

Two factors shaped the design of this project:

- **Class imbalance.** Only about 27% of customers churn. A model that predicts "no churn" for every customer would reach roughly 73% accuracy while identifying no churners, so accuracy was not used as the main metric.
- **Explainability.** Knowing *who* will churn is not enough. The business also needs to understand *why*, so feature importance analysis is a core deliverable.

Because a missed churner (false negative) is more costly than a wrongly flagged loyal customer (false positive), the evaluation focuses on churn-class recall alongside F1-score, PR-AUC and ROC-AUC.

## Methodology

**1. Data cleaning**
- Converted `TotalCharges` from text to numeric; blank values (customers with zero tenure) were set to 0
- Dropped the `customerID` identifier
- Merged redundant categories ("No internet service" and "No phone service" into "No")
- Checked for duplicates and missing values

**2. Exploratory data analysis**
- Class distribution
- KDE plots of numeric features by churn status
- Churn rate per categorical feature
- Correlation heatmap

**3. Feature engineering**
- `AvgChargesPerMonth`: total charges divided by tenure
- `NumServices`: number of add-on services per customer
- `TenureGroup`: tenure binned into yearly bands

**4. Preprocessing**
- scikit-learn `ColumnTransformer` with `StandardScaler` (numeric) and `OneHotEncoder` (categorical)
- Stratified 80/20 train-test split
- All transformations wrapped in pipelines so they are fitted on training data only, which prevents data leakage

**5. Baseline and imbalance handling**
- Logistic Regression baseline
- Class weights (`class_weight`, `scale_pos_weight`)
- Random undersampling
- SMOTE, applied only within training folds using `imbalanced-learn` pipelines
- Decision-threshold tuning

**6. Model comparison**
- Logistic Regression, Random Forest and XGBoost variants
- Stratified 5-fold cross-validation scored on recall, F1, PR-AUC and ROC-AUC

**7. Hyperparameter tuning and threshold selection**
- `RandomizedSearchCV` on the XGBoost pipeline, optimising PR-AUC
- Decision threshold selected from the precision-recall curve

**8. Model explainability**
- Built-in tree-based feature importance
- Permutation importance
- SHAP values (summary, bar and force plots)

**9. Model persistence**
- Final pipeline saved with `joblib`

## Results

The following table compares the performance of different machine learning models using Recall, F1-score, PR-AUC and ROC-AUC.

| Model | Recall | F1-score | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression (Baseline) | 0.5311 | 0.5915 | **0.6694** | **0.8486** |
| Random Forest + Class Weight | 0.4756 | 0.5479 | 0.6308 | 0.8287 |
| XGBoost + Class Weight | **0.7786** | **0.6305** | 0.6642 | 0.8432 |
| Random Forest + Undersampling | 0.7726 | 0.6147 | 0.6300 | 0.8311 |
| Random Forest + SMOTE | 0.5826 | 0.5872 | 0.6118 | 0.8238 |

### Best Performing Model

**XGBoost + Class Weight** achieved the highest Recall (77.86%) and F1-score (63.05%) among the evaluated models.

This indicates that the model identifies a larger proportion of actual churn customers while maintaining a better balance between precision and recall.


**Summary:**

XGBoost with class weighting achieved the highest churn recall of 77.86%, compared with 53.11% for the Logistic Regression baseline.

## Key Findings

- Customers on **month-to-month contracts** churn considerably more than those on one- or two-year contracts.
- **Short tenure** is associated with higher churn, particularly in the first months.
- **Fiber optic** internet customers churn more than DSL customers.
- Customers paying by **electronic check** churn more than those using automatic payment.
- Customers **without online security or tech support** show higher churn.
- **Higher monthly charges** are associated with higher churn.

## Business Recommendations

1. Encourage longer contracts through discounts or added benefits for month-to-month customers.
2. Introduce onboarding programmes and early check-ins for customers in their first year.
3. Promote online security and tech support bundles.
4. Investigate price, reliability and competition affecting fiber optic customers.
5. Incentivise automatic payment methods over electronic checks.
6. Score customers regularly and prioritise the highest-risk segment for retention outreach.

## Project Structure

```
customer-churn-prediction/
│
├── code.ipynb
├── Churn_model.joblib
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── requirements.txt
└── README.md
```

## Getting Started

**Installation**

```bash
git clone https://github.com/Gautam-bedi/customer-churn-prediction.git

cd customer-churn-prediction

pip install -r requirements.txt
```

**Run the analysis**

```bash
jupyter notebook code.ipynb
```

**Make predictions with the saved model**

```python
import joblib

model = joblib.load("Churn_model.joblib")

probability = model.predict_proba(new_customer)[0, 1]
print(f"Churn probability: {probability:.2%}")
```

`new_customer` must be a pandas DataFrame containing the same columns used during training, including the engineered features.

## Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data analysis | pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine learning | scikit-learn, XGBoost |
| Imbalanced learning | imbalanced-learn (SMOTE, RandomUnderSampler) |
| Explainability | SHAP |
| Model persistence | joblib |

## Future Work

- Evaluate LightGBM, CatBoost and ensemble methods
- Incorporate behavioural data such as support tickets and usage trends
- Calibrate predicted probabilities
- Build a cost-sensitive profit curve to select the decision threshold
- Deploy as a Streamlit application or API

## Author

**Gautam Bedi**
Entry-Level AI/ML Engineer

[LinkedIn](https://www.linkedin.com/in/contact-gautam-bedi/) | [GitHub](https://github.com/Gautam-bedi)

## Acknowledgements

Dataset: IBM Telco Customer Churn sample dataset, available on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
