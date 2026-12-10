# Explainable AI for Financial-Audit Flagging

> Self-directed project, built in June 2026 alongside my internship to learn explainable AI for financial audit: SHAP vs LIME, evaluation on rare events (PR-AUC), and out-of-domain testing. Uploaded to GitHub on 17 June 2026.

A small research prototype: flag transactions that warrant auditor review, and
**justify every flag** with SHAP and LIME so the decision is traceable rather than
black-box. Evaluated under a temporal (out-of-domain proxy) split and judged on
institutional-risk-aware metrics instead of raw accuracy.

## Motivation

In financial audit, an algorithmic result is only useful if it is reproducible,
traceable, and justifiable, it must be defensible as evidence. This project
explores that intersection of anomaly detection and model explainability.

## Pipeline

1. Confront the class imbalance (fraud is approximately 0.17% of transactions)
2. **Temporal split** (train on earlier transactions, test on later) as an
   out-of-domain proxy for distribution shift
3. Gradient-boosted trees (XGBoost) with class weighting
4. Evaluation **beyond accuracy**: PR-AUC and the precision/recall tradeoff,
   framed as a false-negative (undetected risk) versus false-positive
   (auditor time) decision
5. **SHAP**: global feature importance plus per-flag justification
6. **LIME**: independent local explanation, cross-checked against SHAP
7. Audit-evidence / traceability summary

## Results (out-of-domain test window)

- PR-AUC: 0.797
- Fraud recall: 0.77, precision: 0.82
- Caught 83 of 108 frauds with 18 false alarms across 85,335 legitimate transactions

## Honest limitations

- Features are PCA-anonymized, so explanations are mathematically faithful but
  not yet business-meaningful (real audit use would need named features).
- The temporal split is a proxy for distribution shift, not true cross-source OOD.
- Time ranks highly in importance, to be scrutinized as a possible artifact of
  the temporal split rather than genuine fraud structure.

## Data

Credit Card Fraud Detection dataset (Kaggle: mlg-ulb/creditcardfraud).
Not included in this repo. Download creditcard.csv and place it in the data/ folder.

## Setup

    conda create -n credit_card_flagger python=3.11 -y
    conda activate credit_card_flagger
    conda install -c conda-forge xgboost libxgboost -y
    pip install numpy pandas matplotlib scikit-learn shap lime jupyter

## Author

Muhammad Umar Ibrahim
