# Customer Churn Analysis using Logistic Regression

## Problem statement
Winning a new telecom customer costs far more than keeping one. This project predicts which customers are likely to leave (`Churn` = 1), so the company can act early.

## Dataset
Files in `data/`, joined on `customerID` (7,043 customers, 21 columns):

| File | Content |
|---|---|
| `churn_data.csv` | tenure, phone service, contract, billing, charges, churn |
| `customer_data.csv` | gender, senior citizen, partner, dependents |
| `internet_data.csv` | internet service and add-ons |
| `Telecom_Churn_Data_Dictionary.csv` | column meanings |

11 new customers with blank `TotalCharges` are removed, leaving 7,032 rows. The churn rate is 26.58%.

## Workflow
```mermaid
flowchart TD
    A[Merge 3 files] --> B[EDA]
    B --> C[Clean and 70/30 split]
    C --> D[Encode and scale]
    D --> E[RFE: 15 features]
    E --> F[GLM: drop MonthlyCharges and TotalCharges by VIF]
    F --> G[ROC and cutoff selection]
    G --> H[Test evaluation]
    H --> I[Feature impact]
```

## Results
Final model: logistic regression with 13 features, cutoff 0.30.

| Metric | Train | Test |
|---|---|---|
| Accuracy | 0.770 | 0.741 |
| Sensitivity (recall of churners) | 0.776 | 0.720 |
| Specificity | 0.768 | 0.749 |
| Precision | 0.542 | 0.522 |

Test ROC AUC: **0.828**

The 0.30 cutoff favours catching churners. At 0.50, test accuracy rises to 0.789 but sensitivity falls to 0.524.

![Confusion matrix](images/confusion_matrix.png)
![Feature impact](images/feature_impact.png)

## Key findings
- **Higher risk:** fiber optic internet, senior citizens, paperless billing, streaming services, multiple lines.
- **Lower risk:** one and two year contracts, longer tenure, no internet service, tech support, credit card or mailed check payment.

## Recommendations
1. Offer month-to-month customers an incentive to sign longer contracts.
2. Investigate why fiber optic customers leave.
3. Focus retention on customers in their first year.
4. Bundle tech support for high-risk customers.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook customer_churn_logistic_regression.ipynb
```

## Tech stack
Python, pandas, NumPy, Matplotlib, Seaborn, statsmodels, scikit-learn, Jupyter
