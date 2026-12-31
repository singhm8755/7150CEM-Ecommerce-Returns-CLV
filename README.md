# Return Risk Prediction & Customer Lifetime Value

**MSc Data Science dissertation project (7150CEM, Coventry University)** — predicting e-commerce returns and quantifying what those predictions are worth when combined with customer lifetime value (CLV).

## Business problem

Returns are expensive: reverse logistics, restocking, refunds and lost margin. If a retailer can estimate each order's probability of being returned *before* dispatch, it can target interventions (better sizing guidance, delivery options, retention offers) at the orders and customers where they pay back. This project asks two linked questions:

1. **Can we predict which orders will be returned?** (binary classification on imbalanced data)
2. **What is that prediction worth?** (combine return probabilities with customer-level CLV to model the financial impact of targeted intervention)

## Data

The analysis uses a **synthetic** e-commerce dataset generated for this project, because real returns data at this granularity is commercially sensitive:

- **120,000 synthetic transactions** from **12,000 customers** (`data/synthetic_ecommerce.csv`, ~9.9 MB)
- Overall return rate **29.5%**, with variation by product category; Cash on Delivery and first-time buyers show higher return rates, matching known retail patterns
- Validation checks (missing values, duplicates, feature ranges, distribution sanity) are summarised in `data/validation_summary.txt` — all checks pass
- Class imbalance is moderate (~2.4:1), which motivates the resampling approach below

> Because the data is synthetic, all financial figures below are **modelled estimates**, not measured business results.

## Method

1. **Data generation** (`1_Data_Generation_ipynb.ipynb`) — simulate customers, orders, categories, payment methods and returns with realistic relationships baked in.
2. **Validation** (`2_Data_Validation.ipynb`) — data-quality checks on the generated dataset.
3. **EDA** (`3_EDA_Analysis.ipynb`) — return rates by category, payment method, customer history and other drivers.
4. **Model training** (`4_Model_Training.ipynb`) — **XGBoost** classifier with **SMOTE** oversampling for class imbalance, feature engineering, and **threshold tuning** to trade off recall (catching returns) against specificity (not flagging good orders).
5. **CLV analysis** (`5_CLV_Analysis.ipynb`) — predicted return probabilities feed a customer-level profitability model; targeted intervention scenarios are compared against doing nothing.

## Results (modelled, on synthetic data)

| Metric | Value |
|---|---|
| Model | XGBoost with SMOTE oversampling |
| F1 score | 0.50 |
| ROC-AUC | 0.67 |
| Dataset | 120,000 synthetic transactions, 12,000 customers |
| Modelled portfolio CLV uplift from targeted intervention | £0.49M |
| Modelled return-cost reduction | £0.54M |

The F1/ROC-AUC figures are deliberately reported as-is rather than dressed up: returns are only partly predictable from order-level features, and the value of the project is in the threshold/CLV decision layer on top of a moderately predictive model, not in claiming near-perfect prediction.

## Repository structure

```
7150CEM-Ecommerce-Returns-CLV/
├── 1_Data_Generation_ipynb.ipynb   # Synthetic data generation
├── 2_Data_Validation.ipynb         # Data-quality validation
├── 3_EDA_Analysis.ipynb            # Exploratory analysis
├── 4_Model_Training.ipynb          # XGBoost + SMOTE + threshold tuning
├── 5_CLV_Analysis.ipynb            # CLV integration & financial impact
├── data/
│   ├── synthetic_ecommerce.csv     # Generated dataset (~9.9 MB)
│   └── validation_summary.txt      # Validation results
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/singhm8755/7150CEM-Ecommerce-Returns-CLV.git
cd 7150CEM-Ecommerce-Returns-CLV
pip install -r requirements.txt
jupyter notebook
```

Run the notebooks in order (1 → 5). Notebook 1 regenerates the dataset; if you want to skip generation, the committed CSV in `data/` is the exact dataset used for the results above.

## Limitations

- **Synthetic data**: relationships were designed in, so performance and financial uplift will not transfer directly to a real retailer. The pipeline and decision framework are the transferable parts.
- **Moderate discrimination** (ROC-AUC 0.67): order-level features only go so far; customer history, sizing/fit data and product imagery would likely help.
- **CLV assumptions**: uplift figures depend on assumed intervention effectiveness and margin/return-cost parameters stated in notebook 5; sensitivity to those assumptions should be checked before any real decision.
- The committed CSV is ~9.9 MB; it is kept so results are exactly reproducible without re-running generation.

## Author

**Manthan Singh Jantwal** — MSc Data Science, Coventry University
📧 manthanjantwaluk@gmail.com · 💼 [LinkedIn](https://www.linkedin.com/in/manthan-singh-jantwal-4372a6147/) · 🐙 [GitHub](https://github.com/singhm8755)
