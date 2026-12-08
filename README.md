# Customer Liquidity Stress Prediction (30-Day Horizon)

## 1. Project Overview
Financial stress occurs when low account balances, irregular income, or rising expenses make it difficult for customers to meet daily financial obligations. This project builds an end-to-end machine learning pipeline to identify mobile money customers who are likely to experience **liquidity stress within the next 30 days** (`liquidity_stress_next_30d`), enabling financial service providers to intervene early with targeted support and proactive risk monitoring.


## 2. Dataset & Data Quality Summary
- **Training Set:** 40,000 records across 184 columns (customer profile features + 6 months of transaction metrics from `M6` oldest to `M1` newest + target variable).
- **Test Set:** 30,000 records across 183 columns.
- **Data Integrity:** Zero missing values, zero exact duplicate rows, and zero negative numeric values. Approximately 46.5% of numeric entries are `0`, reflecting months with no activity in specific transaction categories.
- **Class Distribution:** Imbalanced binary target — **15%** positive stress cases (`1`) and **85%** non-stress cases (`0`).
- **Grouping Proxy (`cust`):** Combining 8 profile attributes (`arpu`, `age`, `gender`, `region`, `smartphone`, `segment`, `earning_pattern`, and `x_90_d_activity_rate`) yielded **10,000 unique profile keys**, each appearing 4 times in the training set and 3 times in the test set.


## 3. Methodology & Workflow
1. **Exploratory Data Analysis (EDA):**
   - Analyzed target class imbalance, `log1p(ARPU)` distributions, and 6-month trajectories (`M6` to `M1`) for average daily balances and total deposits.
   - Evaluated linear correlations and compared stress rates across customer segments, earning patterns, and geographic regions.
2. **Feature Engineering & Preprocessing:**
   - Grouped 174 monthly columns into **29 transaction activity families** (e.g., daily average balance, deposits, withdrawals, paybill, merchant pay, bank transfers, and mobile money sends/receives).
   - Engineered 4 behavioral summary features per family: 6-month mean (`_mean6`), recent vs. older 3-month difference (`_change`), recent vs. older 3-month ratio (`_ratio`), and inactive month count (`_zero_months`), expanding the dataset to **298 features**.
   - Applied one-hot encoding (`pd.get_dummies`) to categorical columns, aligning both datasets at **305 model features**.
3. **Validation & Model Comparison:**
   - Used **5-fold `GroupKFold` cross-validation** grouped by `cust` to keep identical profile keys separated between training and validation splits.
   - Evaluated probability calibration and ranking performance using **Log Loss** and **ROC-AUC** against a dummy baseline log loss of `0.4227`.


## 4. Key Results & Feature Importance

| Model | 5-Fold Log Loss | 5-Fold ROC-AUC |
| :--- | :---: | :---: |
| Baseline (Mean Prediction) | 0.4227 | — |
| Logistic Regression (`StandardScaler`) | 0.3285 | 0.8222 |
| **HistGradientBoostingClassifier** | **0.2550** | **0.9027** |

- **Top Predictive Signals (Permutation Importance):**
  1. `daily_avg_bal_ratio` (`0.1114`) — recent shift in average daily account balance.
  2. `withdraw_total_value_ratio` (`0.0393`) — recent change in total withdrawal volume.
  3. `deposit_total_value_ratio` (`0.0339`) — recent change in deposit inflows.
  4. `received_total_value_ratio` (`0.0180`) & `paybill_total_value_ratio` (`0.0104`).
- **Final Output:** Trained the final `HistGradientBoostingClassifier` on all 40,000 training records to generate 30,000 valid probability estimates (`submission.csv`, mean predicted risk `0.1505`).

## 5. Recommendations & Future Work
- **Early Risk Monitoring:** Track sharp downward shifts in customer daily balances and deposit inflows alongside spikes in withdrawal ratios to trigger timely financial support.
- **Model Governance:** Re-validate updated hyperparameter settings (`learning_rate=0.1`, `max_iter=150`) and run permutation importance across all 5 folds to confirm stability before deployment.
- **Data Enhancements:** Incorporate verified customer-level IDs where available and monitor model drift on fresh monthly cohorts.


## 6. Repository Contents & Setup
- `Financial Stress.ipynb`: Complete Jupyter Notebook containing code, visualizations, statistical checks, modeling, and interpretations.
- `submission.csv`: Final test set probability predictions (`ID`, `liquidity_stress_next_30d`).
- **Tech Stack:** Python 3, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`.
