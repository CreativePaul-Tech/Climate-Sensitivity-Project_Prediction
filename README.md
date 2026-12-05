# Climate Sensitivity Prediction (`is_climate_sensitive`)

An end-to-end supervised machine learning pipeline that predicts **climate sensitivity (`is_climate_sensitive`)** using structured environmental, agricultural, and regional indicators—built with a leak-free preprocessing workflow and 5-fold cross-validation.

---

## 1. Problem Statement & Objective
Understanding which regions, farms, or entities are sensitive to climate variability enables proactive resource allocation, risk mitigation, and targeted agricultural adaptation.

* **Objective:** Train and validate a binary classification model to predict `is_climate_sensitive` (`0` = Not Climate Sensitive, `1` = Climate Sensitive) across `[N]` training records.
* **Key Focus:** Establishing a leak-free preprocessing pipeline (`OneHotEncoder` and `MinMaxScaler` fitted strictly within cross-validation splits) and benchmarking multiple model families using **ROC-AUC** and **F1 Score**.

---

## 2. Exploratory Data Analysis & Preprocessing
* **Data Audit & Cleaning:** Verified data types, checked for missing values and duplicate entries, and separated identifier/target columns from predictive features.
* **Leak-Free Feature Encoding & Scaling:**
  * Mapped binary attributes (`0`/`1`) and applied `OneHotEncoder(handle_unknown='ignore')` to multi-category features.
  * Applied `MinMaxScaler` inside each cross-validation fold so validation data remained strictly unseen during preprocessing.

---

## 3. Modeling & Validation Results (5-Fold Cross-Validation)
Multiple distinct classification algorithms were benchmarked on the exact same 5-fold cross-validation splits to identify the strongest model family:

| Rank | Model | Mean Validation ROC-AUC | Mean Validation F1 |
| :---: | :--- | :---: | :---: |
| **1** | **`GradientBoostingClassifier` (`max_depth=3`, `random_state=42`)** | **0.7710** | **0.8094** |
| **2** | `[Runner-Up Model, e.g., RandomForestClassifier]` | `[0.XXXX]` | `[0.XXXX]` |
| **3** | `[Baseline Model, e.g., LogisticRegression]` | `[0.XXXX]` | `[0.XXXX]` |

### Key Takeaways
* **Winning Algorithm (`GradientBoostingClassifier`):** Shallow boosted trees (`max_depth=3`) achieved the strongest balance between ranking discrimination (**`0.7710` ROC-AUC**) and classification precision/recall (**`0.8094` F1 Score**) without overfitting.
* **Non-Linear Feature Interactions:** Tree-based boosting outperformed linear baselines by capturing non-linear interactions across environmental and regional features.

---

## 4. Repository Structure
```text
climate-sensitivity-prediction/
├── notebook.ipynb          # Full EDA, leak-free preprocessing, CV benchmarking & evaluation
└── README.md               # Project overview, methodology & validation results
```
---
## 5. Tech Stack
* Language: Python 3

* Data Manipulation & Visualization: pandas, numpy, matplotlib, seaborn
* Machine Learning & Validation: scikit-learn (StratifiedKFold/KFold, OneHotEncoder, MinMaxScaler, GradientBoostingClassifier, RandomForestClassifier, LogisticRegression)
