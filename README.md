# Clinical Diabetes Risk Prediction Pipeline

A supervised machine learning classification system trained on a 100,000-record clinical dataset to predict diabetes risk, featuring modular preprocessing pipelines, multi-model benchmarking, ROC-AUC diagnostics, and serialized model inference.

## Technical Architecture (`notebooks/diabetes_prediction.ipynb`)
1. **Unified Preprocessing Pipeline:**
   - Uses `ColumnTransformer` and Scikit-learn `Pipeline` to prevent data leakage across train/test splits.
   - Numerical features: `SimpleImputer` + `StandardScaler`.
   - Categorical features: `SimpleImputer` + `OneHotEncoder`.
2. **Model Benchmarking:**
   - **Logistic Regression** (linear baseline)
   - **Decision Tree Classifier** (interpretable non-linear baseline)
   - **Random Forest Classifier** (ensemble bagging)
3. **Evaluation & Diagnostics:**
   - Compares Accuracy, Precision, Recall, F1-Score, and ROC-AUC across all classifiers.
   - Generates confusion matrices, full classification reports, comparative `RocCurveDisplay` plots, and metric comparison bar charts.
4. **Model Serialization:**
   - Exports the top-performing pipeline using `joblib` for downstream inference.

## Repository Structure
``text
├── notebooks/
│   └── diabetes_prediction.ipynb
├── data/
│   └── dataset_source.txt
├── docs/
│   ├── FAI Part 1 - Group 16.docx
│   └── FAI Part 2 - Group 16.docx
└── README.md
``

## Tech Stack
- Python 3, Scikit-learn, Pandas, NumPy, Matplotlib, Joblib, Jupyter Notebook