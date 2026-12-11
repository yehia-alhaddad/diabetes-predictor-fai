# Clinical Diabetes Risk Prediction Pipeline

End-to-end machine learning classification pipeline trained on a 100,000-record clinical dataset to predict diabetes risk, comparing multiple supervised classifiers with full ROC-AUC and metric benchmarking.

## Pipeline Architecture (`diabetes_prediction.ipynb`)
1. **Preprocessing & Feature Engineering:** `ColumnTransformer` combining `SimpleImputer`, `StandardScaler` for numerical features, and `OneHotEncoder` for categorical features inside a unified Scikit-learn `Pipeline`.
2. **Model Training & Comparison:**
   - Logistic Regression
   - Decision Tree Classifier
   - Random Forest Classifier
3. **Evaluation & Diagnostics:** Accuracy, Precision, Recall, F1-Score, Confusion Matrix, Classification Report, and comparative ROC-AUC curves (`RocCurveDisplay`).
4. **Model Persistence:** Best-performing model serialized via `joblib` for inference reuse.

## Tech Stack
- Python 3, Scikit-learn, Pandas, NumPy, Matplotlib, Joblib, Jupyter Notebook

## Team
Developed collaboratively by Group 16.