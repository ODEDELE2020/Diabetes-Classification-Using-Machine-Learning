# Project 6: Diabetes Classification Using Machine Learning

This project focuses on predicting diabetes occurrences using the **Pima Indians Diabetes dataset**. The workflow involves **exploratory data analysis (EDA), feature engineering, handling missing values and outliers, visualization, and machine learning modeling** to build an accurate and interpretable prediction model for diabetes risk.

---

## Visuals & Demo

* **Project Diagram:** ![Diagram](assets/diagram.png)
* **Documentation:** [Download Notebook](assets/Diabetes_Classification.ipynb)

---

## Features

* Comprehensive **Exploratory Data Analysis (EDA)** to identify patterns and insights
* **Data cleaning, preprocessing, and feature engineering**
* **Handling missing values and outliers**
* **Machine learning models**: Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM
* **Hyperparameter tuning** for LightGBM and XGBoost
* **Feature importance** using SHAP values
* Accurate prediction and evaluation of diabetes risk

---

## Dataset

The dataset is available on [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) and contains 768 medical records of women aged 21 years and above. The target variable (**Outcome**) indicates whether a patient has diabetes (1) or not (0).

**Key Features:**

* Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age

---

## Folder Structure

```
Diabetes-Classification/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── data/
│   └── diabetes.csv                   # Dataset
├── notebooks/
│   └── Diabetes_Classification.ipynb  # Full analysis & ML pipeline
├── src/
│   ├── preprocessing.py               # Data cleaning & feature engineering scripts
│   └── model_training.py              # Model training & evaluation scripts
├── images/                             # Visualizations (EDA, correlation, SHAP)
│   ├── feature_distribution.png
│   ├── correlation_heatmap.png
│   └── shap_feature_importance.png
├── assets/
│   ├── diagram.png                     # Project overview diagram
│   ├── demo.mp4                        # Video demonstration
└── models/
    └── final_model.pkl                 # Saved optimized ML model
```

---

## How to Run

1. **Install Dependencies**

```bash
pip install -r requirements.txt
```

2. **Load Dataset**
   Place `diabetes.csv` in the `data/` folder.

3. **Run Notebook**
   Open `notebooks/Diabetes_Classification.ipynb` in Jupyter or VS Code to run the full analysis.

4. **Use Saved Model**

```python
import joblib
model = joblib.load("models/final_model.pkl")
# Make predictions
predictions = model.predict(X_new)
```

---

## Tech Stack

* **Programming Languages:** Python
* **Libraries:** Pandas, NumPy, Matplotlib, Seaborn, Scikit-Learn
* **Machine Learning Models:** Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM
* **Other Tools:** Optuna (Hyperparameter tuning), SHAP (Feature importance)

---

## Summary

This project provides insights into the factors influencing diabetes occurrence and builds robust predictive models. Key features like **Glucose, Insulin, and BMI** were identified as critical drivers. LightGBM, after hyperparameter tuning, emerged as the best-performing model, delivering highly accurate and interpretable predictions.

---

## Author

**Emmanuel Odedele**
Machine Learning | AI | Data Science

---
