# AI-Powered Health Monitoring System for Chronic Care Patients

### Subtitle: Predicting Diabetes Risk Using Machine Learning

---

## 📋 Project Goal
Build a premium, clinical-grade AI health monitoring application that:
1. Accepts demographic and clinical patient indicators.
2. Predicts diabetes risk using an optimized machine learning classifier.
3. Computes a multi-factor patient Health Score (0 - 100).
4. Generates an evidence-based clinical report.
5. Provides personalized preventive care and lifestyle recommendations.
6. Renders cohort analytics and population insights on an interactive dashboard.

---

## 🏗️ Project Architecture
```
Diabetes Dataset ➔ Data Cleaning & Preprocessing ➔ EDA ➔ Feature Engineering
                                                                │
                                                                ▼
                                                   Train Multiple ML Models
                                                                │
                                                                ▼
                                                      Select Best (XGBoost)
                                                                │
                                                                ▼
                                                        Save Model (.pkl)
                                                                │
                                                                ▼
                                                      Streamlit Application
                                             ┌──────────────────┼──────────────────┐
                                             ▼                  ▼                  ▼
                                         Prediction       Health Report        Dashboard
```

---

## 📁 Suggested Folder Structure
```
AI_Health_Monitoring/
│
├── dataset/
│   └── diabetes_prediction_dataset.csv     # Raw clinical records (100k patients)
│
├── notebooks/
│   ├── 01_EDA.ipynb                        # Exploratory Data Analysis & plots
│   ├── 02_Preprocessing.ipynb              # Outlier handling & transformations
│   ├── 03_Model_Training.ipynb             # Training baselines & ensemble models
│   └── 04_Model_Evaluation.ipynb           # Model evaluation & feature importances
│
├── model/
│   ├── health_model.pkl                    # Serialized production model & metadata
│   ├── scaler.pkl                          # Standard scaler object
│   ├── encoder.pkl                         # One-hot encoder object
│   └── feature_importances.pkl             # Cached importances for the dashboard
│
├── reports/
│   └── prediction_history.csv              # Local prediction logging csv
│
├── app.py                                  # Multi-page Streamlit dashboard app
├── predict.py                              # Core inference wrapper
├── utils.py                                # PDF reporting, logging, and chart helpers
├── requirements.txt                        # Project dependencies
└── README.md                               # Project documentation
```

---

## 🛠️ Project Modules

- **Module 1 — Data Understanding**: Analyzing shape, features, data types, and class distributions (100,000 patients, 9 features, 8.5% diabetic class).
- **Module 2 — Exploratory Data Analysis (EDA)**: Visualizing numerical distributions (Age, BMI, HbA1c, Glucose), categorical pie charts (Gender), correlation heatmaps, and outlier box plots.
- **Module 3 — Data Preprocessing**: Removing duplicates, encoding categorical inputs (`gender`, `smoking_history`) using `OneHotEncoder`, scaling numerical values using `StandardScaler`, and split mapping (80% train, 20% test).
- **Module 4 — Machine Learning**: Training and comparing four classifiers: Logistic Regression, Decision Tree, Random Forest, and XGBoost. **XGBoost** is selected automatically as the production model due to its high F1-Score of **81.2%**.
- **Module 5 — Model Evaluation**: Evaluating the champion model on Accuracy (97.2%), Precision (98.5%), Recall (69.1%), F1-Score (81.2%), confusion matrix, and feature importances.
- **Module 6 — Save Model**: Serializing preprocessors and trained model configurations.
- **Module 7 — Streamlit Application**: Dynamic dashboard web app featuring a clinical theme and customized sidebar navigation.
- **Module 8 — Prediction Page**: Input validation interface for clinicians, outputting risk class, probability, health score, and interactive gauges.
- **Module 9 — Health Report**: Auto-generated personalized recommendation reports, with single-click clinical PDF download.
- **Module 10 — Clinical Dashboard**: Population statistics (aggregations of screened cohorts), risk distributions, and trend analysis charts.

---

## ⚡ Execution Instructions

### 1. Installation of Dependencies
Install the required packages listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 2. Model Training and Serialization
To run the automated data processing and machine learning training pipeline:
```bash
python train.py
```
This runs the clinical pipeline, compares the models, prints evaluation stats, and outputs the serialized model, scaler, and encoder files to the `model/` directory.

### 3. Generate Jupyter Notebooks
If you want to create or view the step-by-step notebooks (`notebooks/*.ipynb`):
```bash
python create_notebooks.py
```

### 4. Running the Streamlit Application
Launch the web interface locally:
```bash
streamlit run app.py
```

---

## 🧪 Clinical Vitals Ranges & Validation
- **Age**: 1 to 120 years.
- **BMI**: 10.0 to 80.0.
- **HbA1c**: 3.0% to 15.0%.
- **Blood Glucose**: 50 to 500 mg/dL.
- **Genders**: Female, Male, Other.
- **Smoking History**: never, No Info, current, former, ever, not current.

---

## 🚫 Disclaimer
This system is designed for **clinical screening support** and **informational support** purposes only. It is not an alternative to professional clinical diagnostics, medical checkups, or physician-prescribed treatment panels.
