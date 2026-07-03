import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

def run_pipeline():
    print("=" * 60)
    print("AI-Powered Health Monitoring: Model Training & Evaluation")
    print("=" * 60)
    
    # ----------------------------------------------------
    # MODULE 1: Data Understanding
    # ----------------------------------------------------
    print("\n--- Module 1: Data Understanding ---")
    data_path = "dataset/diabetes_prediction_dataset.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
        
    df = pd.read_csv(data_path)
    
    num_patients = len(df)
    num_features = df.shape[1] - 1  # Excluding target 'diabetes'
    dtypes = df.dtypes.to_dict()
    missing_values = df.isnull().sum().sum()
    duplicate_rows = df.duplicated().sum()
    
    print(f"Total Patients: {num_patients}")
    print(f"Number of Features: {num_features}")
    print(f"Missing Values: {missing_values}")
    print(f"Duplicate Rows: {duplicate_rows}")
    
    class_dist = df['diabetes'].value_counts()
    healthy_count = class_dist.get(0, 0)
    diabetic_count = class_dist.get(1, 0)
    print(f"Target Classes: Healthy = {healthy_count} ({healthy_count/num_patients*100:.2f}%), "
          f"Diabetic = {diabetic_count} ({diabetic_count/num_patients*100:.2f}%)")
    
    # ----------------------------------------------------
    # MODULE 3: Data Preprocessing
    # ----------------------------------------------------
    print("\n--- Module 3: Data Preprocessing ---")
    # Remove duplicates
    if duplicate_rows > 0:
        print(f"Removing {duplicate_rows} duplicate rows...")
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"New dataset size: {len(df)} patients")
        
    # Split features and target
    X = df.drop(columns=['diabetes'])
    y = df['diabetes']
    
    # Train-test split (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
    
    # Identify feature types
    categorical_cols = ['gender', 'smoking_history']
    numerical_cols = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
    binary_cols = ['hypertension', 'heart_disease']
    
    # Encode categorical variables
    encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    X_train_encoded = encoder.fit_transform(X_train[categorical_cols])
    X_test_encoded = encoder.transform(X_test[categorical_cols])
    
    encoded_feature_names = encoder.get_feature_names_out(categorical_cols)
    
    # Scale numerical features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train[numerical_cols])
    X_test_scaled = scaler.transform(X_test[numerical_cols])
    
    # Combine processed features
    # Order of features: Numerical first, Binary next, Categorical encoded last
    X_train_processed = np.hstack([
        X_train_scaled, 
        X_train[binary_cols].values, 
        X_train_encoded
    ])
    X_test_processed = np.hstack([
        X_test_scaled, 
        X_test[binary_cols].values, 
        X_test_encoded
    ])
    
    feature_names = numerical_cols + binary_cols + list(encoded_feature_names)
    print(f"Preprocessed features shape: {X_train_processed.shape}")
    print(f"Processed Features: {feature_names}")
    
    # Save Preprocessing objects to model/
    os.makedirs("model", exist_ok=True)
    with open("model/encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)
    with open("model/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("Saved encoder.pkl and scaler.pkl to model/")
    
    # ----------------------------------------------------
    # MODULE 4: Machine Learning
    # ----------------------------------------------------
    print("\n--- Module 4: Machine Learning (Model Training) ---")
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42, eval_metric='logloss')
    }
    
    comparison_results = []
    trained_models = {}
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_processed, y_train)
        trained_models[name] = model
        
        # Predictions
        y_pred = model.predict(X_test_processed)
        y_prob = model.predict_proba(X_test_processed)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)
        
        comparison_results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1 Score": f1,
            "AUC-ROC": auc
        })
        
    # Compare Models
    results_df = pd.DataFrame(comparison_results)
    print("\nModel Comparison Table:")
    print(results_df.to_markdown(index=False))
    
    # Automatically select the best model (using F1 Score as selection criteria for medical classification)
    best_model_row = results_df.loc[results_df['F1 Score'].idxmax()]
    best_model_name = best_model_row['Model']
    best_model = trained_models[best_model_name]
    print(f"\n[BEST MODEL] Best Model Selected: {best_model_name} with F1-Score of {best_model_row['F1 Score']:.4f}")
    
    # ----------------------------------------------------
    # MODULE 5 & 6: Model Evaluation & Save Model
    # ----------------------------------------------------
    print(f"\n--- Module 5: Evaluating & Saving Best Model ({best_model_name}) ---")
    
    # Evaluate best model predictions
    y_pred_best = best_model.predict(X_test_processed)
    y_prob_best = best_model.predict_proba(X_test_processed)[:, 1]
    
    best_acc = accuracy_score(y_test, y_pred_best)
    best_prec = precision_score(y_test, y_pred_best)
    best_rec = recall_score(y_test, y_pred_best)
    best_f1 = f1_score(y_test, y_pred_best)
    best_auc = roc_auc_score(y_test, y_prob_best)
    
    print(f"Accuracy:  {best_acc:.4f}")
    print(f"Precision: {best_prec:.4f}")
    print(f"Recall:    {best_rec:.4f}")
    print(f"F1 Score:  {best_f1:.4f}")
    print(f"AUC-ROC:   {best_auc:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_best)
    print("\nConfusion Matrix:")
    print(f"True Negative (Healthy): {cm[0][0]} | False Positive (Type I Error): {cm[0][1]}")
    print(f"False Negative (Type II Error): {cm[1][0]} | True Positive (Diabetic): {cm[1][1]}")
    
    # Feature Importance (if tree-based)
    feature_importances = None
    if hasattr(best_model, "feature_importances_"):
        feature_importances = best_model.feature_importances_
    elif hasattr(best_model, "coef_"):
        # For logistic regression, take absolute values of coefficients
        feature_importances = np.abs(best_model.coef_[0])
        feature_importances = feature_importances / np.sum(feature_importances) # Normalize
        
    if feature_importances is not None:
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': feature_importances
        }).sort_values(by='Importance', ascending=False)
        print("\nFeature Importances:")
        print(importance_df.to_markdown(index=False))
        
        # Save feature importances to a pickle file for Streamlit Dashboard module
        with open("model/feature_importances.pkl", "wb") as f:
            pickle.dump(importance_df, f)
            
    # Save the best model
    with open("model/health_model.pkl", "wb") as f:
        pickle.dump({
            "model_name": best_model_name,
            "model": best_model,
            "feature_names": feature_names,
            "categorical_cols": categorical_cols,
            "numerical_cols": numerical_cols,
            "binary_cols": binary_cols,
            "performance": {
                "accuracy": best_acc,
                "precision": best_prec,
                "recall": best_rec,
                "f1_score": best_f1,
                "auc_roc": best_auc,
                "comparison": results_df.to_dict(orient='records')
            }
        }, f)
    print("Saved health_model.pkl containing the model and metadata to model/")
    print("\n[OK] Training pipeline completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    run_pipeline()
