import os
import pickle
import numpy as np
import pandas as pd
from utils import calculate_health_score

# Path configurations
MODEL_PATH = "model/health_model.pkl"
SCALER_PATH = "model/scaler.pkl"
ENCODER_PATH = "model/encoder.pkl"

class Predictor:
    def __init__(self):
        self.model_data = None
        self.model = None
        self.scaler = None
        self.encoder = None
        self.feature_names = None
        self._load_artifacts()
        
    def _load_artifacts(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please run train.py first.")
        if not os.path.exists(SCALER_PATH):
            raise FileNotFoundError(f"Scaler file not found at {SCALER_PATH}. Please run train.py first.")
        if not os.path.exists(ENCODER_PATH):
            raise FileNotFoundError(f"Encoder file not found at {ENCODER_PATH}. Please run train.py first.")
            
        with open(MODEL_PATH, "rb") as f:
            self.model_data = pickle.load(f)
            self.model = self.model_data["model"]
            self.feature_names = self.model_data["feature_names"]
            
        with open(SCALER_PATH, "rb") as f:
            self.scaler = pickle.load(f)
            
        with open(ENCODER_PATH, "rb") as f:
            self.encoder = pickle.load(f)
            
    def predict_risk(self, inputs):
        """
        Processes patient input features, runs inference, and returns clinical reports.
        inputs: dict containing: age, gender, bmi, hypertension, heart_disease, smoking_history, HbA1c_level, blood_glucose_level
        """
        # Convert inputs to DataFrame format
        df_input = pd.DataFrame([inputs])
        
        # Extract columns by preprocessing group
        numerical_cols = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
        categorical_cols = ['gender', 'smoking_history']
        binary_cols = ['hypertension', 'heart_disease']
        
        # Apply scaling and encoding
        scaled_nums = self.scaler.transform(df_input[numerical_cols])
        encoded_cats = self.encoder.transform(df_input[categorical_cols])
        binaries = df_input[binary_cols].values
        
        # Stack horizontal vector in matching order: Numerical first, Binary next, Categorical last
        X_processed = np.hstack([scaled_nums, binaries, encoded_cats])
        
        # Inference
        probability = float(self.model.predict_proba(X_processed)[0][1])
        
        # Clinical Risk Level Classification
        if probability >= 0.50:
            risk_level = "High Risk"
            risk_color = "#EF4444" # Red
        elif probability >= 0.15:
            risk_level = "Moderate Risk"
            risk_color = "#F59E0B" # Orange/Yellow
        else:
            risk_level = "Low Risk"
            risk_color = "#10B981" # Green
            
        # Health Score and Status
        health_score, status, score_color = calculate_health_score(probability, inputs)
        
        # Generate personalized recommendations
        recommendations = self._generate_recommendations(inputs, probability)
        
        return {
            "probability": probability,
            "risk_level": risk_level,
            "risk_color": risk_color,
            "health_score": health_score,
            "health_status": status,
            "score_color": score_color,
            "recommendations": recommendations
        }
        
    def _generate_recommendations(self, inputs, probability):
        recommendations = []
        
        # 1. Glucose check
        glucose = inputs['blood_glucose_level']
        if glucose >= 200:
            recommendations.append("Critical: Your blood glucose level suggests active diabetes. Immediately consult a primary care physician or endocrinologist for a formal diagnostic panel.")
        elif glucose >= 140:
            recommendations.append("Elevated Blood Glucose: Limit intake of high-glycemic index foods (white bread, sugar, pastries) and monitor fasting blood sugar weekly.")
        else:
            recommendations.append("Healthy Blood Glucose: Maintain your current carbohydrate balance and active lifestyle.")
            
        # 2. HbA1c check
        hba1c = inputs['HbA1c_level']
        if hba1c >= 6.5:
            recommendations.append("High HbA1c Level (>=6.5%): Indicative of diabetes range. Seek medical evaluation. A doctor may discuss management plans, including medication and structured dietary changes.")
        elif hba1c >= 5.7:
            recommendations.append("Prediabetes Warning (HbA1c 5.7-6.4%): High risk of developing type-2 diabetes. Reversible with lifestyle change: restrict simple sugar and increase physical exercise.")
        else:
            recommendations.append("Optimal HbA1c: Excellent long-term glycemic control. Keep up the healthy eating habits.")
            
        # 3. BMI check
        bmi = inputs['bmi']
        if bmi >= 30:
            recommendations.append("Obesity Range (BMI >= 30): Strongly associated with insulin resistance. Aim for a gradual 5-10% body weight reduction through a combination of caloric control and muscle-strengthening exercise.")
        elif bmi >= 25:
            recommendations.append("Overweight Range (BMI 25-29.9): Focus on portion control, reducing processed fats, and adding at least 150 minutes of aerobic exercise weekly.")
        elif bmi < 18.5:
            recommendations.append("Underweight Range (BMI < 18.5): Work with a nutritionist to design a nutrient-dense, calorie-positive meal plan to safely build healthy muscle mass.")
            
        # 4. Hypertension & Heart Disease
        ht = inputs['hypertension']
        hd = inputs['heart_disease']
        if ht == 1:
            recommendations.append("Hypertension Management: Reduce daily sodium intake below 1,500mg, monitor blood pressure, and consult your physician regarding cardiovascular screening.")
        if hd == 1:
            recommendations.append("Cardiovascular Care: Coordinate with a cardiologist. Implement a heart-healthy diet rich in omega-3, fiber, and lean proteins, and avoid high-stress activities.")
            
        # 5. Smoking
        sm = inputs['smoking_history']
        if sm == 'current':
            recommendations.append("Quit Smoking: Nicotine increases insulin resistance and doubles the risk of cardiovascular complications in prediabetic/diabetic patients. Seek local smoking cessation support services.")
        elif sm in ['ever', 'former', 'not current']:
            recommendations.append("Avoid Smoke Exposure: Since you have a history of smoking, continue avoiding active and secondhand smoke to preserve vascular health.")
            
        # 6. Global lifestyle tip
        if probability >= 0.15:
            recommendations.append("Structured Fitness Plan: Integrate 30 minutes of daily physical activity (such as swimming, walking, cycling) to directly assist your body's natural insulin pathway.")
            
        # Fallback if recommendations are empty
        if not recommendations:
            recommendations.append("Global Guidance: Maintain a balanced, high-fiber, low-sugar diet and stay active with regular physical checks annually.")
            
        return recommendations
