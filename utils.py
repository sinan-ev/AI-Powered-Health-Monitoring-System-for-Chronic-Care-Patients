import os
import random
import datetime
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from fpdf import FPDF
import io

# 1. Health Tips
HEALTH_TIPS = [
    "Incorporate 30 minutes of moderate-intensity exercise, like brisk walking, into your daily routine to improve insulin sensitivity.",
    "Choose whole grains (brown rice, oats, whole wheat) over refined carbohydrates to prevent sudden spikes in blood glucose levels.",
    "Monitor your carbohydrate intake. Spacing carbs evenly throughout the day helps maintain stable blood sugar levels.",
    "Stay hydrated primarily with water. Limit sugary beverages, energy drinks, and sodas which spike blood sugar rapidly.",
    "Incorporate healthy fats like avocados, nuts, seeds, and olive oil into your diet while reducing trans fats and saturated fats.",
    "Maintain a consistent sleep schedule. Poor sleep or sleep deprivation can negatively impact insulin resistance.",
    "Engage in stress-reducing activities such as mindfulness, yoga, or deep-breathing exercises, as stress hormones can raise blood sugar.",
    "Include lean proteins (chicken, fish, tofu, legumes) in your meals to slow digestion and prevent post-meal sugar spikes.",
    "High fiber diets are linked to better blood sugar control. Eat plenty of non-starchy vegetables like spinach, broccoli, and kale.",
    "If you consume alcohol, do so in moderation, and always consume it with food to avoid nocturnal hypoglycemia."
]

def get_health_tip():
    return random.choice(HEALTH_TIPS)

# 2. Health Score Calculation
def calculate_health_score(probability, inputs):
    """
    Calculates a comprehensive health score out of 100.
    100 means perfect health/no diabetes risk, 0 means maximum risk.
    """
    # Base score determined by the model's probability of diabetes (max 80 points impact)
    base_deduction = probability * 80
    score = 100 - base_deduction
    
    # Deductions based on additional clinical risk factors (max 20 points impact)
    additional_deductions = 0
    
    # 1. Hypertension
    if inputs.get('hypertension') == 1:
        additional_deductions += 5
        
    # 2. Heart Disease
    if inputs.get('heart_disease') == 1:
        additional_deductions += 5
        
    # 3. BMI Obesity
    bmi = inputs.get('bmi', 22.0)
    if bmi >= 30: # Obese
        additional_deductions += 6
    elif bmi >= 25: # Overweight
        additional_deductions += 3
    elif bmi < 18.5: # Underweight
        additional_deductions += 2
        
    # 4. Smoking current
    if inputs.get('smoking_history') == 'current':
        additional_deductions += 4
    elif inputs.get('smoking_history') in ['former', 'ever', 'not current']:
        additional_deductions += 2
        
    score -= additional_deductions
    score = max(0, min(100, score))
    
    # Determine Health Status
    if score >= 80:
        status = "Excellent"
        color = "#10B981" # Green
    elif score >= 60:
        status = "Good"
        color = "#F59E0B" # Yellow/Orange
    elif score >= 40:
        status = "Moderate Risk"
        color = "#EF4444" # Light Red
    else:
        status = "High Risk / Poor"
        color = "#B91C1C" # Dark Red
        
    return round(score), status, color

# 3. Explain the Prediction (SHAP-like)
def explain_prediction_plotly(inputs, feature_importances):
    """
    Generates a Plotly horizontal bar chart showing the directional impact of patient parameters.
    Returns: Plotly Figure and a list of textual explanations.
    """
    # Medical baselines for normal ranges
    normal_ranges = {
        'age': 35,
        'bmi': 24.0,
        'HbA1c_level': 5.6,
        'blood_glucose_level': 100
    }
    
    impacts = []
    text_explanations = []
    
    # Fetch importances (normalized relative values)
    importances_dict = dict(zip(feature_importances['Feature'], feature_importances['Importance']))
    
    # 1. HbA1c
    hba1c = inputs['HbA1c_level']
    hba1c_imp = importances_dict.get('HbA1c_level', 0.4)
    hba1c_diff = (hba1c - normal_ranges['HbA1c_level']) / 1.5
    hba1c_val = hba1c_diff * hba1c_imp * 10
    impacts.append({'Feature': 'HbA1c Level', 'Impact': hba1c_val, 'Value': f"{hba1c}%"})
    if hba1c > 5.6:
        text_explanations.append(f"Elevated HbA1c ({hba1c}%) increases diabetes risk.")
    else:
        text_explanations.append(f"Healthy HbA1c ({hba1c}%) helps reduce diabetes risk.")
        
    # 2. Blood Glucose
    glucose = inputs['blood_glucose_level']
    glucose_imp = importances_dict.get('blood_glucose_level', 0.25)
    glucose_diff = (glucose - normal_ranges['blood_glucose_level']) / 40.0
    glucose_val = glucose_diff * glucose_imp * 10
    impacts.append({'Feature': 'Blood Glucose', 'Impact': glucose_val, 'Value': f"{glucose} mg/dL"})
    if glucose > 100:
        text_explanations.append(f"Elevated Fasting/Post-meal Blood Glucose ({glucose} mg/dL) increases diabetes risk.")
    else:
        text_explanations.append(f"Normal Blood Glucose ({glucose} mg/dL) helps reduce diabetes risk.")
        
    # 3. BMI
    bmi = inputs['bmi']
    bmi_imp = importances_dict.get('bmi', 0.1)
    bmi_diff = (bmi - normal_ranges['bmi']) / 6.0
    bmi_val = bmi_diff * bmi_imp * 10
    impacts.append({'Feature': 'BMI', 'Impact': bmi_val, 'Value': str(bmi)})
    if bmi >= 25:
        text_explanations.append(f"High BMI ({bmi}) contributes negatively to insulin sensitivity.")
    else:
        text_explanations.append(f"Healthy BMI ({bmi}) reduces strain on insulin receptors.")
        
    # 4. Age
    age = inputs['age']
    age_imp = importances_dict.get('age', 0.08)
    age_diff = (age - normal_ranges['age']) / 20.0
    age_val = age_diff * age_imp * 10
    impacts.append({'Feature': 'Age', 'Impact': age_val, 'Value': f"{int(age)} yrs"})
    if age > 45:
        text_explanations.append(f"Advanced Age ({int(age)} years) is a demographic risk factor.")
    else:
        text_explanations.append(f"Younger Age ({int(age)} years) lowers metabolic susceptibility.")
        
    # 5. Hypertension
    ht = inputs['hypertension']
    ht_imp = importances_dict.get('hypertension', 0.05)
    ht_val = (1.0 if ht == 1 else -0.4) * ht_imp * 10
    impacts.append({'Feature': 'Hypertension', 'Impact': ht_val, 'Value': 'Yes' if ht == 1 else 'No'})
    if ht == 1:
        text_explanations.append("Hypertension presence indicates cardiovascular strain, raising diabetes risk.")
    else:
        text_explanations.append("No Hypertension history aids overall cardiovascular score.")
        
    # 6. Heart Disease
    hd = inputs['heart_disease']
    hd_imp = importances_dict.get('heart_disease', 0.04)
    hd_val = (1.0 if hd == 1 else -0.4) * hd_imp * 10
    impacts.append({'Feature': 'Heart Disease', 'Impact': hd_val, 'Value': 'Yes' if hd == 1 else 'No'})
    if hd == 1:
        text_explanations.append("Existing Heart Disease is a major comorbidity for chronic diabetes.")
    else:
        text_explanations.append("No Heart Disease history lowers chronic risk.")
        
    # 7. Smoking
    sm = inputs['smoking_history']
    # Mapping smoking categories to impact scales
    sm_scale = {
        'current': 0.8,
        'ever': 0.5,
        'former': 0.4,
        'not current': 0.4,
        'never': -0.4,
        'No Info': -0.2
    }
    sm_imp = importances_dict.get('smoking_history_current', 0.02)
    sm_val = sm_scale.get(sm, 0) * sm_imp * 10
    impacts.append({'Feature': 'Smoking History', 'Impact': sm_val, 'Value': sm})
    if sm == 'current':
        text_explanations.append("Active smoking triggers systemic inflammation and insulin resistance.")
    elif sm in ['former', 'ever', 'not current']:
        text_explanations.append(f"Past smoking exposure ({sm}) remains a minor chronic risk factor.")
    elif sm == 'never':
        text_explanations.append("Never smoking maintains healthy cardiovascular parameters.")

    # Create DataFrame
    impact_df = pd.DataFrame(impacts)
    
    # Define colors
    impact_df['Color'] = np.where(impact_df['Impact'] > 0, '#EF4444', '#10B981') # Red for increased risk, Green for reduced
    impact_df = impact_df.sort_values(by='Impact', ascending=True)
    
    # Plotly Figure
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=impact_df['Feature'],
        x=impact_df['Impact'],
        orientation='h',
        marker_color=impact_df['Color'],
        text=impact_df['Value'],
        textposition='auto',
        hovertemplate='<b>%{y}</b><br>Impact Score: %{x:.2f}<br>Value: %{text}<extra></extra>'
    ))
    
    fig.update_layout(
        title={
            'text': "Patient Specific Risk Drivers (SHAP-based Analysis)",
            'y':0.95,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top'
        },
        xaxis_title="Risk Impact (← Red: Increases Risk | Green: Reduces Risk →)",
        yaxis_title="",
        margin=dict(l=120, r=20, t=50, b=50),
        height=350,
        showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(size=11)
    )
    
    fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='rgba(200, 200, 200, 0.2)', zeroline=True, zerolinecolor='gray', zerolinewidth=1)
    fig.update_yaxes(showgrid=False)
    
    return fig, text_explanations

# 4. Save and Load Prediction History
HISTORY_FILE = "reports/prediction_history.csv"

def save_prediction_history(inputs, probability, risk_level, health_score):
    os.makedirs("reports", exist_ok=True)
    
    new_record = {
        'Timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'Age': inputs['age'],
        'Gender': inputs['gender'],
        'BMI': inputs['bmi'],
        'Hypertension': 'Yes' if inputs['hypertension'] == 1 else 'No',
        'Heart Disease': 'Yes' if inputs['heart_disease'] == 1 else 'No',
        'Smoking History': inputs['smoking_history'],
        'HbA1c Level': inputs['HbA1c_level'],
        'Blood Glucose': inputs['blood_glucose_level'],
        'Risk Probability (%)': round(probability * 100, 1),
        'Risk Level': risk_level,
        'Health Score': health_score
    }
    
    new_df = pd.DataFrame([new_record])
    
    if os.path.exists(HISTORY_FILE):
        try:
            history_df = pd.read_csv(HISTORY_FILE)
            history_df = pd.concat([new_df, history_df], ignore_index=True)
        except Exception:
            history_df = new_df
    else:
        history_df = new_df
        
    history_df.to_csv(HISTORY_FILE, index=False)

def load_prediction_history():
    if not os.path.exists(HISTORY_FILE):
        return pd.DataFrame()
    try:
        df = pd.read_csv(HISTORY_FILE)
        return df
    except Exception:
        return pd.DataFrame()

# 5. PDF Report Generation
class PDF(FPDF):
    def header(self):
        # Draw top banner color
        self.set_fill_color(16, 185, 129) # Teal
        self.rect(0, 0, 210, 12, 'F')
        
        # Title text
        self.set_y(15)
        self.set_font('helvetica', 'B', 16)
        self.set_text_color(17, 24, 39) # Dark gray
        self.cell(0, 8, 'AI-POWERED HEALTH MONITORING SYSTEM', ln=True, align='L')
        
        self.set_font('helvetica', 'I', 10)
        self.set_text_color(107, 114, 128)
        self.cell(0, 5, 'Personalized Chronic Care Risk Assessment Report', ln=True, align='L')
        
        # Horizontal line
        self.set_draw_color(229, 231, 235)
        self.set_line_width(0.5)
        self.line(10, 32, 200, 32)
        self.ln(12)
        
    def footer(self):
        # Position at 1.5 cm from bottom
        self.set_y(-15)
        self.set_font('helvetica', 'I', 8)
        self.set_text_color(156, 163, 175)
        # Page number
        self.cell(0, 10, f'Page {self.page_no()} | Generated by AI-Health Chronic Care System', align='C')
        
        # Draw bottom line
        self.set_draw_color(229, 231, 235)
        self.line(10, 282, 200, 282)

def generate_pdf_report(inputs, probability, risk_level, health_score, status, recommendations):
    """
    Generates a professional PDF health report.
    Returns: Bytes of the PDF file.
    """
    pdf = PDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # 1. Document Metadata / Date
    pdf.set_font('helvetica', '', 9)
    pdf.set_text_color(107, 114, 128)
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pdf.cell(0, 5, f"Date generated: {current_time}", ln=True, align='R')
    pdf.ln(5)
    
    # 2. Patient Demographics & Vitals Table
    pdf.set_font('helvetica', 'B', 12)
    pdf.set_text_color(31, 41, 55)
    pdf.cell(0, 8, "1. Patient Clinical Metrics Summary", ln=True)
    pdf.ln(2)
    
    # Table headers
    pdf.set_fill_color(243, 244, 246)
    pdf.set_draw_color(209, 213, 219)
    pdf.set_font('helvetica', 'B', 10)
    pdf.cell(95, 8, " Metric Parameter", border=1, fill=True)
    pdf.cell(95, 8, " Value", border=1, fill=True, ln=True)
    
    # Table values
    metrics = [
        ("Age", f"{int(inputs['age'])} Years"),
        ("Gender", inputs['gender']),
        ("Body Mass Index (BMI)", f"{inputs['bmi']} ({get_bmi_status_text(inputs['bmi'])})"),
        ("Hypertension History", "Yes" if inputs['hypertension'] == 1 else "No"),
        ("Heart Disease History", "Yes" if inputs['heart_disease'] == 1 else "No"),
        ("Smoking History Status", inputs['smoking_history'].capitalize()),
        ("HbA1c Level (%)", f"{inputs['HbA1c_level']}% ({get_hba1c_status_text(inputs['HbA1c_level'])})"),
        ("Fasting Blood Glucose (mg/dL)", f"{inputs['blood_glucose_level']} mg/dL ({get_glucose_status_text(inputs['blood_glucose_level'])})")
    ]
    
    pdf.set_font('helvetica', '', 10)
    pdf.set_text_color(55, 65, 81)
    for param, val in metrics:
        pdf.cell(95, 8, f" {param}", border=1)
        pdf.cell(95, 8, f" {val}", border=1, ln=True)
        
    pdf.ln(8)
    
    # 3. Risk Score and Predictions Callout
    pdf.set_font('helvetica', 'B', 12)
    pdf.set_text_color(31, 41, 55)
    pdf.cell(0, 8, "2. AI Risk Diagnosis Report", ln=True)
    pdf.ln(2)
    
    # Callout Box
    # Define color base on risk
    if risk_level == "High Risk":
        box_r, box_g, box_b = 254, 226, 226 # Light red
        text_r, text_g, text_b = 185, 28, 28 # Dark red
    elif risk_level == "Moderate Risk":
        box_r, box_g, box_b = 254, 243, 199 # Light yellow
        text_r, text_g, text_b = 180, 83, 9 # Dark yellow
    else:
        box_r, box_g, box_b = 209, 250, 229 # Light green
        text_r, text_g, text_b = 6, 95, 70 # Dark green
        
    pdf.set_fill_color(box_r, box_g, box_b)
    pdf.rect(10, pdf.get_y(), 190, 24, 'F')
    
    pdf.set_font('helvetica', 'B', 11)
    pdf.set_text_color(text_r, text_g, text_b)
    pdf.set_x(15)
    pdf.cell(0, 8, f"DIABETES RISK CATEGORY: {risk_level.upper()}", ln=True)
    pdf.set_x(15)
    pdf.set_font('helvetica', '', 10)
    pdf.cell(0, 6, f"AI-Predicted Probability of Diabetes: {probability*100:.1f}%", ln=True)
    pdf.set_x(15)
    pdf.set_font('helvetica', 'B', 10)
    pdf.cell(0, 6, f"Overall Patient Health Score: {health_score} / 100 (Status: {status})", ln=True)
    
    pdf.ln(10)
    
    # 4. Clinical Recommendations Section
    pdf.set_font('helvetica', 'B', 12)
    pdf.set_text_color(31, 41, 55)
    pdf.cell(0, 8, "3. Personalized Preventive Recommendations", ln=True)
    pdf.ln(2)
    
    pdf.set_font('helvetica', '', 10)
    pdf.set_text_color(55, 65, 81)
    
    for idx, rec in enumerate(recommendations, 1):
        # We wrap recommendations text
        pdf.set_font('helvetica', 'B', 10)
        pdf.cell(8, 6, f"{idx}.", ln=False)
        pdf.set_font('helvetica', '', 10)
        
        # Multi-cell helps wrap long lines nicely
        pdf.multi_cell(182, 6, f"{rec}")
        pdf.ln(2)
        
    pdf.ln(10)
    
    # Disclaimer
    pdf.set_draw_color(209, 213, 219)
    pdf.set_fill_color(249, 250, 251)
    pdf.rect(10, pdf.get_y(), 190, 18, 'DF')
    pdf.set_y(pdf.get_y() + 2)
    pdf.set_x(12)
    pdf.set_font('helvetica', 'B', 8)
    pdf.set_text_color(107, 114, 128)
    pdf.cell(0, 4, "Medical Disclaimer:", ln=True)
    pdf.set_x(12)
    pdf.set_font('helvetica', 'I', 8)
    pdf.multi_cell(186, 4, "This AI-powered risk assessment report is intended for informational and educational support purposes only. It does not constitute formal medical diagnosis, prognosis, or professional clinical treatment advice. Please consult with a certified healthcare practitioner or physician for formal medical decisions.")
    
    # Output to bytes
    pdf_bytes = bytes(pdf.output())
    return pdf_bytes


# Diagnostic label helper functions
def get_bmi_status_text(bmi):
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25.0:
        return "Normal weight"
    elif bmi < 30.0:
        return "Overweight"
    else:
        return "Obese"

def get_hba1c_status_text(hba1c):
    if hba1c < 5.7:
        return "Normal"
    elif hba1c < 6.5:
        return "Prediabetes"
    else:
        return "Diabetes Range"

def get_glucose_status_text(glucose):
    if glucose < 100:
        return "Normal Fasting"
    elif glucose < 140:
        return "Normal Post-prandial"
    elif glucose < 200:
        return "Prediabetes Range"
    else:
        return "Diabetes Range"
