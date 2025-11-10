# Week 5 Assignment: Understanding the AI Development Workflow
# Project: Predicting Patient Readmission Risk (Case Study Application)
# Model: Interpretable Logistic Regression (chosen for clinical trust)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, classification_report, f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt

print("--- Part 2: Hospital Readmission Prediction Workflow ---")

# =================================================================
# 1. Data Acquisition and Preprocessing (Using a Proxy Clinical Dataset)
# =================================================================

# We use a synthetic/proxy dataset for demonstration. 
# Real-world data would be sourced from EHRs.
# Proxy data simulates features like Age, LOS (time), Diagnosis (creatinine), and Readmission (DEATH_EVENT)
try:
    # Creating a synthetic dataset based on clinical features
    data = pd.DataFrame({
        'Age': np.random.randint(40, 95, 300),
        'Smoking': np.random.randint(0, 2, 300),
        'Diabetes': np.random.randint(0, 2, 300),
        'LOS_Days': np.random.randint(1, 15, 300), # Length of Stay (LOS)
        'Creatinine_Level': np.random.uniform(0.5, 3.5, 300), # Proxy for complex clinical factor/diagnosis
        'Anaemia': np.random.randint(0, 2, 300),
        'Readmission_30d': np.random.choice([0, 1], 300, p=[0.85, 0.15]) # Target (15% readmission rate)
    })
    
    # Introduce an ethical/bias proxy: high creatinine level leads to readmission more often
    data.loc[data['Creatinine_Level'] > 3.0, 'Readmission_30d'] = 1 
    
    print(f"\n1. Data Loaded. Shape: {data.shape}")

except Exception as e:
    print(f"Error loading data: {e}. Please ensure you are running in an environment that allows dataset creation.")
    exit()


# 2. Preprocessing Steps
# ------------------------
# A. Feature Engineering Proxy (Comorbidity Index)
data['Comorbidity_Index'] = data['Smoking'] + data['Diabetes'] + data['Anaemia']

# B. Scaling (Normalization)
# Scale continuous numerical features to prevent large values from dominating
continuous_features = ['Age', 'LOS_Days', 'Creatinine_Level', 'Comorbidity_Index']
scaler = StandardScaler()
data[continuous_features] = scaler.fit_transform(data[continuous_features])
print("   Preprocessing: Features scaled and 'Comorbidity Index' engineered.")


# 3. Define X and Y, and Split Data
# ----------------------------------
TARGET = 'Readmission_30d'
X = data.drop(TARGET, axis=1)
y = data[TARGET]

# Split: 70% Train, 15% Validation (implicit via cross-val), 15% Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)
print(f"   Data Split: Training={len(X_train)} samples, Test={len(X_test)} samples.")


# =================================================================
# 2. Model Development (Logistic Regression with L1 Regularization)
# =================================================================

# We use L1 penalty (LASSO) for sparsity and interpretability
# C (Inverse of regularization strength) is a hyperparameter
model = LogisticRegression(penalty='l1', C=0.5, solver='liblinear', random_state=42)

print("\n2. Training Logistic Regression Model (L1 Regularization)...")
model.fit(X_train, y_train)

# Predict on the test set
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1] # Probability of Readmission (1)


# =================================================================
# 3. Evaluation and Interpretability
# =================================================================

print("\n3. Model Evaluation and Interpretability...")

# A. Evaluation Metrics (Recall is paramount in healthcare)
cm = confusion_matrix(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f} (Accuracy of positive predictions)")
print(f"Recall: {recall:.4f} (Ability to find all actual readmissions - CRITICAL)")
print(f"F1 Score: {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Readmission', 'Readmission']))

print("\nHypothetical Confusion Matrix:")
# 

# B. Interpretability (Key for Clinical Trust)
# Print the coefficients (weights) of the model
print("\nModel Interpretability (Coefficient Analysis - Odds Ratios):")
coefficients = pd.Series(model.coef_[0], index=X.columns)
coefficients = coefficients.sort_values(ascending=False)

print("Feature Weight (Positive = Increased Readmission Risk):")
print(coefficients)

# C. Concept Drift Monitoring Check (Post-Deployment Setup)
# Set up a simulation check for a feature that might drift (e.g., Creatinine_Level)
initial_mean_creatinine = data['Creatinine_Level'].mean()
new_mean_creatinine = 0.5 # Assume creatinine levels are trending higher post-deployment

print("\n4. Concept Drift Monitoring Check:")
print(f"Initial Mean Creatinine (Scaled): {initial_mean_creatinine:.4f}")
print(f"Current Mean Creatinine (Scaled): {new_mean_creatinine:.4f} (Simulated Drift)")

if abs(initial_mean_creatinine - new_mean_creatinine) > 0.4:
    print("   ALERT: Significant data drift detected in Creatinine_Level. Model retraining required.")
else:
    print("   Data distribution remains stable.")

# Plot the most important feature's contribution
plt.figure(figsize=(10, 5))
coefficients.head(5).plot(kind='bar', color='skyblue')
plt.title('Top 5 Features Driving Readmission Risk (Model Coefficients)')
plt.ylabel('Coefficient Magnitude (Risk Contribution)')
plt.xlabel('Feature')
plt.show() #