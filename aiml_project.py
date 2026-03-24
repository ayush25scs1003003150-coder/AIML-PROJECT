# ----------------------------------------------------------
# AI-based Regulation System for Gene Editing in Insects
# (Based on the Steps + Algorithm from your PDF)
# ----------------------------------------------------------

import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# ----------------------------------------------------------
# STEP 1: Collect ecological, genetic & environmental data
# ----------------------------------------------------------

# Sample dataset (in real case, load real biological data)
data = pd.DataFrame({
    "population": [1200, 800, 1500, 400, 950, 300],
    "spread_rate": [0.8, 0.5, 0.9, 0.3, 0.6, 0.2],
    "genetic_change_level": [0.7, 0.4, 0.8, 0.2, 0.5, 0.1],
    "environment_sensitivity": [0.9, 0.6, 0.95, 0.4, 0.55, 0.3],
    "risk": [1, 0, 1, 0, 0, 0]   # 1 = HIGH RISK, 0 = LOW RISK
})

print("\nCollected Data:\n", data)

# ----------------------------------------------------------
# STEP 2: Pre-processing the data (normalize all ecological parameters)
# ----------------------------------------------------------

X = data.drop("risk", axis=1) 
y = data["risk"] 

scaler = StandardScaler() 
X_scaled = scaler.fit_transform(X)

# ----------------------------------------------------------
# STEP 3: Select AI model (Random Forest used here) classification and ecological modelling
# ----------------------------------------------------------

model = RandomForestClassifier()

# ----------------------------------------------------------
# STEP 4: Train the model to recognise pattern b/w ecological data and risk level)
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42)

model.fit(X_train, y_train) 

# ----------------------------------------------------------
# STEP 5 & 6: Input modified insect data
# ----------------------------------------------------------

# Sample modified insect data
modified_insect = np.array([[1300, 0.85, 0.75, 0.92]])

modified_scaled = scaler.transform(modified_insect)

# ----------------------------------------------------------
# STEP 7: Predict ecological risk
# ----------------------------------------------------------

predicted_risk = model.predict(modified_scaled)[0]
risk_probability = model.predict_proba(modified_scaled)[0][1]

print("\nPredicted Risk Level (0=LOW, 1=HIGH):", predicted_risk)
print("Risk Probability:", risk_probability)

# ----------------------------------------------------------
# STEP 8: Decision Making
# ----------------------------------------------------------

threshold = 0.50 

if risk_probability >= threshold:
    decision = "NOT SAFE – Reject Release or Re-Edit"
else:
    decision = "SAFE – Allowed for Controlled Release"

print("\nFinal Decision:", decision)

# ----------------------------------------------------------
# STEP 9: Generate Summary Report
# ----------------------------------------------------------

report = f"""
---------------- REPORT ----------------
Modified Insect Analysis
Population: 1300
Spread Rate: 0.85
Genetic Change: 0.75
Environmental Sensitivity: 0.92

Predicted Ecological Risk Probability: {risk_probability:.2f}

Decision: {decision}
----------------------------------------
"""

print(report)
