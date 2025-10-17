# -*- coding: utf-8 -*-
"""
Coronary Artery Disease Prediction (Local Version)
Author: Veda Sai Priya
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from flask import Flask, request, jsonify
import os

# -------------------------------
# STEP 1: Load the dataset
# -------------------------------
# Replace with your local dataset path
data = pd.read_csv('Heart_Disease_Prediction.csv')

# Handle missing values (if any)
data = data.dropna()

# Encode categorical variables
label_encoder = LabelEncoder()
for column in data.select_dtypes(include=['object']).columns:
    data[column] = label_encoder.fit_transform(data[column])

# Separate features and target
X = data.drop('Heart Disease', axis=1)
y = data['Heart Disease']

# Normalize features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------------------
# STEP 2: Train the model
# -------------------------------
model = SVC(kernel='rbf', probability=True, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)
print(f'Test Accuracy: {test_acc * 100:.2f}%')

# -------------------------------
# STEP 3: Save model and scaler
# -------------------------------
joblib.dump(model, 'kernel_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("Model and Scaler saved successfully!")

# -------------------------------
# STEP 4: Flask API for prediction
# -------------------------------
app = Flask(__name__)

# Load saved model and scaler
model = joblib.load('kernel_model.pkl')
scaler = joblib.load('scaler.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    features = np.array([data['features']])
    scaled_features = scaler.transform(features)
    prediction = model.predict(scaled_features)
    probability = model.predict_proba(scaled_features)[0]
    
    result = {
        'prediction': int(prediction[0]),
        'probability': {
            'no_disease': float(probability[0]),
            'disease': float(probability[1])
        }
    }
    return jsonify(result)

if __name__ == '__main__':
    print("Server running at: http://127.0.0.1:5000")
    app.run(debug=True)
