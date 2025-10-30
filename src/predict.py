import joblib
import numpy as np
import pandas as pd

def predict_diabetes(input_data):
    model = joblib.load("../models/diabetes_model.pkl")
    scaler = joblib.load("../models/scaler.pkl")

    columns = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigreeFunction","Age"]
    input_df = pd.DataFrame([input_data], columns=columns)
    
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)
    return "Diabetic" if prediction[0] == 1 else "Non-Diabetic"

if __name__ == "__main__":
    sample_data = [6,148,72,35,0,33.6,0.627,50]
    print("Prediction:", predict_diabetes(sample_data))
