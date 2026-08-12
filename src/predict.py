from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "diabetes_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"


def predict_diabetes(input_data):
    """Load trained model & scaler using pathlib and predict diabetes status."""
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    columns = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ]
    input_df = pd.DataFrame([input_data], columns=columns)

    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)
    return "Diabetic" if prediction[0] == 1 else "Non-Diabetic"


if __name__ == "__main__":
    sample_data = [6, 148, 72, 35, 0, 33.6, 0.627, 50]
    print("Prediction:", predict_diabetes(sample_data))
