import os
import logging
from pathlib import Path
from flask import Flask, render_template, request, jsonify, redirect, url_for, session
import joblib
import numpy as np
import pandas as pd

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Secret key required for Flask session handling
app.secret_key = os.environ.get("SECRET_KEY", "diabetic-prediction-secret-key-default")

# Define base paths using pathlib for OS independence
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "diabetes_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"

# Feature column definitions matching model training order
FEATURE_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

# Load machine learning model and scaler safely
model = None
scaler = None

try:
    if MODEL_PATH.exists() and SCALER_PATH.exists():
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        logger.info("✅ ML Model and Scaler loaded successfully.")
    else:
        logger.error(f"❌ Model or Scaler file not found. Paths checked: {MODEL_PATH}, {SCALER_PATH}")
except Exception as e:
    logger.error(f"❌ Error loading model/scaler: {e}")


@app.route("/", methods=["GET"])
def index():
    """Render main landing page with clean prediction form."""
    result_data = session.pop("prediction_result", None)
    if result_data:
        return render_template(
            "index.html",
            prediction_text=result_data.get("prediction_text"),
            is_diabetic=result_data.get("is_diabetic"),
            probability=result_data.get("probability"),
            inputs=result_data.get("inputs"),
            feature_names=FEATURE_NAMES
        )
    return render_template("index.html", feature_names=FEATURE_NAMES)


@app.route("/result", methods=["GET"])
def result():
    """GET endpoint for displaying prediction result via POST/Redirect/GET pattern."""
    result_data = session.pop("prediction_result", None)
    if not result_data:
        return redirect(url_for("index"))
    return render_template(
        "index.html",
        prediction_text=result_data.get("prediction_text"),
        is_diabetic=result_data.get("is_diabetic"),
        probability=result_data.get("probability"),
        inputs=result_data.get("inputs"),
        feature_names=FEATURE_NAMES
    )


@app.route("/health", methods=["GET"])
def health_check():
    """Render health check endpoint."""
    is_ready = model is not None and scaler is not None
    status_code = 200 if is_ready else 503
    return jsonify({
        "status": "ok" if is_ready else "degraded",
        "model_loaded": is_ready
    }), status_code


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """Process prediction and redirect to result using POST/Redirect/GET pattern."""
    if request.method == "GET":
        return redirect(url_for("index"))

    if model is None or scaler is None:
        error_msg = "Model or scaler is not loaded properly on the server."
        if request.is_json:
            return jsonify({"status": "error", "message": error_msg}), 500
        return render_template("index.html", error=error_msg, feature_names=FEATURE_NAMES)

    try:
        inputs = {}
        input_list = []

        if request.is_json:
            json_data = request.get_json() or {}
            for feature in FEATURE_NAMES:
                val = json_data.get(feature)
                if val is None:
                    return jsonify({"status": "error", "message": f"Missing feature: {feature}"}), 400
                inputs[feature] = float(val)
                input_list.append(float(val))
        else:
            for feature in FEATURE_NAMES:
                val = request.form.get(feature)
                if val is None or val.strip() == "":
                    error_msg = f"Please provide a valid value for {feature}."
                    return render_template("index.html", error=error_msg, feature_names=FEATURE_NAMES, inputs=request.form)
                inputs[feature] = float(val)
                input_list.append(float(val))

        # Scale inputs and make prediction
        input_df = pd.DataFrame([input_list], columns=FEATURE_NAMES)
        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]

        # Calculate prediction probability if supported
        probability = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(scaled_input)[0]
            probability = float(probs[1])  # Probability of being diabetic

        is_diabetic = bool(prediction == 1)
        result_text = "Diabetic" if is_diabetic else "Non-Diabetic"

        if request.is_json:
            response_payload = {
                "status": "success",
                "prediction": result_text,
                "is_diabetic": is_diabetic,
            }
            if probability is not None:
                response_payload["probability"] = round(probability * 100, 2)
            return jsonify(response_payload), 200

        prob_percent = round(probability * 100, 1) if probability is not None else None

        # Store one-time prediction result in session and redirect (PRG Pattern)
        session["prediction_result"] = {
            "prediction_text": result_text,
            "is_diabetic": is_diabetic,
            "probability": prob_percent,
            "inputs": inputs
        }

        return redirect(url_for("result"))

    except ValueError:
        error_msg = "Invalid input: Please enter numeric values for all fields."
        if request.is_json:
            return jsonify({"status": "error", "message": error_msg}), 400
        return render_template("index.html", error=error_msg, feature_names=FEATURE_NAMES, inputs=request.form)

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        error_msg = "An error occurred while processing your prediction request."
        if request.is_json:
            return jsonify({"status": "error", "message": error_msg}), 500
        return render_template("index.html", error=error_msg, feature_names=FEATURE_NAMES, inputs=request.form)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
