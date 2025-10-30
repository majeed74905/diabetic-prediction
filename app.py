import streamlit as st
import joblib
import numpy as np

st.title("🩺 Diabetes Prediction App")
st.write("Enter the details below to predict whether the person is diabetic or not.")

model = joblib.load("models/diabetes_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Input fields
preg = st.number_input("Pregnancies", 0)
glucose = st.number_input("Glucose Level", 0)
bp = st.number_input("Blood Pressure", 0)
skin = st.number_input("Skin Thickness", 0)
insulin = st.number_input("Insulin", 0)
bmi = st.number_input("BMI", 0.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.0)
age = st.number_input("Age", 0)

if st.button("Predict"):
    data = np.array([preg, glucose, bp, skin, insulin, bmi, dpf, age]).reshape(1, -1)
    scaled = scaler.transform(data)
    pred = model.predict(scaled)
    st.success("Result: 🩸 **Diabetic**" if pred[0] == 1 else "✅ **Non-Diabetic**")
