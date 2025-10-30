from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib
from data_preprocessing import load_data, preprocess_data

def train_model():
    df = load_data()
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)

    # Train a Logistic Regression model
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    # Evaluate the model
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("✅ Model trained successfully!")
    print(f"📊 Accuracy: {acc:.2f}")
    print(classification_report(y_test, y_pred))

    # Save model and scaler
    joblib.dump(model, "../models/diabetes_model.pkl")
    joblib.dump(scaler, "../models/scaler.pkl")

if __name__ == "__main__":
    train_model()
