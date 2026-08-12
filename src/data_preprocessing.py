from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = BASE_DIR / "data" / "diabetes.csv"


def load_data(path=None):
    """Load the dataset safely using pathlib."""
    if path is None:
        path = DEFAULT_DATA_PATH
    df = pd.read_csv(path)
    return df


def preprocess_data(df):
    """Clean, split, and scale the dataset."""
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
