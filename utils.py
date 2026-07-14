import os
import joblib
import pandas as pd

from sklearn.preprocessing import MinMaxScaler


def load_dataset(file_path):
    """
    Load CSV dataset.
    """

    try:
        df = pd.read_csv(file_path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(file_path, encoding="latin1")

    return df


def preprocess_data(df):
    """
    Keep only numeric columns and normalize data.
    """

    # Remove non-numeric columns
    df = df.select_dtypes(include=["number"])

    # Fill missing values
    df = df.fillna(df.mean())

    # Normalize data
    scaler = MinMaxScaler()

    data = scaler.fit_transform(df)

    return data, scaler


def save_scaler(scaler, folder="saved_model"):
    """
    Save the fitted scaler.
    """

    os.makedirs(folder, exist_ok=True)

    joblib.dump(
        scaler,
        os.path.join(folder, "scaler.pkl")
    )


def load_scaler(folder="saved_model"):
    """
    Load saved scaler.
    """

    return joblib.load(
        os.path.join(folder, "scaler.pkl")
    )