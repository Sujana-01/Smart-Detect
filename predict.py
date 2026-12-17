import os
import json
import numpy as np
import matplotlib.pyplot as plt

from model import DeepAutoencoder
from utils import load_dataset, load_scaler


def detect_anomalies(csv_file):
    """
    Detect anomalies using the trained Deep Autoencoder.
    """

    # ==========================================
    # 1. LOAD DATASET
    # ==========================================

    df = load_dataset(csv_file)

    # Keep only numeric columns
    numeric_df = df.select_dtypes(include=["number"])

    # Check whether numeric data exists
    if numeric_df.empty:
        raise ValueError(
            "The uploaded CSV does not contain numeric columns."
        )

    # Fill missing values
    numeric_df = numeric_df.fillna(
        numeric_df.mean()
    )

    # ==========================================
    # 2. LOAD TRAINED SCALER
    # ==========================================

    scaler = load_scaler()

    # Important:
    # Do NOT fit a new scaler here.
    # Use the scaler created during training.

    X = scaler.transform(numeric_df)

    # ==========================================
    # 3. LOAD TRAINED AUTOENCODER
    # ==========================================

    autoencoder = DeepAutoencoder.load()

    # ==========================================
    # 4. RECONSTRUCT DATA
    # ==========================================

    reconstructed = autoencoder.predict(X)

    # ==========================================
    # 5. CALCULATE RECONSTRUCTION ERROR
    # ==========================================

    mse = np.mean(
        np.square(X - reconstructed),
        axis=1
    )

    # ==========================================
    # 6. CALCULATE ANOMALY THRESHOLD
    # ==========================================

    threshold = np.percentile(
        mse,
        95
    )

    # ==========================================
    # 7. CLASSIFY ANOMALIES
    # ==========================================

    predictions = mse > threshold

    anomaly_count = int(
        np.sum(predictions)
    )

    normal_count = int(
        len(predictions) - anomaly_count
    )

    total_records = int(
        len(predictions)
    )

    anomaly_percentage = round(
        (anomaly_count / total_records) * 100,
        2
    ) if total_records > 0 else 0

    # ==========================================
    # 8. CREATE DETAILED RECORD RESULTS
    # ==========================================

    detailed_results = []

    for index, error in enumerate(mse):

        detailed_results.append({

            "record_number": index + 1,

            "reconstruction_error": float(error),

            "status": (
                "Anomaly"
                if predictions[index]
                else "Normal"
            )

        })

    # ==========================================
    # 9. SAVE RECONSTRUCTION ERROR GRAPH
    # ==========================================

    os.makedirs(
        "graphs",
        exist_ok=True
    )

    plt.figure(
        figsize=(10, 5)
    )

    plt.plot(
        mse,
        label="Reconstruction Error"
    )

    plt.axhline(
        y=threshold,
        linestyle="--",
        label="Anomaly Threshold"
    )

    plt.xlabel(
        "Sample Index"
    )

    plt.ylabel(
        "Reconstruction Error"
    )

    plt.title(
        "Deep Autoencoder Reconstruction Error"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        "graphs/reconstruction_error.png"
    )

    plt.close()

    # ==========================================
    # 10. SAVE PIE CHART
    # ==========================================

    plt.figure(
        figsize=(6, 6)
    )

    plt.pie(

        [
            normal_count,
            anomaly_count
        ],

        labels=[
            "Normal",
            "Anomalies"
        ],

        autopct="%1.1f%%",

        startangle=90

    )

    plt.title(
        "Normal vs Anomaly Distribution"
    )

    plt.tight_layout()

    plt.savefig(
        "graphs/anomaly_pie.png"
    )

    plt.close()

    # ==========================================
    # 11. SAVE MAIN RESULTS
    # ==========================================

    results = {

        "total_records": total_records,

        "normal_records": normal_count,

        "anomaly_records": anomaly_count,

        "anomaly_percentage": anomaly_percentage,

        "threshold": float(threshold),

        "errors": [
            float(error)
            for error in mse
        ],

        "predictions": [
            bool(prediction)
            for prediction in predictions
        ],

        "detailed_results": detailed_results

    }

    os.makedirs(
        "results",
        exist_ok=True
    )

    with open(
        "results/results.json",
        "w"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    return results