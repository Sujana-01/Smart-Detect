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

    # Load dataset
    df = load_dataset(csv_file)

    # Keep only numeric columns
    numeric_df = df.select_dtypes(include=["number"])

    # Fill missing values
    numeric_df = numeric_df.fillna(numeric_df.mean())

    # Load scaler
    scaler = load_scaler()

    # Scale data
    X = scaler.transform(numeric_df)

    # Load trained model
    autoencoder = DeepAutoencoder.load()

    # Reconstruct data
    reconstructed = autoencoder.predict(X)

    # Reconstruction error
    mse = np.mean(np.square(X - reconstructed), axis=1)

    # Threshold (95th percentile)
    threshold = np.percentile(mse, 95)
     
    # Save Reconstruction Error Graph
    os.makedirs("graphs", exist_ok=True)

    plt.figure(figsize=(10,5))

    plt.plot(
      mse,
      color="blue",
      label="Reconstruction Error"
    )

    plt.axhline(
    y=threshold,
    color="red",
    linestyle="--",
    label="Threshold"
)

    plt.xlabel("Sample Index")
    plt.ylabel("Reconstruction Error")
    plt.title("Reconstruction Error")
    plt.legend()

    plt.tight_layout()

    plt.savefig("graphs/reconstruction_error.png")

    plt.close()

    # Detect anomalies
    predictions = mse > threshold

    anomaly_count = int(np.sum(predictions))
    normal_count = len(predictions) - anomaly_count

    # -----------------------------
    # Save Detection Results
    # -----------------------------
    results = {
        "total_records": len(predictions),
        "normal_records": normal_count,
        "anomaly_records": anomaly_count,
        "threshold": float(threshold),
        "errors": mse.tolist(),
        "predictions": predictions.tolist()
    }

    os.makedirs("results", exist_ok=True)

    with open("results/results.json", "w") as file:
        json.dump(results, file, indent=4)

    # -----------------------------
    # Save Pie Chart
    # -----------------------------

    plt.figure(figsize=(6, 6))

    plt.pie(
       [normal_count, anomaly_count],
       labels=["Normal", "Anomalies"],
       autopct="%1.1f%%",
       startangle=90
    )

    plt.title("Normal vs Anomaly Records")

    plt.savefig("graphs/anomaly_pie.png")

    plt.close()

    return results