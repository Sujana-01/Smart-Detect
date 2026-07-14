from datetime import datetime
import os
import json
import matplotlib.pyplot as plt

from model import DeepAutoencoder
from utils import (
    load_dataset,
    preprocess_data,
    save_scaler
)


def train_ai(csv_file):

    # Load CSV
    df = load_dataset(csv_file)

    # Preprocess
    X_train, scaler = preprocess_data(df)

    # Create Autoencoder
    autoencoder = DeepAutoencoder(
        input_dim=X_train.shape[1]
    )

    # Train Model
    history = autoencoder.train(
        X_train,
        epochs=60,
        batch_size=64
    )

    # -----------------------------
    # Save Loss Curve
    # -----------------------------
    os.makedirs("graphs", exist_ok=True)

    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["loss"],
        label="Training Loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation Loss"
    )

    plt.title("Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()

    plt.savefig("graphs/loss_curve.png")
    plt.close()

    # -----------------------------
    # Save Model
    # -----------------------------
    autoencoder.save()

    # -----------------------------
    # Save Scaler
    # -----------------------------
    save_scaler(scaler)

    # -----------------------------
    # Save Training Information
    # -----------------------------
    os.makedirs("results", exist_ok=True)

    training_info = {
        "epochs": 60,
        "batch_size": 64,
        "training_loss": float(history.history["loss"][-1]),
        "validation_loss": float(history.history["val_loss"][-1]),
        "dataset_rows": int(df.shape[0]),
        "dataset_columns": int(df.shape[1]),
        "model_status": "Trained Successfully",
        "trained_on": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
    }

    with open("results/training_info.json", "w") as file:
        json.dump(training_info, file, indent=4)

    return history