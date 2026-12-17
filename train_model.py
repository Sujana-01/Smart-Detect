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

    # ==========================================
    # 1. LOAD DATASET
    # ==========================================

    df = load_dataset(csv_file)

    # ==========================================
    # 2. PREPROCESS DATA
    # ==========================================

    X_train, scaler = preprocess_data(df)

    # ==========================================
    # 3. CREATE AUTOENCODER
    # ==========================================

    autoencoder = DeepAutoencoder(
        input_dim=X_train.shape[1]
    )

    # ==========================================
    # 4. TRAIN MODEL
    # ==========================================

    history = autoencoder.train(
        X_train,
        epochs=60,
        batch_size=64
    )

    # ==========================================
    # 5. SAVE TRAINING HISTORY
    # ==========================================

    os.makedirs(
        "results",
        exist_ok=True
    )

    training_history = {

        "epochs": list(
            range(
                1,
                len(
                    history.history["loss"]
                ) + 1
            )
        ),

        "training_loss": [

            float(value)

            for value in
            history.history["loss"]

        ],

        "validation_loss": [

            float(value)

            for value in
            history.history["val_loss"]

        ]

    }

    with open(
        "results/training_history.json",
        "w"
    ) as file:

        json.dump(
            training_history,
            file,
            indent=4
        )

    # ==========================================
    # 6. SAVE LOSS CURVE
    # ==========================================

    os.makedirs(
        "graphs",
        exist_ok=True
    )

    plt.figure(
        figsize=(10, 5)
    )

    plt.plot(

        training_history["epochs"],

        training_history["training_loss"],

        label="Training Loss"

    )

    plt.plot(

        training_history["epochs"],

        training_history["validation_loss"],

        label="Validation Loss"

    )

    plt.title(
        "Deep Autoencoder Training Performance"
    )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        "Loss"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        "graphs/loss_curve.png"
    )

    plt.close()

    # ==========================================
    # 7. SAVE TRAINED MODEL
    # ==========================================

    autoencoder.save()

    # ==========================================
    # 8. SAVE SCALER
    # ==========================================

    save_scaler(
        scaler
    )

    # ==========================================
    # 9. SAVE TRAINING INFORMATION
    # ==========================================

    training_info = {

        "dataset_name": os.path.basename(csv_file),

        "epochs": len(
            history.history["loss"]
        ),

        "batch_size": 64,

        "training_loss": float(

            history.history["loss"][-1]

        ),

        "validation_loss": float(

            history.history["val_loss"][-1]

        ),

        "dataset_rows": int(
            df.shape[0]
        ),

        "dataset_columns": int(
            df.shape[1]
        ),

        "numeric_features": int(
        X_train.shape[1]
      ),

        "feature_names": [

        column

        for column in
        df.select_dtypes(
        include=["number"]
        ).columns
 ],

        "model_status":
        "Trained Successfully",

        "trained_on":
        datetime.now().strftime(
            "%d-%m-%Y %H:%M:%S"
        )

    }

    with open(

        "results/training_info.json",

        "w"

    ) as file:

        json.dump(

            training_info,

            file,

            indent=4

        )

    return history