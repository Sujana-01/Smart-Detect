import os
import json
import pandas as pd


def export_results_csv():

    os.makedirs("reports", exist_ok=True)

    if not os.path.exists("results/results.json"):
        return None

    with open("results/results.json", "r") as file:
        results = json.load(file)

    errors = results["errors"]
    predictions = results["predictions"]

    data = []

    for i in range(len(errors)):

        data.append({

            "Record": i + 1,

            "Reconstruction Error": errors[i],

            "Prediction": "Anomaly" if predictions[i] else "Normal"

        })

    df = pd.DataFrame(data)

    csv_path = "reports/detection_results.csv"

    df.to_csv(csv_path, index=False)

    return csv_path