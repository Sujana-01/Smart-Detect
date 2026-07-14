import json
import os
from datetime import datetime

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image
)

from reportlab.lib.styles import getSampleStyleSheet


def generate_report():

    styles = getSampleStyleSheet()

    pdf = SimpleDocTemplate(
        "reports/SmartDetect_Report.pdf"
    )

    elements = []

    os.makedirs("reports", exist_ok=True)

    training = {}
    results = {}

    if os.path.exists("results/training_info.json"):

        with open("results/training_info.json") as file:
            training = json.load(file)

    if os.path.exists("results/results.json"):

        with open("results/results.json") as file:
            results = json.load(file)

    elements.append(
        Paragraph("<b>SMARTDETECT AI REPORT</b>", styles["Title"])
    )

    elements.append(
    Paragraph(
        "AI Driven Anomaly Detection using Deep Autoencoders",
        styles["Heading2"]
    )
    )

    elements.append(Spacer(1,15))

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            f"Generated On: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            f"Model Status: {training.get('model_status','-')}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Epochs: {training.get('epochs','-')}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Training Loss: {training.get('training_loss','-')}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Validation Loss: {training.get('validation_loss','-')}",
            styles["Normal"]
        )
    )
    
    elements.append(Spacer(1,20))

    elements.append(
        Paragraph(
            "<b>Dataset Information</b>",
            styles["Heading2"]
        )
    )

    elements.append(
        Paragraph(
            f"Rows: {training.get('dataset_rows','-')}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Columns: {training.get('dataset_columns','-')}",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            f"Total Records: {results.get('total_records','-')}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Normal Records: {results.get('normal_records','-')}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Anomaly Records: {results.get('anomaly_records','-')}",
            styles["Normal"]
        )
    )

    # -----------------------------
    # AI Health Score
    # -----------------------------

    total = results.get("total_records", 0)
    normal = results.get("normal_records", 0)

    if total:
        health = round((normal / total) * 100, 2)
    else:
        health = 0

    elements.append(Spacer(1,20))

    elements.append(
        Paragraph(
            f"<b>AI Health Score:</b> {health}%",
            styles["Heading2"]
        )
    )

    elements.append(Spacer(1,30))

    elements.append(
        Paragraph(
            "<b>Conclusion</b>",
            styles["Heading2"]
        )
    )

    elements.append(
        Paragraph(
        "The Deep Autoencoder successfully analyzed the uploaded dataset "
        "and identified anomalous records using reconstruction error. "
        "This report summarizes the training process and anomaly detection results.",
        styles["BodyText"]
        )
    )

    elements.append(Spacer(1,20))

    elements.append(
        Paragraph(
           "<b>Training Loss Curve</b>",
        styles["Heading2"]
        )
    )

    if os.path.exists("graphs/loss_curve.png"):

     elements.append(
        Image(
            "graphs/loss_curve.png",
            width=420,
            height=250
        )
    )
     
    elements.append(Spacer(1,20))

    elements.append(
        Paragraph(
        "<b>Reconstruction Error Graph</b>",
        styles["Heading2"]
        )
    )

    if os.path.exists("graphs/reconstruction_error.png"):

     elements.append(
        Image(
            "graphs/reconstruction_error.png",
            width=420,
            height=250
        )
    )
    
    elements.append(Spacer(1,20))

    elements.append(
        Paragraph(
        "<b>Normal vs Anomaly Distribution</b>",
        styles["Heading2"]
        )
    )

    if os.path.exists("graphs/anomaly_pie.png"):

     elements.append(
        Image(
            "graphs/anomaly_pie.png",
            width=300,
            height=300
        )
    )

    pdf.build(elements)

    return "reports/SmartDetect_Report.pdf"