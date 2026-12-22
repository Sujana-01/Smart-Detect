# SmartDetect – AI-Driven Anomaly Detection Using Deep Autoencoders

**An Intelligent Deep Learning-Based Anomaly Detection System**

Python • TensorFlow • Keras • Flask • Machine Learning

## 📌 Project Overview

SmartDetect is a Python-based intelligent anomaly detection system that uses Deep Autoencoder neural networks to identify unusual patterns and abnormal observations in structured datasets.

The application learns normal data patterns through deep learning and detects potential anomalies by measuring reconstruction errors.

Developed using Python and Flask, SmartDetect provides a web-based interface that allows users to upload CSV datasets, train the anomaly detection model, detect unusual observations, visualize results, and generate reports.

The system follows an unsupervised learning approach, enabling anomaly detection without requiring pre-labelled anomaly data during model training.

---

## 🎯 Problem Statement and Objectives

### Problem Statement

In many real-world applications, datasets contain unusual observations that may indicate system failures, irregular activities, unexpected behaviour, or potential risks.

Identifying these anomalies manually becomes difficult when datasets contain large numbers of records and multiple numerical features.

Traditional rule-based detection methods may also fail to recognize complex patterns and previously unseen abnormalities.

SmartDetect addresses this challenge by developing an intelligent anomaly detection system that learns normal data behaviour and identifies deviations using a Deep Autoencoder model.

### Project Objectives

- Develop a deep learning model capable of learning patterns from normal numerical data.
- Implement an unsupervised anomaly detection approach using Deep Autoencoders.
- Automate dataset uploading, preprocessing, and analysis.
- Calculate reconstruction errors to identify unusual observations.
- Apply a percentile-based threshold to classify records as normal or anomalous.
- Develop a Flask-based web application for user interaction.
- Generate visualizations and downloadable reports to support result analysis.
---

## ✨ Key Features

### 1. Dataset Upload
- Upload structured CSV datasets through the web interface.
- Supports numerical datasets for anomaly analysis.
- Provides a simple and user-friendly upload process.

### 2. Data Preprocessing
- Extracts numerical features from uploaded datasets.
- Handles missing numerical values.
- Applies feature scaling to prepare data for deep learning.

### 3. Deep Autoencoder Model
- Implements a multi-layer neural network using TensorFlow/Keras.
- Learns normal data patterns through an encoder-decoder architecture.
- Reconstructs input observations to calculate reconstruction errors.

### 4. Intelligent Anomaly Detection
- Identifies unusual records based on reconstruction errors.
- Uses a 95th-percentile threshold for anomaly classification.
- Categorizes observations as Normal or Anomaly.

### 5. Data Visualization
- Displays model training loss information.
- Visualizes anomaly detection results.
- Presents analytical information through the dashboard.

### 6. Detection Reports
- Generates structured anomaly detection results.
- Displays reconstruction errors and prediction labels.
- Supports CSV export for further analysis.

### 7. User Authentication
- Provides user registration and login functionality.
- Uses password hashing for credential protection.
- Integrates SQLite for user data management.

### 8. Interactive Web Dashboard
- Provides a centralized dashboard for project operations.
- Includes dedicated pages for dataset uploading, model training, anomaly detection, and reports.
---

## 🛠️ Technology Stack

SmartDetect is developed using a combination of Python-based technologies, deep learning frameworks, web development tools, and database technologies.

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib |
| Backend Framework | Flask |
| Frontend Technologies | HTML5, CSS3, JavaScript |
| Database | SQLite |
| Model Evaluation | Reconstruction Error, Mean Squared Error (MSE) |
| Development Environment | Visual Studio Code |
| Version Control | Git, GitHub |

### Core Technologies

- **Python:** Used for application development, data processing, and model implementation.
- **TensorFlow & Keras:** Used to build and train the Deep Autoencoder neural network.
- **Pandas & NumPy:** Used for dataset manipulation and numerical computations.
- **Scikit-learn:** Used for preprocessing, feature scaling, and supporting machine learning operations.
- **Flask:** Used to develop the backend and integrate machine learning functionality into the web application.
- **SQLite:** Used to manage application user information.
- **HTML, CSS & JavaScript:** Used to create the application's web interface.

---

## 🏗️ System Architecture and Workflow

SmartDetect follows a modular architecture that integrates data preprocessing, deep learning, anomaly detection, and web-based visualization into a single application.

The system processes uploaded datasets through multiple stages, from initial data input to final anomaly classification and report generation.

### System Architecture Diagram

```mermaid
flowchart TD
    A["User"] --> B["Flask Web Application"]
    B --> C["CSV Dataset Upload"]
    C --> D["Data Preprocessing"]
    D --> E["Numerical Feature Extraction"]
    E --> F["Feature Scaling"]
    F --> G["Deep Autoencoder Model"]
    G --> H["Data Reconstruction"]
    H --> I["Reconstruction Error Calculation"]
    I --> J["95th Percentile Threshold"]
    J --> K{"Error > Threshold?"}
    K -->|Yes| L["Anomaly"]
    K -->|No| M["Normal"]
    L --> N["Detection Results"]
    M --> N
    N --> O["Dashboard and Reports"]
    O --> P["CSV Export"]
```

### Workflow Explanation

**1. Data Input**

Users upload structured CSV datasets through the SmartDetect web application.

**2. Data Preprocessing**

The system extracts numerical features, handles missing values, and scales the data to prepare it for model processing.

**3. Model Development**

A Deep Autoencoder neural network is initialized using TensorFlow and Keras.

**4. Model Training**

The model learns normal data patterns by minimizing the reconstruction loss during training.

**5. Data Reconstruction**

The trained model processes input observations and generates reconstructed outputs.

**6. Reconstruction Error Calculation**

Mean Squared Error (MSE) is calculated to measure the difference between original and reconstructed observations.

**7. Threshold Calculation**

A 95th-percentile threshold is applied to the reconstruction errors to establish the anomaly detection boundary.

**8. Anomaly Classification**

Each observation is classified based on its reconstruction error:

- Error greater than threshold → Anomaly
- Error less than or equal to threshold → Normal

**9. Results Visualization**

The application displays detection summaries, graphical representations, and model training information.

**10. Report Generation**

Detection results can be exported into CSV format for further analysis and documentation.

---



## 📊 Dataset Information

SmartDetect is designed to support user-uploaded structured datasets in CSV format. The application is not limited to a specific dataset and allows users to upload their own numerical data for model training and anomaly detection.

During development and testing, two sample datasets were used to demonstrate the system's functionality:

- SmartDetect Sample Anomaly Data
- Industrial Sensor Dataset

These datasets served as sample inputs for testing the preprocessing pipeline, model training, and anomaly detection process. The application can also process other compatible CSV datasets uploaded through its web interface.

### 6.1 Sample Datasets Used During Development

**Dataset 1: SmartDetect Sample Anomaly Data**

| Attribute | Details |
|---|---|
| Dataset Name | SmartDetect_Sample_Anomaly_Data.csv |
| File Format | CSV |
| Total Records | 1,050 |
| Numerical Features | 5 |
| Missing Values | 0 |
| Duplicate Records | 0 |
| Ground-Truth Labels | Not Available |

**Dataset 2: Industrial Sensor Dataset**

| Attribute | Details |
|---|---|
| Dataset Name | industrial sensor dataset.csv |
| File Format | CSV |
| Total Records | 1,000 |
| Numerical Features | 6 |
| Missing Values | 0 |
| Duplicate Records | 0 |
| Ground-Truth Labels | Not Available |

### 6.2 User-Uploaded Dataset Support

The application allows users to upload their own CSV datasets through the web interface.

The system processes compatible datasets by:
- Reading uploaded CSV files.
- Extracting numerical features.
- Handling missing numerical values.
- Applying feature scaling.
- Preparing the processed data for model training and anomaly detection.

The number of records and features can vary depending on the uploaded dataset.

### 6.3 Data Preprocessing

Before model processing, the following operations are performed:

- **Data Loading:** Reads CSV files using Pandas.
- **Feature Extraction:** Selects numerical columns for model processing.
- **Missing Value Handling:** Replaces missing numerical values using mean imputation.
- **Feature Scaling:** Applies scaling to maintain consistent numerical ranges.
- **Data Preparation:** Converts processed data into a numerical format suitable for neural network operations.

### 6.4 Dataset Usage

The sample datasets are used to demonstrate:
1. Deep Autoencoder training.
2. Numerical data reconstruction.
3. Reconstruction error calculation.
4. Percentile-based threshold selection.
5. Normal and anomaly classification.
6. Detection result generation.

**Note:** The input datasets used during development do not contain independently verified ground-truth anomaly labels. Model predictions are based on reconstruction errors and should not be interpreted as confirmed real-world anomalies.

---

## 🧠 Deep Autoencoder Methodology

SmartDetect uses a Deep Autoencoder neural network as its core anomaly detection algorithm. An autoencoder is an unsupervised deep learning architecture that learns the underlying patterns of input data and attempts to reconstruct the original observations.

The model identifies potential anomalies by measuring the difference between the original input and its reconstructed output.

### 7.1 Autoencoder Architecture

The Deep Autoencoder consists of three main components:

**1. Encoder**

The encoder compresses the input data through multiple fully connected (Dense) layers. It learns important patterns and extracts meaningful numerical representations from the dataset.

**2. Latent Space (Bottleneck Layer)**

The latent space is the compressed representation of the input data. It forces the neural network to capture the most relevant information using fewer dimensions.

**3. Decoder**

The decoder reconstructs the original input using the compressed representation generated by the encoder. Its output is compared with the original input to calculate reconstruction error.

### 7.2 Model Architecture

The SmartDetect prototype uses the following Deep Autoencoder configuration:

| Layer | Neurons | Purpose |
|---|---:|---|
| Input Layer | Input Features | Accepts numerical dataset features |
| Encoder Layer 1 | 64 | Initial feature learning |
| Encoder Layer 2 | 32 | Feature compression |
| Encoder Layer 3 | 16 | Further dimensionality reduction |
| Bottleneck Layer | 8 | Compressed feature representation |
| Decoder Layer 1 | 16 | Feature reconstruction |
| Decoder Layer 2 | 32 | Reconstructs compressed information |
| Output Layer | Input Features | Produces reconstructed observations |

### Architecture Diagram

```mermaid
flowchart TD
    A["Input Layer<br/>Numerical Features"] --> B["Dense Layer<br/>64 Neurons"]
    B --> C["Dense Layer<br/>32 Neurons"]
    C --> D["Dense Layer<br/>16 Neurons"]
    D --> E["Bottleneck Layer<br/>8 Neurons"]
    E --> F["Decoder Layer<br/>16 Neurons"]
    F --> G["Decoder Layer<br/>32 Neurons"]
    G --> H["Output Layer<br/>Reconstructed Features"]

    style E fill:#0f766e,color:#ffffff,stroke:#0f766e
```

### 7.3 Model Configuration

| Parameter | Value |
|---|---|
| Model Type | Deep Autoencoder |
| Hidden Layer Type | Fully Connected (Dense) |
| Encoder Dimensions | 64, 32, 16 |
| Latent Dimension | 8 |
| Decoder Dimensions | 16, 32 |
| Activation Function | ReLU (Hidden Layers) |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Mean Squared Error (MSE) |
| Training Epochs | 60 |
| Batch Size | 64 |

The input and output dimensions are determined dynamically according to the number of numerical features in the dataset.

### 7.4 Model Training

The model is trained using normal data so that it can learn the characteristics and patterns of normal observations.

During training:

1. Preprocessed numerical data is provided as input.
2. The encoder compresses the input into a lower-dimensional representation.
3. The decoder reconstructs the original data.
4. Reconstruction loss is calculated using Mean Squared Error.
5. The Adam optimizer updates the model weights to minimize the loss.
6. Training continues across the configured number of epochs.

### 7.5 Reconstruction Error Calculation

After training, the model reconstructs the input observations. The difference between the original and reconstructed values is measured using Mean Squared Error.

The reconstruction error for an individual observation is calculated as:

The reconstruction error for an individual observation is calculated using Mean Squared Error (MSE):

**MSE = (1 / n) × Σ (xᵢ − x̂ᵢ)²**

Where:

- **xᵢ** = Original input value.
- **x̂ᵢ** = Reconstructed output value.
- **n** = Number of numerical features.

A smaller reconstruction error indicates that the model has successfully reconstructed the observation, while a larger error indicates a possible deviation from the learned patterns.

A smaller reconstruction error indicates that the model has successfully reconstructed the observation, while a larger error indicates a possible deviation from the learned patterns.

### 7.6 Threshold-Based Anomaly Detection

SmartDetect applies a percentile-based thresholding technique to identify potential anomalies.

The 95th percentile of reconstruction errors is used as the detection threshold.

The classification process follows these conditions:

- **Normal:** Reconstruction error is less than or equal to the threshold.
- **Anomaly:** Reconstruction error is greater than the threshold.

This approach allows the application to distinguish observations that significantly deviate from the patterns learned by the model.

### 7.7 Model Evaluation and Visualization

The model's training and detection behaviour can be examined using:

- **Training Loss Curve:** Tracks the reduction in reconstruction loss during training.
- **Reconstruction Error:** Measures the difference between original and reconstructed observations.
- **Detection Summary:** Displays the number of normal and anomalous predictions.
- **Anomaly Visualization:** Helps users understand the distribution of detected observations.

These visualizations provide insights into the model's learning behaviour and anomaly detection output.

### 7.8 Methodology Summary

The Deep Autoencoder learns normal data patterns through an encoder-decoder architecture. After training, it reconstructs input observations and calculates reconstruction errors. A 95th-percentile threshold is then applied to classify observations as normal or potentially anomalous.

This methodology enables SmartDetect to identify unusual numerical patterns without requiring labelled anomaly examples during model training.

## ⚙️ Installation and Execution

Follow these steps to set up and run SmartDetect on your local machine.

### 1. Clone the Repository

```bash
git clone https://github.com/Sujana-01/Smart-Detect.git
cd Smart-Detect
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

**Windows (PowerShell):**

```powershell
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
python app.py
```

### 6. Access SmartDetect

Open your web browser and navigate to:

```text
http://127.0.0.1:5000
```

Register or log in to access the SmartDetect dashboard and explore the anomaly detection features.

### Requirements

- Python
- Flask
- TensorFlow / Keras
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- SQLite

**Note:** Ensure that the required dependencies are installed before launching the application.

## 📊 Results and Screenshots

SmartDetect successfully demonstrates an end-to-end anomaly detection workflow using a Deep Autoencoder model.

After uploading a CSV dataset, the application processes numerical features, trains the model, calculates reconstruction errors, and identifies potential anomalies using a percentile-based threshold.

### Key Results

- Successfully accepts compatible CSV datasets for anomaly detection.
- Applies numerical data preprocessing before model execution.
- Uses a Deep Autoencoder to learn patterns from the training data.
- Calculates reconstruction errors to identify unusual observations.
- Applies a 95th-percentile threshold to classify records as Normal or Anomaly.
- Presents detection results through a web-based dashboard.
- Supports exporting detection results for further analysis.

### Application Screenshots

The following screenshots showcase the main interfaces and functionalities of SmartDetect, demonstrating the complete workflow from user authentication and dataset upload to model training, anomaly detection, result visualization, and report generation.

#### 1. User Authentication – Login and Registration

SmartDetect provides separate Login and Registration pages to allow users to create an account and securely access the application.

**Login Page**

![SmartDetect Login Page](./assets/login.png)

**Registration Page**

![SmartDetect Registration Page](./assets/register.png)

#### 2. Dashboard – Monitoring and Result Visualization

The dashboard provides an overview of the anomaly detection process through summary information and visual representations of the detection results. It helps users understand the dataset status and monitor normal and anomalous records.

![SmartDetect Dashboard](./assets/dashboard.png)

#### 3. Dataset Upload – Input Data Management

Users can upload their own compatible CSV datasets through the upload interface. The uploaded data is used for preprocessing, model training, and subsequent anomaly detection.

![SmartDetect Dataset Upload](./assets/upload.png)

#### 4. Model Training – Deep Autoencoder Training

This page allows users to train the Deep Autoencoder model using the selected dataset. The training process enables the model to learn underlying data patterns and prepare for identifying unusual observations through reconstruction errors.

![SmartDetect Model Training](./assets/training.png)

#### 5. Anomaly Detection – Detection Process

The detection page allows users to initiate the anomaly detection process using the trained model. The system evaluates the uploaded dataset, calculates reconstruction errors, and applies the selected threshold to identify potentially abnormal records.

![SmartDetect Anomaly Detection](./assets/detection.png)

#### 6. Detection Results – Detailed Analysis

The Results page presents the detection output in detail, including record-level reconstruction errors and Normal or Anomaly classifications. It also provides options to generate downloadable reports in PDF and Excel formats.

**Results – Part 1**

![SmartDetect Detection Results Part 1](./assets/results-1.png)

**Results – Part 2**

![SmartDetect Detection Results Part 2](./assets/results-2.png)

#### 7. Reports and Visualization – Result Interpretation

The Reports page provides access to generated reports and visual representations of the anomaly detection output. These results help users review the detected patterns and understand the outcome of the analysis.

![SmartDetect Reports and Visualization](./assets/reports.png)

## 🚀 Future Enhancements

Although SmartDetect provides an end-to-end anomaly detection workflow, several improvements can be introduced in future versions to enhance its scalability, flexibility, and analytical capabilities.

### 1. Support for Multiple Data Formats
Extend dataset upload functionality to support additional formats such as Excel and JSON, making the application more flexible for different data sources.

### 2. Advanced Model Optimization
Explore different Deep Autoencoder architectures, hyperparameter tuning techniques, and optimization strategies to improve anomaly detection performance.

### 3. Customizable Anomaly Thresholds
Allow users to configure anomaly detection thresholds based on their dataset characteristics and specific application requirements.

### 4. Real-Time Anomaly Detection
Introduce real-time data processing and continuous anomaly monitoring for applications such as industrial equipment and sensor-based systems.

### 5. Advanced Analytics and Visualization
Add interactive charts, statistical summaries, and more detailed analytical dashboards to help users understand detected anomalies and data patterns.

### 6. Model Evaluation and Comparison
Introduce additional evaluation metrics and model comparison capabilities using labelled datasets, where available, to provide a more comprehensive assessment of detection performance.

### 7. Cloud Deployment and Scalability
Deploy SmartDetect on cloud platforms to improve accessibility, scalability, and support for larger datasets and multiple users.

### 8. Automated Monitoring and Notifications
Introduce automated alerts and notifications when unusual patterns or significant anomalies are detected.

## 🎯 Conclusion

SmartDetect demonstrates the practical application of Deep Learning in identifying unusual patterns and potential anomalies in structured datasets.

By integrating Deep Autoencoder neural networks with Python and Flask, the project provides an interactive web-based platform for dataset uploading, preprocessing, model training, anomaly detection, result visualization, and report generation.

The system uses reconstruction errors and a percentile-based thresholding approach to distinguish normal observations from potentially anomalous records without requiring labelled anomaly data during model training.

Through this project, I gained practical experience in:

- Developing and implementing Deep Autoencoder models.
- Applying data preprocessing and feature scaling techniques.
- Working with reconstruction errors for unsupervised anomaly detection.
- Building a web application using Python and Flask.
- Integrating machine learning workflows with a database-backed application.
- Presenting analytical results through visualizations and downloadable reports.

Overall, SmartDetect combines machine learning, data analytics, and web development to demonstrate how AI-driven techniques can support intelligent data monitoring and anomaly identification.

## 👩‍💻 About the Author

**Sujana Sri Kuna**

M.Sc. Computer Science Graduate | Aspiring Software Developer |Data Science,Data Analytics & AI/ML Enthusiast

I am passionate about Python programming, data analytics, machine learning, and building practical software applications that solve real-world problems.

SmartDetect is one of my projects, developed to explore the application of Deep Learning in anomaly detection by combining machine learning techniques with web application development.

### Connect with Me

- **GitHub:** [Sujana-01](https://github.com/Sujana-01)
- **LinkedIn:** [Connect with me](https://www.linkedin.com/in/sujana-sri-kuna-5056913b1/)

---

⭐ If you find this project interesting, feel free to explore the repository and share your feedback!