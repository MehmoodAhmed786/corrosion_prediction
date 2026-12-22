# 🛡️ Corrosion Intelligence Hub
### AI-Powered Corrosion Prediction & Predictive Maintenance

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" />
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Random%20Forest-228B22" />
  <img src="https://img.shields.io/badge/Visualization-Plotly-3F4F75?logo=plotly" />
  <img src="https://img.shields.io/badge/Status-Active-success" />
</p>

**Corrosion Intelligence Hub** is an interactive machine-learning monitoring platform designed to predict corrosion rates, identify abnormal operating conditions, monitor equipment degradation, and estimate remaining equipment life.

The platform uses a trained Random Forest model to transform chemical input parameters into actionable corrosion predictions through a real-time simulation dashboard.

---

## 📑 Navigation

- [Overview](#-overview)
- [Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Dashboard Modules](#-dashboard-modules)
- [Input Requirements](#-input-requirements)
- [Installation](#-installation)
- [Running the Application](#-running-the-application)
- [Deployment](#-deployment)
- [Engineering Methodology](#-engineering-methodology)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)

---

## 🔬 Overview

Corrosion is a major challenge in industrial infrastructure, particularly in pipelines, processing equipment, and metallic systems exposed to aggressive chemical environments.

This project explores how machine learning can help monitor corrosion behaviour using three important input parameters:

| Parameter | Description |
|---|---|
| pH | Acidity or alkalinity of the environment |
| Chloride (ppm) | Chloride concentration |
| Iron (ppm) | Iron concentration |

The trained model predicts:

**Corrosion Rate (mm/year)**

The dashboard then classifies predictions into three operational categories:

| Status | Meaning |
|---|---|
| 🟢 NORMAL | Below warning threshold |
| 🟡 WARNING | Approaching alarm threshold |
| 🔴 ALARM | Alarm threshold reached or exceeded |

---

## 🚀 Key Features

<details>
<summary><b>⚡ Live Corrosion Prediction</b></summary>

- User-defined prediction horizon.
- Day-by-day prediction simulation.
- 2–4 second interval between predictions.
- Live graph updates.
- Start, stop, and reset controls.
- Progress monitoring.

</details>

<details>
<summary><b>📊 Interactive Visualization</b></summary>

Independent interactive graphs for:

- pH vs Corrosion Rate.
- Chloride vs Corrosion Rate.
- Iron vs Corrosion Rate.
- Actual vs Predicted Corrosion.
- Cumulative Metal Loss.

Powered by Plotly with zoom, hover, and inspection capabilities.

</details>

<details>
<summary><b>🚨 Intelligent Alarm Monitoring</b></summary>

- Normal, Warning, and Alarm classifications.
- Configurable alarm thresholds.
- Instant dashboard notifications.
- Alarm history and event logging.
- Identification of the dominant model driver.

</details>

<details>
<summary><b>🏭 Equipment Life Estimation</b></summary>

- Predicted cumulative metal loss.
- Actual cumulative metal loss.
- Estimated remaining wall thickness.
- Minimum allowable thickness monitoring.
- Estimated remaining useful life.

</details>

<details>
<summary><b>🧠 Model Explainability</b></summary>

- Random Forest feature importance.
- Individual feature-effect analysis.
- Dominant model driver identification.
- Interactive scenario simulation.

</details>

<details>
<summary><b>📥 Data Management</b></summary>

- Upload trained models directly.
- Upload future input datasets.
- No hardcoded local file paths.
- Download prediction results as CSV.
- Automatic input validation.

</details>

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["Upload Trained Model"] --> C["Model Initialization"]
    B["Upload Future Dataset"] --> C
    C --> D["Input Validation"]
    D --> E["Random Forest Model"]
    E --> F["Daily Corrosion Prediction"]
    F --> G["Risk Classification"]
    G --> H["NORMAL"]
    G --> I["WARNING"]
    G --> J["ALARM"]
    F --> K["Interactive Dashboard"]
    K --> L["Trend Visualization"]
    K --> M["Equipment Life Estimation"]
    K --> N["Alarm History"]
    K --> O["CSV Export"]
```

---

## 📊 Dashboard Modules

| Module | Function |
|---|---|
| Live Monitoring | Day-by-day corrosion prediction |
| Corrosion Forecast | Actual vs predicted rate |
| Parameter Analysis | Individual chemical parameter relationships |
| Risk Monitoring | Normal, Warning, Alarm classification |
| Alarm History | Historical abnormal events |
| Equipment Health | Wall loss and remaining thickness |
| Remaining Life | Estimated equipment life |
| Model Validation | MAE, RMSE, R² |
| Scenario Simulator | Test hypothetical chemical conditions |
| Feature Importance | Understand model behaviour |

---

## 📁 Input Requirements

The application requires two uploaded files.

### 1. Trained Model

Supported formats:

- `.joblib`
- `.pkl`

The uploaded model must be compatible with the installed scikit-learn version and accept the expected input features.

### 2. Future Input Dataset

Supported format:

- `.xlsx`

Required columns:

| Column | Type |
|---|---|
| Time (Day) | Numeric |
| pH | Numeric |
| Chloride (ppm) | Numeric |
| Iron (ppm) | Numeric |
| Corrosion rate (mm/year) | Numeric |

An optional `Labels` worksheet can contain:

- Time (Day)
- Event_Type

**Note:** The current dashboard requires the corrosion-rate column for actual-versus-predicted validation. For genuinely unknown future corrosion rates, this can be made optional in a future version.

---

## ⚙️ Installation

### Prerequisites

- Python 3.12 recommended.
- Git.
- A compatible trained Random Forest model.
- An Excel input dataset.

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd corrosionprediction
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the dashboard

```bash
streamlit run corrosion_dashboard.py
```

Open the local URL displayed in your terminal.

---

## ☁️ Deployment

The application can be deployed using Streamlit Community Cloud.

1. Push the application code to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/).
3. Connect your GitHub repository.
4. Select `corrosion_dashboard.py`.
5. Deploy the application.
6. Upload the model and dataset through the dashboard.

**Security:** Do not commit trained model files or confidential datasets to a public repository. Only upload trusted model files.

---

## 📐 Engineering Methodology

### Corrosion Prediction

The Random Forest model estimates corrosion rate using:

\[
\hat{y}=f(pH,Cl^-,Fe)
\]

Where:

- \(\hat{y}\) = Predicted corrosion rate.
- \(pH\) = Environmental acidity/alkalinity.
- \(Cl^-\) = Chloride concentration.
- \(Fe\) = Iron concentration.

### Risk Classification

Let \(T\) represent the alarm threshold.

- Normal: \(R < 0.85T\)
- Warning: \(0.85T \leq R < T\)
- Alarm: \(R \geq T\)

The warning fraction is configurable.

### Model Evaluation

The dashboard reports:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Coefficient of Determination (R²)

### Remaining Useful Life

The current simplified estimate uses:

\[
RUL=\frac{W_{current}-W_{minimum}}{\bar{R}}
\]

Where:

- \(W_{current}\) = Estimated remaining wall thickness.
- \(W_{minimum}\) = Minimum allowable thickness.
- \(\bar{R}\) = Average predicted corrosion rate.

This assumes uniform corrosion and a constant future corrosion rate.

---

## ⚠️ Limitations

- Predictions depend on the quality and representativeness of training data.
- Feature importance does not establish physical causation.
- Random Forest predictions do not independently establish future chemical conditions.
- Tree-to-tree prediction spread is not a calibrated confidence interval.
- Remaining-life estimates are simplified screening estimates, not certified engineering assessments.
- Operational alarm thresholds must be established using validated engineering requirements.

---

## 🔭 Future Improvements

- [ ] Automated real-time sensor integration.
- [ ] Historical corrosion trend analysis.
- [ ] Early-warning anomaly detection.
- [ ] Email and external alarm notifications.
- [ ] Time-series forecasting.
- [ ] Equipment-specific monitoring profiles.
- [ ] Multiple equipment monitoring.
- [ ] Advanced explainability using SHAP.
- [ ] Database integration for historical records.
- [ ] Automated maintenance recommendations.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web dashboard |
| Scikit-learn | Random Forest model |
| Pandas | Data processing |
| NumPy | Numerical computations |
| Plotly | Interactive graphs |
| Joblib | Model loading |
| OpenPyXL | Excel processing |

---

## 👨‍💻 Project

**Corrosion Intelligence Hub**

An applied machine-learning project exploring predictive corrosion monitoring, risk classification, and equipment health estimation.

<p align="center">
  <b>Turning corrosion data into actionable intelligence.</b>
</p>

---

<p align="center">
  ⭐ If you find this project interesting, consider giving the repository a star!
</p>
