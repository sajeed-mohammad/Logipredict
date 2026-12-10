# LogiPredict — Logistics Delivery Intelligence & Delay Prediction

An interactive **Data Science and Machine Learning application** that analyzes logistics delivery performance, predicts shipment delays, monitors delivery risk, and provides actionable operational recommendations through an interactive Streamlit dashboard.

\<p align="center">   \<a href="[https://logipredict-elu7khq6vcckpo7smrinde.streamlit.app/](https://logipredict-elu7khq6vcckpo7smrinde.streamlit.app/)">\<strong>🚀 Live Demo\</strong>\</a> •   \<a href="[https://github.com/sajeed-mohammad/Logipredict](https://github.com/sajeed-mohammad/Logipredict)">\<strong>GitHub Repository\</strong>\</a> \</p>

---

##  Project Overview

Delivery delays can affect customer satisfaction, logistics efficiency, and operational planning. Identifying potentially delayed shipments in advance can help logistics teams take preventive action.

**LogiPredict** addresses this problem by combining exploratory data analysis, machine learning-based delay prediction, historical risk monitoring, and condition-based recommendations in one dashboard.

The application allows users to explore shipment data, estimate delay risk for individual shipments, understand factors associated with delivery delays, and download filtered datasets and reports.

> **Dataset disclosure:** This project uses a synthetic dataset containing 1,000 records. It is intended for educational and portfolio demonstration purposes. It does not represent real customer, carrier, warehouse, or production logistics data. Model metrics should not be interpreted as real-world performance.

---

##  Key Features

### 1. Operations Overview

- Displays important delivery performance indicators.
- Visualizes on-time and delayed shipment distribution.
- Analyzes delay patterns across traffic levels.
- Highlights high-risk historical shipments.

### 2. Shipment Delay Prediction

- Accepts shipment-related input attributes.
- Estimates the likelihood of delivery delay.
- Displays predicted class and risk category.
- Provides recommendations based on predicted risk and shipment conditions.

### 3. Historical Risk Monitor

- Monitors historical shipment risk scores.
- Supports filtering and reviewing shipment records.
- Displays recommended actions for selected risk conditions.
- Allows filtered reports to be exported.

### 4. Insights & Analytics

- Explores delivery delay patterns across different shipment conditions.
- Analyzes associations involving:
  - Weather conditions
  - Transportation modes
  - Warehouse locations
  - Delivery distance
- Presents findings through interactive visualizations.

### 5. Model Performance

- Displays model evaluation metrics.
- Includes a confusion matrix and classification report.
- Compares multiple candidate models using stratified 5-fold cross-validation.
- Visualizes ROC and Precision–Recall curves.
- Shows permutation-based feature importance.

### 6. Data Explorer

- Previews original and cleaned datasets.
- Supports searching and filtering shipment records.
- Provides CSV and Excel downloads.
- Supports exporting filtered data.

---

##  Tech Stack

| Category             | Technologies                |
| -------------------- | --------------------------- |
| Programming Language | Python                      |
| Data Manipulation    | Pandas, NumPy               |
| Machine Learning     | Scikit-learn                |
| Dashboard            | Streamlit                   |
| Data Visualization   | Plotly, Matplotlib, Seaborn |
| Excel Export         | OpenPyXL                    |
| Testing              | Pytest                      |
| Version Control      | Git, GitHub                 |
| Deployment           | Streamlit Community Cloud   |

---

##  Machine Learning Methodology

### Problem Type

Binary classification — predicting whether a shipment will be delayed.

### Target Variable

`Delivery_Delay`

- `0` — On-time delivery
- `1` — Delayed delivery

### Input Features

The model uses 10 shipment-related attributes:

- Warehouse
- Customer location
- Delivery distance
- Transportation mode
- Package weight
- Delivery priority
- Weather conditions
- Traffic level
- Warehouse processing time
- Planned delivery time

### Data Preprocessing

The preprocessing workflow includes:

- Handling missing numerical values using median imputation.
- Handling missing categorical values using most-frequent imputation.
- Encoding categorical variables using One-Hot Encoding.
- Handling previously unseen categories safely through the preprocessing pipeline.

### Model Development

The primary model is a **class-weighted Random Forest Classifier** configured with:

- 300 decision trees
- Fixed random seed for reproducibility
- Minimum leaf size of 2
- Preprocessing integrated into the machine learning pipeline

### Model Evaluation

- Stratified 80:20 train-test split.
- Stratified 5-fold cross-validation for candidate model comparison.
- Evaluation using accuracy, balanced accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC.
- Confusion matrix and classification report.
- Permutation feature importance based on held-out F1-score.

---

##  Model Performance

The following results are recorded in the project's model metrics report.

| Metric            |  Score |
| ----------------- | -----: |
| Accuracy          | 86.50% |
| Balanced Accuracy | 79.58% |
| Precision         | 91.14% |
| Recall            | 91.72% |
| F1-Score          | 91.43% |
| ROC-AUC           | 92.16% |
| PR-AUC            | 97.67% |

**Note:** These results are based on a held-out test split of the synthetic dataset. They do not establish how the model would perform on real-world logistics data.

---

##  Recommendation System

LogiPredict combines the predicted risk category with shipment conditions to generate practical operational suggestions.

The recommendation logic considers conditions such as:

- High predicted delay risk.
- Heavy traffic.
- Adverse weather.
- Longer warehouse processing time.
- Urgent delivery priority.
- Longer delivery distance.

Risk categories used in the application:

| Risk Category | Delay Score       |
| ------------- | ----------------- |
| High Risk     | ≥ 0.80            |
| Medium Risk   | ≥ 0.60 and < 0.80 |
| Low Risk      | < 0.60            |

These thresholds are project decision rules, not calibrated operational service-level guarantees.

Recommendations are decision-support suggestions. They do not automatically change routes, staffing, or delivery commitments.

---

##  Project Structure

```text
Logistics-Delivery-Delay-Prediction/
│
├── app.py
│
├── data/
│   ├── logistics_data.csv
│   ├── logistics_data_cleaned.csv
│   └── optimization_results.csv
│
├── src/
│   ├── model_utils.py
│   ├── delay_prediction.py
│   ├── preprocessing.py
│   ├── optimization_strategy.py
│   ├── logistics_eda.py
│   └── business_insights.py
│
├── tests/
│   └── test_model_utils.py
│
├── notebooks/
│   └── MODEL_EVALUATION.md
│
├── reports/
│   ├── PROJECT_BRIEF.md
│   ├── model_comparison.csv
│   └── model_metrics.json
│
├── visualizations/
│   ├── confusion_matrix.png
│   ├── correlation_heatmap.png
│   ├── delay_distribution.png
│   ├── distance_vs_delivery.png
│   ├── feature_importance.png
│   └── traffic_impact.png
│
├── .streamlit/
│   └── config.toml
│
├── requirements.txt
├── STREAMLIT_SETUP.md
└── README.md
```

---

##  Installation & Local Setup

### Prerequisites

- Python 3.10 or later
- Git
- VS Code or another Python editor

### 1. Clone the Repository

```bash
git clone https://github.com/sajeed-mohammad/Logipredict.git
```

### 2. Navigate to the Project Folder

```bash
cd Logipredict
```

### 3. Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

### 6. Open the Dashboard

Visit:

```text
http://localhost:8501
```

The application should open in your default browser.

---

##  Running Tests

Run the automated tests from the project root:

```bash
python -m pytest -q
```

---

##  Reproducing the Analysis

The following scripts can be executed from the project root:

**Run model evaluation:**

```bash
python src/delay_prediction.py
```

**Generate historical out-of-fold risk scores:**

```bash
python src/optimization_strategy.py
```

**Run the preprocessing workflow:**

```bash
python src/preprocessing.py
```

---



### Future Enhancements

- Validate the model using larger, real-world logistics datasets.
- Evaluate probability calibration and model performance across different shipment groups.
- Integrate real-time shipment tracking data.
- Explore advanced machine learning models.
- Develop more detailed operational analytics.
- Investigate route optimization and logistics planning methods.

---

##  Project Objectives

- Apply data cleaning and preprocessing techniques to logistics data.
- Perform exploratory data analysis to identify delivery patterns.
- Develop and evaluate a machine learning classification model.
- Build an interactive dashboard using Streamlit.
- Convert model outputs into understandable operational insights.
- Demonstrate an end-to-end data science workflow.

---

##  Author

**Mohammad Sajeed**

- GitHub: [sajeed-mohammad](https://github.com/sajeed-mohammad)
- Project Repository: [LogiPredict](https://github.com/sajeed-mohammad/Logipredict)
- Live Application: [LogiPredict Dashboard](https://logipredict-elu7khq6vcckpo7smrinde.streamlit.app/)

---



---

\<p align="center">
&#x20; \<strong>LogiPredict — Turning Delivery Data into Actionable Insights.\</strong>
\</p>
