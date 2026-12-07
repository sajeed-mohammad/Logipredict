<<<<<<< HEAD
# LogiPredict — Logistics Delivery Intelligence & Delay Prediction

A portfolio-focused data science application that explores logistics delivery performance, estimates shipment delay probability, monitors historical risk, and translates risk signals into practical operational recommendations.

> **Dataset disclosure:** The included 1,000-row dataset is synthetic and intended for education and portfolio demonstration. It is not live customer, carrier, warehouse, or production logistics data. Model metrics describe performance on this synthetic dataset and should not be interpreted as real-world deployment performance.

## What the application includes

- **Operations overview:** delivery KPIs, on-time/delayed mix, traffic-level delay rates, and highest-risk historical examples.
- **Shipment prediction:** enter shipment attributes to receive delay probability, risk band, predicted class, and condition-aware actions.
- **Risk monitor:** filter historical shipment risk, inspect recommended actions, and export filtered reports to CSV or Excel.
- **Insights & analytics:** explore delay associations by weather, transport mode, warehouse, and delivery distance.
- **Model performance:** held-out metrics, confusion matrix, classification report, 5-fold candidate comparison, ROC and Precision–Recall curves, and permutation importance.
- **Data explorer:** preview raw and cleaned datasets, search/filter records, and download full or filtered data in CSV / Excel formats.

## Tech stack

Python · Pandas · NumPy · scikit-learn · Streamlit · Plotly · pytest

## Repository structure

```text
Logistics-Delivery-Delay-Prediction/
├── app.py                         # Streamlit application
├── data/
│   ├── logistics_data.csv         # Original synthetic dataset
│   ├── logistics_data_cleaned.csv # Cleaned modelling dataset
│   └── optimization_results.csv   # Out-of-fold historical risk output
├── src/
│   ├── model_utils.py             # Shared pipeline, evaluation, scoring, recommendations
│   ├── delay_prediction.py        # CLI model evaluation entry point
│   ├── preprocessing.py           # Reproducible data quality / cleaning workflow
│   ├── optimization_strategy.py   # Out-of-fold historical risk report
│   ├── logistics_eda.py           # Exploratory analysis
│   └── business_insights.py       # Business insight analysis
├── tests/                         # Automated unit tests
├── notebooks/MODEL_EVALUATION.md  # Evaluation methodology and recorded results
├── reports/                       # Supporting project reports
├── visualizations/                # Existing project visualizations
├── requirements.txt
└── STREAMLIT_SETUP.md
```

## Run locally

### 1. Requirements

- Python 3.10 or later
- VS Code or another Python editor

### 2. Create an environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Launch the dashboard

Run from the project root (the folder containing `app.py`):

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` if the browser does not open automatically.

## Model methodology

- **Target:** `Delivery_Delay` (`0` = on time, `1` = delayed).
- **Predictors:** 10 shipment attributes: warehouse, customer location, distance, transportation mode, package weight, delivery priority, weather, traffic, warehouse processing time, and planned delivery time.
- **Preprocessing:** median imputation for numerical values; most-frequent imputation and one-hot encoding for categorical values. Unknown categories are handled safely.
- **Primary estimator:** class-weighted Random Forest with 300 trees, fixed random seed, and minimum leaf size of two.
- **Holdout evaluation:** stratified 80/20 train-test split, with accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, and classification report.
- **Candidate comparison:** Dummy baseline, Logistic Regression, Random Forest, and Extra Trees compared with stratified 5-fold cross-validation on the training portion.
- **Historical risk monitoring:** 5-fold out-of-fold probabilities. A row's displayed historical score is produced by a fold model that did not train on that row, avoiding the optimistic in-sample scoring issue.
- **Risk bands:** High ≥ 0.80; Medium ≥ 0.60 and < 0.80; Low < 0.60. These are project decision thresholds, not calibrated operational service-level guarantees.
- **Feature importance:** permutation importance using held-out F1. Importance indicates model reliance, not causality.

## Recommendation logic

Recommendations combine the model's risk band with directly entered or observed shipment conditions. High-risk shipments receive escalation, dispatch-readiness, and ETA review prompts. Additional prompts may be added for high traffic, adverse weather, long warehouse processing time, urgent priority, or long-distance shipments. These are decision-support suggestions and do not automatically change routes, staffing, or delivery commitments.

## Reproduce analysis from the command line

```bash
python src/delay_prediction.py
python src/optimization_strategy.py
python src/preprocessing.py
```

`optimization_strategy.py` creates `data/optimization_results.csv` using out-of-fold predictions. Run it from any working directory; paths are resolved relative to the project files.

## Run tests

```bash
python -m pytest -q
```

## Important limitations

1. The data is synthetic. High metrics on this dataset do not establish performance on real logistics operations.
2. The dataset contains only 1,000 rows; results may be sensitive to the generated sample and split seed.
3. The probability is a model score. It should not be treated as a calibrated probability until calibration is assessed on representative real-world data.
4. The recommendations are rule-based operational prompts, not causal explanations or route-optimization outputs.
5. Before real deployment, validate on time-separated and geographically representative real data, assess calibration and subgroup performance, review privacy/security, and monitor model drift.

## Responsible presentation

When presenting this project in interviews or on a resume, describe it as a **synthetic-data portfolio prototype**. Be transparent about the dataset, validation design, and limitations. Do not claim production deployment or real-world business impact.
=======
# Logipredict
>>>>>>> 9df709b9a176341c0dd340986a284383d2ae7a15
