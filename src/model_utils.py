"""Import-safe data, training, evaluation and recommendation utilities for LogiPredict."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.compose import make_column_transformer

ROOT = Path(__file__).resolve().parent.parent
DATA_CLEAN = ROOT / "data" / "logistics_data_cleaned.csv"
DATA_RAW = ROOT / "data" / "logistics_data.csv"
FEATURES = [
    "Warehouse", "Customer_Location", "Delivery_Distance_km", "Transportation_Mode",
    "Package_Weight_kg", "Delivery_Priority", "Weather_Condition", "Traffic_Level",
    "Warehouse_Processing_Time_min", "Planned_Delivery_Time_hr",
]
CATEGORICAL_FEATURES = ["Warehouse", "Customer_Location", "Transportation_Mode", "Delivery_Priority", "Weather_Condition", "Traffic_Level"]
NUMERICAL_FEATURES = ["Delivery_Distance_km", "Package_Weight_kg", "Warehouse_Processing_Time_min", "Planned_Delivery_Time_hr"]
REQUIRED_COLUMNS = FEATURES + ["Delivery_Delay"]
RISK_THRESHOLDS = {"high": 0.80, "medium": 0.60}


def load_dataset(cleaned=True):
    """Load and validate a project dataset using paths relative to this file."""
    path = DATA_CLEAN if cleaned and DATA_CLEAN.exists() else DATA_RAW
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path)
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("The selected dataset contains no records.")
    frame["Delivery_Delay"] = pd.to_numeric(frame["Delivery_Delay"], errors="raise").astype(int)
    if not set(frame["Delivery_Delay"].unique()).issubset({0, 1}):
        raise ValueError("Delivery_Delay must contain only 0 (on time) and 1 (delayed).")
    return frame


def build_pipeline(model=None, scale_numeric=False):
    """Build leakage-safe preprocessing + classifier pipeline."""
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(numeric_steps)
    preprocessor = ColumnTransformer([
        ("categorical", categorical, CATEGORICAL_FEATURES),
        ("numerical", numeric, NUMERICAL_FEATURES),
    ])
    classifier = model if model is not None else RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, max_features="sqrt",
        random_state=42, class_weight="balanced", n_jobs=-1
    )
    return Pipeline([("preprocessor", preprocessor), ("model", classifier)])


def _metric_pack(y_true, predictions, probabilities):
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
    }


def get_model_bundle():
    """Train final RF on a stratified holdout; compare candidates and create OOF scores."""
    df = load_dataset()
    X, y = df[FEATURES], df["Delivery_Delay"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    rf = build_pipeline()
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)
    proba = rf.predict_proba(X_test)[:, 1]
    metrics = _metric_pack(y_test, pred, proba)
    metrics["classification_report"] = classification_report(
        y_test, pred, labels=[0, 1], target_names=["On time", "Delayed"],
        output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_test, pred, labels=[0, 1])

    # Baseline and alternative algorithms use the same split and feature definitions.
    candidates = {
        "Dummy baseline": build_pipeline(DummyClassifier(strategy="most_frequent")),
        "Logistic Regression": build_pipeline(LogisticRegression(max_iter=1500, class_weight="balanced"), scale_numeric=True),
        "Random Forest": build_pipeline(),
        "Extra Trees": build_pipeline(ExtraTreesClassifier(n_estimators=250, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1)),
    }
    comparison_rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, estimator in candidates.items():
        scores = cross_validate(estimator, X_train, y_train, cv=cv,
            scoring={"f1": "f1", "roc_auc": "roc_auc", "recall": "recall", "precision": "precision"},
            n_jobs=1, error_score="raise")
        comparison_rows.append({"Model": name,
            "CV F1": float(np.mean(scores["test_f1"])),
            "CV ROC-AUC": float(np.mean(scores["test_roc_auc"])),
            "CV Recall": float(np.mean(scores["test_recall"])),
            "CV Precision": float(np.mean(scores["test_precision"]))})
    comparison = pd.DataFrame(comparison_rows).sort_values("CV F1", ascending=False)

    # Out-of-fold probabilities: each historical record is scored by a model that did not train on it.
    oof_pipeline = build_pipeline()
    oof_probabilities = cross_val_predict(oof_pipeline, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    oof_predictions = (oof_probabilities >= 0.5).astype(int)
    oof_metrics = _metric_pack(y, oof_predictions, oof_probabilities)

    # Permutation importance on held-out data is model-agnostic and measured against F1.
    perm = permutation_importance(rf, X_test, y_test, n_repeats=15, random_state=42,
                                 scoring="f1", n_jobs=-1)
    importance = pd.DataFrame({"Feature": FEATURES, "Importance": perm.importances_mean,
                               "Std": perm.importances_std}).sort_values("Importance", ascending=False)
    return {"pipeline": rf, "metrics": metrics, "confusion_matrix": cm,
            "feature_importance": importance, "comparison": comparison,
            "oof_probabilities": oof_probabilities, "oof_metrics": oof_metrics,
            "test_size": len(X_test), "train_size": len(X_train),
            "test_indices": X_test.index.to_list(),
            "test_targets": y_test.to_numpy(), "test_probabilities": proba}


def recommendation_list(probability, traffic, weather, warehouse_time, distance=None, priority=None):
    """Translate risk and observable shipment conditions into practical actions."""
    p = float(probability)
    actions = []
    if p >= RISK_THRESHOLDS["high"]:
        risk = "High Risk"
        actions.extend(["Escalate this shipment to the dispatch or operations lead.",
                        "Confirm picking, packing and vehicle readiness before dispatch.",
                        "Revalidate the estimated delivery time and proactively update the recipient."])
    elif p >= RISK_THRESHOLDS["medium"]:
        risk = "Medium Risk"
        actions.extend(["Place the shipment on a closer monitoring cycle.",
                        "Review the planned delivery window and prepare a contingency buffer."])
    else:
        risk = "Low Risk"
        actions.append("Continue standard tracking and routine delivery monitoring.")
    if str(traffic).strip().lower() == "high":
        actions.append("Check live traffic before dispatch and assess a feasible alternate route.")
    if str(weather).strip().lower() in {"rain", "storm", "snow", "heavy rain"}:
        actions.append("Check weather advisories and allow a suitable weather-related time buffer.")
    try:
        if float(warehouse_time) > 45:
            actions.append("Investigate warehouse queue, picking and handover time for a processing bottleneck.")
    except (TypeError, ValueError):
        pass
    if priority and str(priority).strip().lower() in {"urgent", "high"}:
        actions.append("Preserve the shipment's priority during dispatch planning and exception handling.")
    if distance is not None:
        try:
            if float(distance) >= 100:
                actions.append("Confirm long-haul route feasibility, handover points and milestone tracking.")
        except (TypeError, ValueError):
            pass
    return risk, actions


def recommendation_for(probability, traffic, weather, warehouse_time, distance=None, priority=None):
    risk, actions = recommendation_list(probability, traffic, weather, warehouse_time, distance, priority)
    return risk, " | ".join(actions)


def score_records(pipeline, frame, probabilities=None):
    """Attach out-of-fold historical probabilities (preferred) and action labels."""
    result = frame.copy()
    if probabilities is None:
        probabilities = pipeline.predict_proba(result[FEATURES])[:, 1]
    if len(probabilities) != len(result):
        raise ValueError("Probability count must match the number of records.")
    result["Delay_Probability"] = np.asarray(probabilities, dtype=float)
    recs = result.apply(lambda row: recommendation_for(
        row["Delay_Probability"], row["Traffic_Level"], row["Weather_Condition"],
        row["Warehouse_Processing_Time_min"], row.get("Delivery_Distance_km"),
        row.get("Delivery_Priority")), axis=1)
    result["Risk_Level"] = [x[0] for x in recs]
    result["Recommended_Action"] = [x[1] for x in recs]
    return result
