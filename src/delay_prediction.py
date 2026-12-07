"""Command-line training and evaluation entry point for the LogiPredict model."""
from pathlib import Path
import sys
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from model_utils import FEATURES, build_pipeline, load_dataset, _metric_pack


def main():
    df = load_dataset()
    X, y = df[FEATURES], df["Delivery_Delay"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    metrics = _metric_pack(y_test, predictions, probabilities)
    print("\nLOGIPREDICT · HELD-OUT MODEL EVALUATION")
    print(f"Training records: {len(X_train):,} | Test records: {len(X_test):,}")
    for name, value in metrics.items():
        print(f"{name.replace('_', ' ').title():20s}: {value:.4f}")
    print("\nClassification report:\n", classification_report(
        y_test, predictions, target_names=["On time", "Delayed"], zero_division=0
    ))
    print("Confusion matrix:\n", confusion_matrix(y_test, predictions, labels=[0, 1]))


if __name__ == "__main__":
    main()
