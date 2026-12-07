"""Generate historical risk-monitor output using out-of-fold predictions."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from model_utils import load_dataset, get_model_bundle, score_records


def main():
    df = load_dataset()
    bundle = get_model_bundle()
    # Use out-of-fold scores: each historical row is scored without being used to fit that fold's model.
    results = score_records(bundle["pipeline"], df, bundle["oof_probabilities"])
    results = results.sort_values("Delay_Probability", ascending=False)
    print("=" * 72)
    print("LOGIPREDICT · HISTORICAL RISK MONITOR")
    print("=" * 72)
    print(f"Records: {len(results):,}")
    for level in ["High Risk", "Medium Risk", "Low Risk"]:
        count = int((results.Risk_Level == level).sum())
        print(f"{level:12s}: {count:4d} ({count / len(results):.1%})")
    columns = ["Order_ID", "Warehouse", "Customer_Location", "Traffic_Level", "Weather_Condition",
               "Delay_Probability", "Risk_Level", "Recommended_Action"]
    print("\nTop 10 risk records:\n", results[columns].head(10).to_string(index=False))
    output = ROOT / "data" / "optimization_results.csv"
    results.to_csv(output, index=False)
    print(f"\nSaved out-of-fold risk results to: {output}")


if __name__ == "__main__":
    main()
