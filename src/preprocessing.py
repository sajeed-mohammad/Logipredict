"""Dataset quality checks and reproducible cleaned-dataset export."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "logistics_data.csv"
CLEAN_PATH = ROOT / "data" / "logistics_data_cleaned.csv"


def clean_dataset(source=RAW_PATH, destination=CLEAN_PATH):
    df = pd.read_csv(source)
    print("Shape:", df.shape)
    print("Missing values:\n", df.isna().sum())
    print("Duplicate rows:", df.duplicated().sum())
    df = df.drop_duplicates().copy()
    numeric_ranges = {
        "Delivery_Distance_km": (0, None), "Package_Weight_kg": (0, None),
        "Warehouse_Processing_Time_min": (0, None), "Planned_Delivery_Time_hr": (0, None),
        "Actual_Delivery_Time_hr": (0, None), "Delivery_Delay": (0, 1),
    }
    for column, (lower, upper) in numeric_ranges.items():
        if column in df:
            values = pd.to_numeric(df[column], errors="raise")
            if lower is not None and (values < lower).any():
                raise ValueError(f"Negative or invalid values found in {column}")
            if upper is not None and (values > upper).any():
                raise ValueError(f"Values above {upper} found in {column}")
    numeric_cols = [c for c in numeric_ranges if c != "Delivery_Delay" and c in df]
    for col in numeric_cols:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
        print(f"{col}: {outliers} IQR outliers (flagged, not automatically removed)")
    destination.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(destination, index=False)
    print(f"Cleaned dataset saved to: {destination}")
    return df


if __name__ == "__main__":
    clean_dataset()
