import sys
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model_utils import (FEATURES, load_dataset, recommendation_list,
                         recommendation_for, score_records, build_pipeline)


def test_dataset_has_required_features_and_binary_target():
    data = load_dataset()
    assert set(FEATURES).issubset(data.columns)
    assert set(data["Delivery_Delay"].unique()).issubset({0, 1})
    assert len(data) > 0


def test_recommendations_include_high_risk_actions():
    risk, actions = recommendation_list(0.91, "High", "Storm", 65, 140, "Urgent")
    assert risk == "High Risk"
    assert any("dispatch" in action.lower() for action in actions)
    assert any("traffic" in action.lower() for action in actions)
    assert any("weather" in action.lower() for action in actions)


def test_risk_threshold_boundaries():
    assert recommendation_for(0.80, "Low", "Clear", 10)[0] == "High Risk"
    assert recommendation_for(0.60, "Low", "Clear", 10)[0] == "Medium Risk"
    assert recommendation_for(0.599, "Low", "Clear", 10)[0] == "Low Risk"


def test_score_records_rejects_wrong_probability_length():
    data = load_dataset().head(3)
    with pytest.raises(ValueError):
        score_records(None, data, probabilities=[0.2, 0.3])


def test_pipeline_accepts_unknown_categories():
    data = load_dataset()
    train = data[FEATURES].head(30).copy()
    target = data["Delivery_Delay"].head(30)
    model = build_pipeline()
    model.fit(train, target)
    new = train.head(1).copy()
    new.loc[new.index[0], "Warehouse"] = "WH-New"
    probability = model.predict_proba(new)[0, 1]
    assert 0 <= probability <= 1
