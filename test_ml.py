import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingClassifier

from main import app
from ml.data import apply_label, process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    save_model,
    train_model,
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "census.csv")
CAT_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


@pytest.fixture(scope="module")
def processed():
    """A small, fixed sample of the census data, processed for training."""
    data = pd.read_csv(DATA_PATH).sample(n=1000, random_state=42)
    X, y, _, _ = process_data(
        data, categorical_features=CAT_FEATURES, label="salary", training=True
    )
    return X, y


def test_process_data(processed):
    """process_data returns arrays with matching rows and binary labels."""
    X, y = processed
    assert isinstance(X, np.ndarray)
    assert X.shape[0] == y.shape[0] == 1000
    assert set(np.unique(y)) == {0, 1}


def test_train_model_and_inference(processed):
    """The model uses the expected algorithm and predicts one label per row."""
    X, y = processed
    model = train_model(X, y)
    preds = inference(model, X)
    assert isinstance(model, HistGradientBoostingClassifier)
    assert preds.shape == y.shape
    assert set(np.unique(preds)) <= {0, 1}


def test_compute_model_metrics():
    """Metrics match values worked out by hand."""
    y = np.array([1, 1, 1, 0, 0])
    preds = np.array([1, 1, 0, 1, 0])
    precision, recall, fbeta = compute_model_metrics(y, preds)
    assert precision == pytest.approx(2 / 3)
    assert recall == pytest.approx(2 / 3)
    assert fbeta == pytest.approx(2 / 3)


def test_save_and_load_model(tmp_path):
    """An object survives a round trip to disk."""
    path = tmp_path / "object.pkl"
    save_model({"a": 1}, path)
    assert load_model(path) == {"a": 1}


def test_apply_label():
    """Binary predictions map to the salary strings."""
    assert apply_label([1]) == ">50K"
    assert apply_label([0]) == "<=50K"


def test_api():
    """GET returns a greeting and POST returns a salary class."""
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"greeting": "Hello from the API!"}

    person = pd.read_csv(DATA_PATH, nrows=1).drop(columns="salary")
    response = client.post("/data/", json=person.to_dict(orient="records")[0])
    assert response.status_code == 200
    assert response.json()["result"] in {">50K", "<=50K"}
