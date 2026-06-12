"""Тесты API.

Запуск:
    pytest -q

Тесты используют тестовый клиент Flask (без реального сетевого сервера)
и реальные обученные модели из models/. Если модели не обучены,
тесты, требующие модель, будут пропущены с понятным сообщением.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.api import app  # noqa: E402
from app.model_handler import available_versions  # noqa: E402

# Один валидный объект из UCI-датасета (первая строка, default=1).
VALID_CLIENT = {
    "LIMIT_BAL": 20000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 24,
    "PAY_0": 2, "PAY_2": 2, "PAY_3": -1, "PAY_4": -1, "PAY_5": -2, "PAY_6": -2,
    "BILL_AMT1": 3913, "BILL_AMT2": 3102, "BILL_AMT3": 689, "BILL_AMT4": 0,
    "BILL_AMT5": 0, "BILL_AMT6": 0,
    "PAY_AMT1": 0, "PAY_AMT2": 689, "PAY_AMT3": 0, "PAY_AMT4": 0,
    "PAY_AMT5": 0, "PAY_AMT6": 0,
}

models_required = pytest.mark.skipif(
    not available_versions(),
    reason="Модели не обучены — запустите: python models/train_model.py",
)


@pytest.fixture()
def client():
    app.config.update(TESTING=True)
    return app.test_client()


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code in (200, 503)
    body = resp.get_json()
    assert "status" in body
    assert "models_available" in body


@models_required
def test_health_ok_when_models_present(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "healthy"


@models_required
def test_predict_valid(client):
    resp = client.post("/predict", json=VALID_CLIENT)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["model_version"] in available_versions()
    assert "request_id" in body


@models_required
def test_predict_explicit_version(client):
    resp = client.post("/predict?version=v2", json=VALID_CLIENT)
    assert resp.status_code == 200
    assert resp.get_json()["model_version"] == "v2"


@models_required
def test_predict_features_nested(client):
    resp = client.post("/predict", json={"features": VALID_CLIENT,
                                         "model_version": "v1"})
    assert resp.status_code == 200
    assert resp.get_json()["model_version"] == "v1"


def test_predict_missing_feature(client):
    bad = dict(VALID_CLIENT)
    del bad["AGE"]
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 400
    assert "AGE" in resp.get_json()["error"]


def test_predict_non_numeric(client):
    bad = dict(VALID_CLIENT)
    bad["AGE"] = "двадцать"
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 400


def test_predict_empty_body(client):
    resp = client.post("/predict", data="", content_type="application/json")
    assert resp.status_code == 400
