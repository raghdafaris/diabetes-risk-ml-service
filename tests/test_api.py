import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="module")
def client(trained_models_dir):
    import os

    os.environ["MODELS_DIR"] = str(trained_models_dir)
    from riskmodel.api import app

    with TestClient(app) as c:  # runs the start-up hook that loads the model
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    assert len(r.json()["features"]) == 8


def test_predict(client, example):
    r = client.post("/predict", json=example)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1
    assert body["label"] in {"high_risk", "low_risk"}


def test_predict_batch(client, example):
    r = client.post("/predict/batch", json={"records": [example, {**example, "glucose": 90}]})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 2


def test_validation_error_returns_422(client, example):
    r = client.post("/predict", json={**example, "age": 3})
    assert r.status_code == 422


def test_empty_batch_rejected(client):
    assert client.post("/predict/batch", json={"records": []}).status_code == 422
