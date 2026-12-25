from fastapi.testclient import TestClient
from src.predict import app

HOUSE = {"MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.9841,
         "AveBedrms": 1.0238, "Population": 322.0, "AveOccup": 2.5556,
         "Latitude": 37.88, "Longitude": -122.23}

def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["model_loaded"] is True

def test_predict_valid():
    with TestClient(app) as client:
        response = client.post("/predict", json=HOUSE)
        assert response.status_code == 200
        assert 0.1 < response.json()["predicted_house_value"] < 10.0

def test_predict_rejects_garbage():
    with TestClient(app) as client:
        response = client.post("/predict", json=dict(HOUSE, MedInc="banana"))
        assert response.status_code == 422
