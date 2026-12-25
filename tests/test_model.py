import os
import pickle
import mlflow
from mlflow.tracking import MlflowClient
from src.data_prep import load_and_split_data
from src.train import ARTIFACT_DIR, DEFAULT_TRACKING_URI, EXPERIMENT_NAME

def test_model_artifact_exists_and_predicts():
    with open(ARTIFACT_DIR / "model.pkl", "rb") as f:
        pipeline = pickle.load(f)
    X_test = load_and_split_data()[1]
    prediction = float(pipeline.predict(X_test.head(1))[0])
    assert 0.1 < prediction < 10.0

def test_mlflow_accuracy_threshold():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id],
                              order_by=["start_time DESC"], max_results=1)
    score = runs[0].data.metrics["r2_score"]
    assert score >= 0.75, f"CI GATE REJECTED: R2 {score:.4f} is below 0.75"
