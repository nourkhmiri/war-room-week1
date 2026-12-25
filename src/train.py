import os
import pickle
from pathlib import Path
import mlflow
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from src.data_prep import load_and_split_data

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
EXPERIMENT_NAME = "California_Housing_XGBoost"
DEFAULT_TRACKING_URI = f"sqlite:///{(BASE_DIR / 'mlruns.db').as_posix()}"

def train_and_save_model():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = load_and_split_data()
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    mlflow.set_experiment(EXPERIMENT_NAME)
    params = {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1}

    with mlflow.start_run():
        mlflow.log_params(params)
        scaler = ColumnTransformer(
            [("scaler", StandardScaler(), ["MedInc", "HouseAge"])],
            remainder="passthrough")
        pipeline = Pipeline([("preprocessor", scaler),
                             ("regressor", XGBRegressor(random_state=42, **params))])
        pipeline.fit(X_train, y_train)
        score = float(pipeline.score(X_test, y_test))
        mlflow.log_metric("r2_score", score)
        mlflow.sklearn.log_model(sk_model=pipeline, artifact_path="model")
        with open(ARTIFACT_DIR / "model.pkl", "wb") as f:
            pickle.dump(pipeline, f)
        print(f"Training complete | R2 Score: {score:.4f}")

if __name__ == "__main__":
    train_and_save_model()
