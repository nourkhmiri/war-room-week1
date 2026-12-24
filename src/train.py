import pickle
from pathlib import Path
import mlflow
import mlflow.xgboost
from xgboost import XGBRegressor
from data_prep import load_and_split_data

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

def train_and_save_model():
    X_train, X_test, y_train, y_test = load_and_split_data()

    # win MLflow ysajjel
    mlflow.set_tracking_uri(f"sqlite:///{(BASE_DIR / 'mlruns.db').as_posix()}")
    mlflow.set_experiment("California_Housing_XGBoost")

    with mlflow.start_run():
        params = {"n_estimators": 100, "max_depth": 3}
        mlflow.log_params(params)

        print("Training...")
        model = XGBRegressor(**params)
        model.fit(X_train, y_train)

        score = model.score(X_test, y_test)
        print(f"R2 score: {score:.4f}")
        mlflow.log_metric("r2_score", score)

        mlflow.xgboost.log_model(model, name="models")

    # nkhalliw model.pkl 5ater DVC yesta3mlou
    ARTIFACT_DIR.mkdir(exist_ok=True)
    model_path = ARTIFACT_DIR / "model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved: {model_path}")

if __name__ == "__main__":
    train_and_save_model()
