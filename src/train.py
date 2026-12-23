import pickle
from pathlib import Path
from xgboost import XGBRegressor
from data_prep import load_and_split_data

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

def train_and_save_model():
    # 1. njibou el data jehza
    X_train, X_test, y_train, y_test = load_and_split_data()

    # 2. nentrainiw el modele
    print("Training...")
    model = XGBRegressor(n_estimators=100, max_depth=3)
    model.fit(X_train, y_train)

    # 3. njarrbouh 3al test
    score = model.score(X_test, y_test)
    print(f"R2 score: {score:.4f}")

    # 4. nsajjlou el modele
    ARTIFACT_DIR.mkdir(exist_ok=True)
    model_path = ARTIFACT_DIR / "model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved: {model_path}")

if __name__ == "__main__":
    train_and_save_model()
