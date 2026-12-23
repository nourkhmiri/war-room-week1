from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# chemin automatique: yekhdem 3la ay PC
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "california_housing_raw.csv"

def load_and_split_data():
    # 1. naqraw el data
    df = pd.read_csv(DATA_PATH)

    # 2. X = les informations, y = el souma
    X = df.drop("MedHouseVal", axis=1)
    y = df["MedHouseVal"]

    # 3. nqasmou: 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. scaling: el scaler yet3allem mel train BARK
    cols = ["MedInc", "HouseAge"]
    scaler = StandardScaler()
    X_train.loc[:, cols] = scaler.fit_transform(X_train[cols])
    X_test.loc[:, cols] = scaler.transform(X_test[cols])

    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split_data()
    print("Train:", X_train.shape)
    print("Test:", X_test.shape)
