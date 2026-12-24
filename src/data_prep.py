from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "california_housing_raw.csv"
EXPECTED_FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
                     "Population", "AveOccup", "Latitude", "Longitude"]
TARGET_COLUMN = "MedHouseVal"

def load_raw_dataframe():
    if not DATA_PATH.exists():
        from sklearn.datasets import fetch_california_housing
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        fetch_california_housing(as_frame=True).frame.to_csv(DATA_PATH, index=False)
    return pd.read_csv(DATA_PATH)

def load_and_split_data(test_size=0.2, random_state=42):
    df = load_raw_dataframe()
    X = df[EXPECTED_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
