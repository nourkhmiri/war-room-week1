from src.data_prep import (EXPECTED_FEATURES, TARGET_COLUMN,
                           load_and_split_data, load_raw_dataframe)

def test_dataset_schema_columns():
    df = load_raw_dataframe()
    for col in EXPECTED_FEATURES + [TARGET_COLUMN]:
        assert col in df.columns, f"Missing column {col}"

def test_no_missing_values_and_no_silent_row_drop():
    df = load_raw_dataframe()
    assert df.isnull().sum().sum() == 0
    assert len(df) >= 15000

def test_train_test_split_integrity():
    X_train, X_test, y_train, y_test = load_and_split_data()
    assert X_train.shape[1] == 8 and X_test.shape[1] == 8
    assert len(X_train) == len(y_train) and len(X_test) == len(y_test)
    assert len(X_train) > len(X_test)
