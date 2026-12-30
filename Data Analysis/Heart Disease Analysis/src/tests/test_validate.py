import pandas as pd
import pytest

from src.transformation.validate import validate


def create_valid_data():
    return pd.DataFrame({
        "age": [50],
        "sex": [1],
        "cp": [1],
        "trestbps": [120],
        "chol": [200],
        "fbs": [0],
        "restecg": [0],
        "thalach": [150],
        "exang": [0],
        "oldpeak": [1.0],
        "slope": [2],
        "ca": [0],
        "thal": [3],
        "num": [0]
    })


def test_valid_data_passes():
    data = create_valid_data()
    assert validate(data) is True


def test_invalid_age_fails():
    data = create_valid_data()
    data.loc[0, "age"] = 250

    with pytest.raises(ValueError):
        validate(data)


def test_invalid_target_fails():
    data = create_valid_data()
    data.loc[0, "num"] = 5

    with pytest.raises(ValueError):
        validate(data)


def test_missing_column_fails():
    data = create_valid_data()
    data = data.drop(columns=["age"])

    with pytest.raises(ValueError):
        validate(data)