import pandas as pd
from src.transformation.cleaning import clean_data

def test_clean_data_creates_binary_target():
    #This function tests the clean_data function to ensure it results 
    #in an expected outcome eg. that the num results in a binary result.
    data = pd.DataFrame({
        "age": [50, 60, 70],
        "num": [0, 1, 3]
    })

    result = clean_data(data)

    assert "age" in result.columns
    assert "num" in result.columns
    assert "binary" in result.columns

    assert result["binary"].to_list() == [0, 1, 1]