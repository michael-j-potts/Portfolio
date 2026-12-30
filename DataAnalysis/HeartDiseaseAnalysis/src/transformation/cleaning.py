import pandas as pd

def clean_data(data):
    data = data.copy()

    #Convert the columns to numeric values
    for column in data.columns:
        data[column] = pd.to_numeric(data[column], errors = "coerce")

    #Creating a column called binary for either heart disease or no heart disease
    data["binary"] = (data["num"] > 0).astype("Int64")

    return data