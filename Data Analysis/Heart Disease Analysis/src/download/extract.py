from ucimlrepo import fetch_ucirepo
from pathlib import Path
import pandas as pd

def extract_data():
    #fetch the UCI heart disease repo
    dataset = fetch_ucirepo(id=45)

    #Retrieve the datasets features and targets
    X = dataset.data.features
    y = dataset.data.targets

    #Combine the dataset into one
    data = pd.concat([X, y], axis = 1)

    #set the output path and make a directory if not already made
    output = Path("Data/Unprocessed")
    output.mkdir(parents = True, exist_ok = True)
    data.to_csv(output / "heart_disease.csv", index = False)

    return data

if __name__ == "__main__":
    data = extract_data()
    print(data.head())
    print(data.shape)