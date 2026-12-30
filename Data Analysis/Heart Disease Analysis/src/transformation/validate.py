def validate(data):
    #choose the columns we want to work with
    required_columns = [
        "age", "sex", "cp", "trestbps",
        "chol", "fbs", "restecg", 
        "thalach", "exang", "oldpeak",
        "slope", "ca", "thal", "num"
    ]

    #If a column is missing from the above, add it to a list, and raise a value error below
    missing_columns = [
        col for col in required_columns if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    #Now we validate our data
    #Validate the targets first
    if not data["num"].dropna().between(0, 4).all():
        raise ValueError("Invalid target values")
    #Validate the ages next
    if not data["age"].dropna().between(1, 120).all():
        raise ValueError("Invalid age values")
    #Validate chest pain values last
    if not data["cp"].dropna().isin([1, 2, 3, 4]).all():
        raise ValueError("Invalid chest pain values")
    #Validate that cholesterol is not negative
    if not data["chol"].dropna().ge(0).all():
        raise ValueError("Cholesterol contains negative values")

    return True