#Now we import from each file that was created, the definitions required
#to run the pipeline
from src.download.extract import extract_data

from src.transformation.cleaning import clean_data
from src.transformation.validate import validate

from src.database.connection import engine
from src.database.models import load_data

def run_pipeline():
    #Now we run the pipeline
    print("Starting the pipeline...")

    #step 1: Extract
    print("Extracting data...")
    raw_data = extract_data()

    #Step 2: Transform
    print("Cleaning data...")
    data = clean_data(raw_data)

    #Step 3: Validate
    print("Validating data...")
    validate(data)

    #Step 4: Separate staging and analytics layers
    staging_data = data.drop(columns = ['binary'])
    analytics_data = data.copy()

    #Step 5: Load the database
    print("Loading database...")
    load_data(
        raw_data = raw_data,
        staging_data = staging_data,
        analytics_data = analytics_data,
        engine = engine
    )

    print("Pipeline completed.")


if __name__ == "__main__":
    run_pipeline()