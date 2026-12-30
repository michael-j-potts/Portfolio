import pandas as pd
from sqlalchemy.engine import Engine

def load_data(
    raw_data: pd.DataFrame,
    staging_data: pd.DataFrame,
    analytics_data: pd.DataFrame,
    engine: Engine
) -> None:
    #Load the raw, staging, and analytics datasets into SQLite.

    with engine.begin() as connection:
        raw_data.to_sql(
            name="raw_heart_disease",
            con=connection,
            if_exists="replace",
            index=False
        )

        staging_data.to_sql(
            name="staging_heart_disease",
            con=connection,
            if_exists="replace",
            index=False
        )

        analytics_data.to_sql(
            name="analytics_heart_disease",
            con=connection,
            if_exists="replace",
            index=False
        )

    print("Database loading successful.")