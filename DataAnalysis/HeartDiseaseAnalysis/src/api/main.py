from fastapi import FastAPI, HTTPException, Query
from sqlalchemy import text
from src.database.connection import engine

app = FastAPI(
    title =  "Heart Disease Data API",
    description = "API for exploring the UCI Heart Disease dataset",
    version = "1.0.0"
)

@app.get("/")
def root():
    return {
        "message": "Heart Disease Data API",
        "Status": "running"
    }

@app.get("/api/v1/health")
def health_check():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return {"status": "healthy"}

    except Exception as error:
        raise HTTPException(
            status_code = 503,
            detail = "Database connection failed"
        ) from error

@app.get("/api/v1/observations")
def get_observations(
    limit: int = Query(default = 100, ge = 1, le = 1500),
    offset: int = Query(default = 0, ge = 0)
):
    query = text("""
        SELECT *
        FROM analytics_heart_disease
        LIMIT :limit OFFSET :offset
        """)
    with engine.connect() as connection:
        result = connection.execute(
            query,
            {
                "limit": limit,
                "offset": offset
            }
        )
        observations = [
            dict(row._mapping)
            for row in result
        ]

    return {
        "count": len(observations),
        "observations": observations
    }


@app.get("/api/v1/statistics")
def get_statistics():
    query = text("""
        SELECT
            COUNT(*) AS total_observations,
            AVG(age) AS average_age,
            AVG(chol) AS average_cholesterol,
            AVG(trestbps) AS average_blood_pressure
        FROM analytics_heart_disease
    """)

    with engine.connect() as connection:
        result = connection.execute(query).mappings().first()

    return {
        "total_observations": result["total_observations"],
        "average_age": float(result["average_age"]),
        "average_cholesterol": float(result["average_cholesterol"]),
        "average_blood_pressure": float(result["average_blood_pressure"])
    }

@app.get("/api/v1/disease-distribution")
def get_disease_distribution():
    query = text("""
        SELECT
            binary,
            COUNT(*) AS total
        FROM analytics_heart_disease
        WHERE binary IS NOT NULL
        GROUP BY binary
        ORDER BY binary
    """)

    with engine.connect() as connection:
        result = connection.execute(query)

        distribution = [
            {
                "disease_present": row.binary,
                "count": row.total
            }
            for row in result
        ]

    return distribution