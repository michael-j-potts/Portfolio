import requests
import pandas as pd
import plotly.express as px
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title = "Heart Disease Analytics",
    page_icon = "❤️",
    layout = "wide"
)

st.title("Heart Disease Analytics Dashboard")

st.write(
    "An interactive view of the UCI Heart Disease dataset."
)

try:
    response = requests.get(
        f"{API_URL}/api/v1/statistics",
        timeout = 10
    )
    response.raise_for_status()

    statistics = response.json()

except requests.RequestException:
    st.error(
        "Unable to connect to the API. "
        "Make sure the FastAPI server is running."
    )
    st.stop()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total observations",
    statistics["total_observations"]
)

col2.metric(
    "Average age",
    round(statistics["average_age"], 1)
)

col3.metric(
    "Average cholesterol",
    round(statistics["average_cholesterol"], 1)
)

col4.metric(
    "Average resting blood pressure",
    round(statistics["average_blood_pressure"], 1)
)

st.divider()

st.subheader("Disease Distribution")

#Retrive disease distribution
distribution_response = requests.get(
    f"{API_URL}/api/v1/disease-distribution",
    timeout = 10
)

distribution_response.raise_for_status()

distribution = pd.DataFrame(
    distribution_response.json()
)

distribution["disease_present"] = (
    distribution["disease_present"].map({
        0: "No disease",
        1: "Disease present"
    })
)

#Create a bar chart
figure = px.bar(
    distribution,
    x = "disease_present",
    y = "count",
    title = "Distribution of Target Classes",
    labels = {
        "disease_present": "Target",
        "count": "Number of observations"
    }
)

st.plotly_chart(
    figure,
    use_container_width = True
)

st.divider()

st.subheader("Dataset Observations")

#Retrieve individual records
observations_response = requests.get(
    f"{API_URL}/api/v1/observations",
    params={"limit": 303, "offset": 0},
    timeout=10
)

observations_response.raise_for_status()

observations = pd.DataFrame(
    observations_response.json()["observations"]
)

st.dataframe(
    observations,
    use_container_width=True
)