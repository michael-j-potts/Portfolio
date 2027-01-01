import requests
import pandas as pd
import plotly.express as px
import streamlit as st

API_URL = "http://127.0.0.1:8000"


#Set the page configurations
st.set_page_config(
    page_title = "Heart Disease Analytics",
    page_icon = "❤️",
    layout = "wide"
)

st.title("Heart Disease Analytics Dashboard")

st.write(
    "An interactive view of the UCI Heart Disease dataset."
)

#Retrieve data from the API and raise errors if unable to.
try:
    response = requests.get(
        f"{API_URL}/api/v1/observations",
        params = {"limit": 1500, "offset":0},
        timeout = 10
    )
    response.raise_for_status()

    statistics = pd.DataFrame(response.json()["observations"])

except requests.RequestException:
    st.error(
        "Unable to connect to the API. "
        "Make sure the FastAPI server is running."
    )
    st.stop()

if statistics.empty:
    st.warning("No obsercations were returned by the API.")
    st.stop()


#Prepare the data below.
statistics["age"] = pd.to_numeric(statistics["age"], errors = "coerce")
statistics["sex"] = pd.to_numeric(statistics["sex"], errors = "coerce")
statistics["chol"] = pd.to_numeric(statistics["chol"], errors = "coerce")

statistics["sex_label"] = statistics['sex'].map({0: "Female", 1: "Male"})
statistics["disease_status"] = statistics['binary'].map({0: "No disease present", 1: "Heart disease present"})

#Sidebar filters
st.sidebar.header("Dashboard Filters")

sex_options = ["Female", "Male"]
selected_sexes = st.sidebar.multiselect(
    "Sex",
    options = sex_options,
    default = sex_options
)

disease_options = ["No disease present", "Heart disease present"]
selected_disease = st.sidebar.multiselect(
    "Disease status",
    options = disease_options,
    default = disease_options
)

filtered_data = statistics[
    statistics["sex_label"].isin(selected_sexes)
    & statistics["disease_status"].isin(selected_disease)
    ].copy()

if filtered_data.empty:
    st.warning("No observations match the selected filters.")
    st.stop()

#Summary statistics
st.subheader("Overview")
col1, col2, col3, col4, col5, col6 = st.columns(6)

col1.metric(
    "Total observations",
    len(filtered_data)
)

col2.metric(
    "Average age",
    round(filtered_data["age"].mean(), 1)
)

col3.metric(
    "Average cholesterol",
    round(filtered_data["chol"].mean(), 1)
)

col4.metric(
    "Average resting blood pressure",
    round(filtered_data["trestbps"].mean(), 1)
)

col5.metric(
    "Average maximum heart rate",
    round(filtered_data["thalach"].mean(), 1)
)

col6.metric(
    "Average fasting blood sugar (%)",
    f"{filtered_data['fbs'].mean() * 100:.1f}%"
)

st.divider()

#Age group definitions
AGE_BINS = [0, 30, 40, 50, 60, 70, 80, 120]

AGE_LABELS = [
    "Under 30",
    "30-39",
    "40-49",
    "50-59",
    "60-69",
    "70-79",
    "80+"
]

filtered_data["age_group"] = pd.cut(
    filtered_data["age"],
    bins = AGE_BINS,
    labels = AGE_LABELS,
    right = False
)

Disease_colours = {
    "No disease present": "#3498bd",
    "Heart disease present": "#ee0d0d"
}

#6 Charts created below:
#Charts 1 and 2: sex distribution and age distribution 
st.divider()
st.subheader("Demographic Distribution")
col1, col2 = st.columns(2)

#Chart 1: Sex distribution
with col1:
    sex_data = (filtered_data["sex_label"].dropna().value_counts().reset_index())

    sex_data.columns = ["Sex", "Count"]

    sex_figure = px.pie(
        sex_data,
        names = "Sex",
        values = "Count",
        title = "Distribution by sex",
        hole = 0.4
    )

    sex_figure.update_traces(
        textposition = "inside",
        textinfo = "label+percent"
    )

    st.plotly_chart(
        sex_figure,
        use_container_width = True
    )

with col2:
    age_data = filtered_data.dropna(subset = ["age"])

    age_figure = px.histogram(
        age_data,
        x = "age",
        nbins = 20,
        title = "Age Distribution",
        labels = {
            "age": "Age (Years)",
            "count": "Number of observations"
        }
    )

    age_figure.update_layout(
        xaxis_title = "Age (years)",
        yaxis_title = "Number of observations"
    )

    st.plotly_chart(
        age_figure,
        use_container_width = True
    )

#Charts 3 and 4: Disease status by age group and resting blood pressure by age group
st.divider()
st.subheader("Age Group Comparisons")
col3, col4 = st.columns(2)

#Chart 3: Disease status by age group
with col3:
    disease_age_data = filtered_data.dropna(subset = ["age_group", "disease_status"])

    disease_counts = pd.crosstab(
        disease_age_data["age_group"],
        disease_age_data["disease_status"]
    )

    disease_percentages = (
        disease_counts.div(disease_counts.sum(axis = 1), axis = 0).mul(100).reset_index()
    )

    disease_percentages = disease_percentages.melt(
        id_vars = "age_group",
        var_name = "Disease Status",
        value_name = "Percentage"
    )

    disease_age_figure = px.bar(
        disease_percentages,
        x = "age_group",
        y = "Percentage",
        color = "Disease Status",
        barmode = "stack",
        title = "Disease Status by Age Group",
        color_discrete_map = Disease_colours,
        labels = {
            "age_group": "Age Group",
            "Percentage": "Percentage of Observations"
        }
    )

    disease_age_figure.update_layout(
        yaxis_title = "Percentage (%)",
        xaxis_title = "Age Group",
        yaxis_range = [0, 100]
    )

    st.plotly_chart(
        disease_age_figure,
        use_container_width = True
    )

#Chart 4: Resting Blood Pressure by Age Group
with col4:
    bp_data = filtered_data.dropna(subset = ["age_group", "trestbps"])

    bp_figure = px.box(
        bp_data,
        x = "age_group",
        y = "trestbps",
        color = "age_group",
        title = "Resting Blood Pressure by Age Group",
        points = "outliers",
        labels = {
            "age_group": "Age Group",
            "trestbps": "Resting Blood Pressure (mm Hg)"
        }
    )

    bp_figure.update_layout(
        xaxis_title = "Age Group",
        yaxis_title = "Resting Blood Pressure (mm Hg)",
        showlegend = False
    )

    st.plotly_chart(
        bp_figure,
        use_container_width = True
    )

#Charts 5 and 6: Cholesterol vs Age and Maximum Heart Rate vs Age
st.divider()
st.subheader("Clinical Measurements")

col5, col6 = st.columns(2)

#Creating helper functions to add average 
def add_average_lines(figure, chart_data, column):
    average = chart_data.groupby(
        ["age_group", "disease_status"], observed = True
        ).agg(
            age = ("age", "mean"),
            value = (column, "mean")
            ).reset_index()

    for status in average["disease_status"].unique():
        status_data = average[average["disease_status"] == status]

        figure.add_scatter(
            x = status_data["age"],
            y = status_data["value"],
            mode = "lines+markers",
            name = f"{status} average",
        )

    return figure

#Chart 5: Cholesterol vs Age
with col5:
    cholesterol_data = filtered_data.dropna(subset = ["age", "chol", "disease_status"])

    cholesterol_fig = px.scatter(
        cholesterol_data, 
        x = "age",
        y = "chol",
        color = "disease_status",
        title = "Cholesterol vs Age",
        color_discrete_map = Disease_colours,
        trendline = "ols",
        hover_data = ["sex_label", "num", "trestbps"],
        labels = {"age": "Age (years)", "chol": "Cholesterol (mg/dl)", "disease_status": "Disease Status"}
    )

    #cholesterol_fig = add_average_lines(
    #    cholesterol_fig,
    #    cholesterol_data,
    #    "chol"
    #)

    cholesterol_fig.update_layout(
        xaxis_title = "Age (years)",
        yaxis_title = "Cholesterol (mg/dl)"
    )

    st.plotly_chart(
        cholesterol_fig,
        use_container_width = True
    )

#Chart 6: Maximum Heart Rate vs Age
with col6:
    heart_rate_data = filtered_data.dropna(subset = ["age", "thalach", "disease_status"])

    heart_rate_fig = px.scatter(
        heart_rate_data,
        x = "age",
        y = "thalach",
        color = "disease_status",
        title = "Maximum Heart Rate vs Age",
        color_discrete_map = Disease_colours,
        trendline = "ols",
        hover_data = ["sex_label", "num", "chol"],
        labels = {
            "age": "Age (years)", 
            "thalach": "Maximum Heart Rate (bpm)",
            "disease_status": "Disease Status"
            }
    )

    #heart_rate_fig = add_average_lines(
    #    heart_rate_fig,
    #    heart_rate_data,
    #    "thalach"
    #)

    heart_rate_fig.update_layout(
        xaxis_title = "Age (years)",
        yaxis_title = "Maximum Heart Rate (bpm)"
    )

    st.plotly_chart(
        heart_rate_fig,
        use_container_width =True
    )
