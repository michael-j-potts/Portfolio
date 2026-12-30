#Heart Disease Data Engineering and Analytics Platform

This is an end to end data engineering and analytics project using the UCI Heart Disease dataset

##Overview

This project works to show the implementation of a data pipeline that extracts, transforms, validates and stores the UCI Heart Disease dataset
The processed data is exposed through a REST API and a simple interactive analytics dashboard.

##Architecture
**Download**: Retreive the UCI Heart Disease dataset using the ucimlrepo
**Transformation**: Standardize column names, convert data types, and engineer analytical features
**Validation**: Validate required fields, value ranges, and data quality
**Storage**: Store the raw, staging and analytics data in SQLite
**API**: Expose data and summary statistics through FastAPI
**Dashboard**: Visualize analytical results using Streamlit and Plotly
**Testing**: Test core functioning using pytest

##Quickstart
clone the repo:
git clone https://github.com/michael-j-potts/Portfolio/tree/main/Data%20Analysis/Heart%20Disease%20Analysis