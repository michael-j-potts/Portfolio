# Heart Disease Data Engineering and Analytics Platform

This is an end to end data engineering and analytics project using the UCI Heart Disease dataset

## Overview

This project works to show the implementation of a data pipeline that extracts, transforms, validates and stores the UCI Heart Disease dataset
The processed data is exposed through a REST API and a simple interactive analytics dashboard.

## Architecture

**Download**: Retreive the UCI Heart Disease dataset using the ucimlrepo

**Transformation**: Standardize column names, convert data types, and engineer analytical features

**Validation**: Validate required fields, value ranges, and data quality

**Storage**: Store the raw, staging and analytics data in SQLite

**API**: Expose data and summary statistics through FastAPI

**Dashboard**: Visualize analytical results using Streamlit and Plotly

**Testing**: Test core functioning using pytest

## Quickstart

**clone the repo**: git clone https://github.com/michael-j-potts/Portfolio/tree/main/DataAnalysis/HeartDiseaseAnalysis

**Change directories**: cd heart-disease-platform

**Install the Depedencies**: python -m pip install -r requirements.txt

**Execute the data pipeline**: python -m src.pipeline.run

**Start the API**: python -m uvicorn src.api.main:app --reload

**API URL**: http://127.0.0.1:8000/docs

**In a separate terminal, start the dashboard**: python -m streamlit run src/dashboard/app.py

## Run Tests

**Run tests**: python -m pytest -v

## Data Source

UCI Machine Learning Repository: Heart Disease Dataset
https://archive.ics.uci.edu/dataset/45/heart+disease