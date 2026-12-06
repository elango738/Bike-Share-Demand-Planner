
# Bike Share Demand Planner
### Hourly Bike Rental Forecasting with Explainable AI

## 1. Project Overview

The Bike Share Demand Planner is a machine learning project developed to forecast hourly bike rental demand.

The main objective is to help bike-share operators estimate the number of bicycles required at different hours and prepare for expected demand peaks.

The project uses historical bike-sharing data and compares three forecasting approaches.

## 2. Problem Statement

Bike-sharing operators need to understand future rental demand to maintain sufficient bicycle availability.

Incorrect demand estimates can lead to:
- Bicycle shortages during peak hours.
- Excess bicycles during low-demand periods.
- Poor operational planning.

This project predicts hourly bike rentals for the next 24 hours using historical demand patterns.

## 3. Dataset

**Dataset:** UCI Bike Sharing Dataset

**Source:** https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset

Dataset details:
- Time period: 2011–2012
- Total records: 17,379 hourly observations
- Target variable: `cnt`
- Data frequency: Hourly

The target variable `cnt` represents the total number of bike rentals.

The variables `casual` and `registered` were excluded from model inputs because their sum equals the target variable.

Actual future-day weather was not used because it is unavailable at forecast time.

## 4. Forecasting Models

Three forecasting approaches were implemented.

### Model 1: Baseline

Same-hour-last-week forecasting.

The predicted rental count is taken from the same hour exactly seven days earlier.

### Model 2: Gradient Boosting Regressor

A machine learning model trained using:
- Calendar information
- Hour of the day
- Weekday and working-day information
- Historical demand from the previous 24 hours
- Historical demand from the previous 168 hours

SHAP was used to explain the model's predictions.

### Model 3: SARIMA

A classical time-series forecasting model.

Configuration:
- Order: (1, 0, 1)
- Seasonal order: (1, 0, 1, 24)
- Historical training window: 90 days

The model generates rolling 24-hour forecasts.

## 5. Model Evaluation

The final 28 days of the dataset were used for testing.

| Model | MAE | RMSE |
|---|---:|---:|
| Baseline | 63.23 | 110.51 |
| Gradient Boosting | 71.38 | 109.27 |
| SARIMA | 76.98 | 113.13 |

### Model Selection

The Baseline model achieved the lowest MAE, while Gradient Boosting achieved the lowest RMSE.

The Baseline model was selected as the recommended model because of its lower average absolute error and simplicity.

Gradient Boosting remains an alternative model with slightly lower RMSE.

## 6. Explainable AI

SHAP (SHapley Additive exPlanations) was used to understand Gradient Boosting predictions.

The explanation module provides:
- Daily demand explanations.
- Top three influencing factors.
- Reasons for peak-hour demand.
- Reliability notes for unusual days.

A what-if validation was also performed by changing a historical demand input and observing the resulting change in the model prediction.

The Baseline and SARIMA models use their own model-specific descriptive explanations rather than SHAP.

## 7. Streamlit Dashboard

The project includes an interactive dashboard developed using Streamlit.

Dashboard features:
- Date selection.
- Selection between Baseline, Gradient Boosting and SARIMA.
- 24-hour predicted versus actual demand chart.
- Daily demand summary.
- Top three peak demand hours.
- Model performance comparison.
- Explainable AI section.
- Operator recommendations.

## 8. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- SHAP
- Statsmodels
- Streamlit
- Joblib

## 9. Project Structure

```text
Bike_Share_Demand_Planner/
│
├── app.py
├── check_data.py
├── explore_data.py
├── split_data.py
├── baseline.py
├── gradient_boosting.py
├── tune_model.py
├── final_evaluation.py
├── sarima_model.py
├── explainability.py
│
├── data/
│   └── hour.csv
│
├── models/
│
├── reports/
│   ├── baseline_predictions.csv
│   ├── gradient_boosting_predictions.csv
│   ├── final_test_predictions.csv
│   ├── final_test_metrics.csv
│   ├── model_comparison.csv
│   ├── sarima_predictions.csv
│   ├── daily_explanations.csv
│   ├── peak_hour_explanations.csv
│   └── validation_tuning_results.csv
│
└── README.md
```

## 10. Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project folder:

```bash
cd Bike_Share_Demand_Planner
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels shap streamlit joblib
```

## 11. Run the Application

Make sure the dataset and generated report CSV files are available.

Run:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## 12. Limitations

- Predictions represent total hourly rentals, not individual station demand.
- Actual future-day weather is not included.
- Two actual hourly observations are missing in the final test period.
- Historical patterns may not capture unexpected events.
- Forecast accuracy may vary across different days.

## 13. Future Improvements

- Integrate weather forecasts available at prediction time.
- Add station-level demand forecasting.
- Include live bike availability data.
- Develop automatic bicycle repositioning recommendations.
- Deploy the dashboard online.

## 14. Dataset Citation

Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository.

https://doi.org/10.24432/C5W894

## Author

Developed as part of the Rapid Acceleration Partners (RAP) Internship Assignment.

**Project:** Bike Share Demand Planner with Explainable Forecasts
