# NYC Taxi Demand Forecasting

**Forecasting hourly taxi trips in New York City for a full month: forecast error cut by 54% by modeling the weekly cycle**

## Business question
How many taxi trips will be requested in each hour of the coming month? Accurate hourly forecasts help a taxi operator plan how many drivers to put on the road at each time of day and day of the week.

## Data
- `assignment_data_train.csv`: hourly NYC taxi trip counts for **all of 2018** (8,760 hours)
- `actual_jan2019.csv`: actual hourly trips for **January 2019** (744 hours), used only to check the forecast
- Average demand in January 2019: about **10,300 trips per hour**

## Method
Both models use **Holt-Winters exponential smoothing** (statsmodels), trained on 2018 and asked to forecast all 744 hours of January 2019.

| | Original model | Improved model |
|---|---|---|
| Seasonal cycle | Daily (24 hours) | **Weekly (168 hours)** |
| Target | Raw trip counts | **Log of trip counts** |

**Why the changes help:**
- **Weekly cycle:** demand is not the same every day. Fridays and Saturdays are much busier than Mondays, which a 24-hour cycle cannot capture.
- **Log transform:** the original model predicted *negative* trips at night (impossible). Modeling the log keeps every forecast positive and handles the bigger swings at busy hours.

## Results

| Model | MAE (trips/hour) | RMSE | MAPE |
|---|---|---|---|
| Original (daily season, raw counts) | 2,987 | 3,627 | 48.1% |
| **Improved (weekly season, log counts)** | **1,381** | **2,152** | **20.3%** |

The improved model cuts the average hourly error by **54%**.

![Forecast vs actual](forecast_vs_actual.png)

**What the chart shows:** the improved model (red) follows the real demand (black) closely, including the busier weekend nights. The original model (gray) misses the weekly pattern and drops below zero at night. The improved model overestimates the first few days, because New Year's week has unusually low demand. Adding holiday effects would be the next improvement.

## Files
- `forecast.py`: trains both models, compares them with actual trips, and saves the chart
- `model.pkl`: the trained improved model · `predictions.csv`: its January 2019 forecast
- `assignment1.ipynb`: original notebook

## Tools
Python · pandas · statsmodels · Matplotlib

## How to run
```bash
pip install -r requirements.txt
python forecast.py
```

---
*Original model built for ECON 8310 Business Forecasting, University of Nebraska Omaha; extended in 2026 with weekly seasonality, a log transform, and accuracy evaluation.*
