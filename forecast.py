"""Forecast hourly NYC taxi trips for January 2019 with Holt-Winters
exponential smoothing and check the forecasts against the actual trips.

Compares two models:
  1. Original: daily (24-hour) seasonality on raw trip counts
  2. Improved: weekly (168-hour) seasonality on log trip counts

Run:  pip install pandas numpy statsmodels matplotlib
      python forecast.py
"""

import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.api import ExponentialSmoothing

warnings.filterwarnings("ignore")

# Load 2018 hourly training data and actual January 2019 trips
train = pd.read_csv("assignment_data_train.csv", parse_dates=["Timestamp"])
y_train = train.set_index("Timestamp")["trips"].asfreq("h")

actual = pd.read_csv("actual_jan2019.csv", parse_dates=["Timestamp"])
actual = actual.set_index("Timestamp")["trips"]

HOURS = 744  # all of January 2019


def evaluate(name, forecast):
    errors = forecast - actual.values
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    mape = np.mean(np.abs(errors) / actual.values) * 100
    print(f"{name:<45} MAE {mae:6,.0f} | RMSE {rmse:6,.0f} | MAPE {mape:5.1f}%")


# 1. Original model: daily cycle on raw counts
original = ExponentialSmoothing(y_train, seasonal="add", seasonal_periods=24).fit()
pred_original = original.forecast(HOURS).values

# 2. Improved model: weekly cycle on log counts
#    - 168-hour season captures weekday vs. weekend patterns
#    - log transform keeps forecasts positive and handles bigger swings at busy hours
improved = ExponentialSmoothing(np.log(y_train), seasonal="add", seasonal_periods=168).fit()
pred_improved = np.exp(improved.forecast(HOURS).values)

print(f"Average actual trips per hour (Jan 2019): {actual.mean():,.0f}\n")
evaluate("Original (daily season, raw counts)", pred_original)
evaluate("Improved (weekly season, log counts)", pred_improved)

# Save the improved model and its forecasts
with open("model.pkl", "wb") as f:
    pickle.dump(improved, f)
pd.Series(pred_improved, index=actual.index, name="predicted_trips").to_csv("predictions.csv")

# Chart: first two weeks of January
window = slice(0, 24 * 14)
plt.figure(figsize=(12, 5))
plt.plot(actual.index[window], actual.values[window], label="Actual", color="black", linewidth=1.6)
plt.plot(actual.index[window], pred_original[window], label="Original model (daily season)",
         color="#999999", linestyle=":", linewidth=1.4)
plt.plot(actual.index[window], pred_improved[window], label="Improved model (weekly season, log)",
         color="#d62728", linestyle="--", linewidth=1.6)
plt.axhline(0, color="black", linewidth=0.6)
plt.title("NYC Taxi Trips per Hour: Forecast vs. Actual (Jan 1-14, 2019)", fontsize=13, fontweight="bold")
plt.xlabel("Date")
plt.ylabel("Trips per hour")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("forecast_vs_actual.png", dpi=120)
print("\nSaved: model.pkl, predictions.csv, forecast_vs_actual.png")
