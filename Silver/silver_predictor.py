# ======================================================
# SilverSight AI
# Commodity Price Prediction System
# Predicting Silver Futures Prices
# ======================================================

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ------------------------------------------------------
# STEP 1 - DOWNLOAD DATA
# ------------------------------------------------------

print("Downloading Silver Futures data...")

df = yf.download(
    "SI=F",
    start="2015-01-01",
    end="2026-01-01"
)

print("\nRows Retrieved:", len(df))

# ------------------------------------------------------
# STEP 2 - FEATURE ENGINEERING
# ------------------------------------------------------

df["Daily_Return"] = df["Close"].pct_change()

df["MA7"] = df["Close"].rolling(window=7).mean()

df["MA30"] = df["Close"].rolling(window=30).mean()

df["Volatility"] = (
    df["Close"]
    .rolling(window=30)
    .std()
)

# ------------------------------------------------------
# TARGET VARIABLE
# Predict Tomorrow's Closing Price
# ------------------------------------------------------

df["Target"] = df["Close"].shift(-1)

# Remove Nulls

df.dropna(inplace=True)

# ------------------------------------------------------
# STEP 3 - SELECT FEATURES
# ------------------------------------------------------

features = [
    "Open",
    "High",
    "Low",
    "Volume",
    "Daily_Return",
    "MA7",
    "MA30",
    "Volatility"
]

X = df[features]

y = df["Target"]

# ------------------------------------------------------
# STEP 4 - TRAIN TEST SPLIT
# ------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    shuffle=False
)

# ------------------------------------------------------
# STEP 5 - MODEL TRAINING
# ------------------------------------------------------

print("\nTraining Random Forest Model...\n")

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

print("\nMost Recent Market Inputs")

print(latest_data.T)

# ------------------------------------------------------
# STEP 6 - PREDICTIONS
# ------------------------------------------------------

predictions = model.predict(X_test)

# ------------------------------------------------------
# STEP 7 - EVALUATION
# ------------------------------------------------------

mae = mean_absolute_error(
    y_test,
    predictions
)

mse = mean_squared_error(
    y_test,
    predictions
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test,
    predictions
)

print("===== MODEL RESULTS =====")

print(f"MAE :  {mae:.4f}")

print(f"RMSE:  {rmse:.4f}")

print(f"R²  :  {r2:.4f}")

# ------------------------------------------------------
# STEP 8 - FEATURE IMPORTANCE
# ------------------------------------------------------

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

feature_descriptions = {
    "Open": "Opening silver price",
    "High": "Highest daily silver price",
    "Low": "Lowest daily silver price",
    "Volume": "Trading volume",
    "Daily_Return": "Daily percentage gain/loss",
    "MA7": "7-day moving average",
    "MA30": "30-day moving average",
    "Volatility": "30-day standard deviation"
}

importance["Description"] = (
    importance["Feature"]
    .map(feature_descriptions)
)
print("\nFeature Importance\n")
print(importance)

# ------------------------------------------------------
# STEP 9 - FUTURE PREDICTION
# ------------------------------------------------------

latest_data = X.iloc[-1:]

future_price = model.predict(latest_data)[0]

latest_close = float(df["Close"].iloc[-1].item())

print("\n===== FUTURE PRICE FORECAST =====")

print(f"Current Silver Price : ${latest_close:.2f}")

print(
    f"Predicted Next Close : "
    f"${future_price:.2f}"
)

# ------------------------------------------------------
# OPTIONAL BUY / HOLD / SELL SIGNAL
# ------------------------------------------------------

if future_price > latest_close * 1.03:
    signal = "BUY"

elif future_price < latest_close * 0.97:
    signal = "SELL"

else:
    signal = "HOLD"

print(f"Recommendation      : {signal}")

# ------------------------------------------------------
# STEP 10 - PLOT ACTUAL VS PREDICTED
# ------------------------------------------------------

plt.figure(figsize=(12, 6))

plt.plot(
    y_test.values,
    label="Actual Price",
    linewidth=2
)

plt.plot(
    predictions,
    label="Predicted Price",
    linewidth=2
)

plt.title(
    "Silver Futures - Actual vs Predicted"
)

plt.xlabel("Trading Days")

plt.ylabel("Silver Price")

plt.legend()

plt.tight_layout()

plt.show()

# ------------------------------------------------------
# STEP 11 - FEATURE IMPORTANCE CHART
# ------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.title(
    "Random Forest Feature Importance"
)

plt.xlabel("Importance")

plt.tight_layout()

plt.show()
