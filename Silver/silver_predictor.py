# ======================================================
# SilverSight AI
# Commodity Price Prediction System
# Predicting Silver Futures Prices (Return-Adjusted)
# ======================================================
import importlib.util
import subprocess
import sys

packages = {
    "numpy": "numpy",
    "pandas": "pandas",
    "yfinance": "yfinance",
    "matplotlib": "matplotlib",
    "sklearn": "scikit-learn",
}

for import_name, pip_name in packages.items():
    if importlib.util.find_spec(import_name) is None:
        print(f"{pip_name} not found. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])
    else:
        print(f"{pip_name} is already installed.")


import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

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

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

# Ensure chronological datetime index and remove any duplicate dates
df.index = pd.to_datetime(df.index)
df = df[~df.index.duplicated(keep="first")].sort_index()

print(f"\nRows Retrieved: {len(df)}")

# ------------------------------------------------------
# STEP 2 - FEATURE ENGINEERING
# ------------------------------------------------------

# Daily percentage return: (Close_t - Close_{t-1}) / Close_{t-1}
df["Daily_Return"] = df["Close"].pct_change()

# Simple moving averages for short- and medium-term price trends
df["MA7"] = df["Close"].rolling(window=7).mean()
df["MA30"] = df["Close"].rolling(window=30).mean()

# 30-day rolling standard deviation of daily returns (scale-invariant volatility)
df["Volatility"] = df["Daily_Return"].rolling(window=30).std()

# Price relative to moving averages (dimensionless ratios)
df["Close_to_MA7"] = df["Close"] / df["MA7"]
df["Close_to_MA30"] = df["Close"] / df["MA30"]

# Intraday high-low spread as a percentage of closing price
df["High_Low_Range"] = (df["High"] - df["Low"]) / df["Close"]

# ------------------------------------------------------
# TARGET VARIABLE
# ------------------------------------------------------

df["Target_Return"] = df["Close"].pct_change().shift(-1)
df["Actual_Next_Close"] = df["Close"].shift(-1)

# Drop rows with NaN values caused by rolling windows and target shift
df.dropna(inplace=True)
print(f"Rows After Cleaning: {len(df)}")

# ------------------------------------------------------
# STEP 3 - SELECT FEATURES
# ------------------------------------------------------

features = [
    "Daily_Return",
    "Close_to_MA7",
    "Close_to_MA30",
    "High_Low_Range",
    "Volatility",
    "Volume"
]

X = df[features]
y = df["Target_Return"]

# ------------------------------------------------------
# STEP 4 - TRAIN TEST SPLIT
# ------------------------------------------------------

# Keep time order (shuffle=False) so we don't accidentally train on future data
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

# Random Forest handles non-linear relationships well and gives us feature importance
# max_depth limits how complex each tree can get
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# ------------------------------------------------------
# STEP 6 - PREDICTIONS (CONVERTED BACK TO DOLLARS)
# ------------------------------------------------------

pred_returns = model.predict(X_test)

# Turn the predicted returns back into dollar prices for easier evaluation
test_close_prices = df.loc[X_test.index, "Close"]
actual_next_prices = df.loc[X_test.index, "Actual_Next_Close"]
predicted_next_prices = test_close_prices * (1 + pred_returns)

# ------------------------------------------------------
# STEP 7 - EVALUATION
# ------------------------------------------------------

# Metrics are calculated on the reconstructed dollar prices
mae = mean_absolute_error(actual_next_prices, predicted_next_prices)
mse = mean_squared_error(actual_next_prices, predicted_next_prices)
rmse = np.sqrt(mse)
r2 = r2_score(actual_next_prices, predicted_next_prices)

print("===== MODEL RESULTS =====")
print(f"MAE :  {mae:.2f}")
print(f"RMSE:  {rmse:.2f}")
print(f"R²  :  {r2:.4f}")

# ------------------------------------------------------
# STEP 8 - FEATURE IMPORTANCE (FORMATTED AS PERCENTAGES)
# ------------------------------------------------------

importance = pd.DataFrame({
    "Feature": features,
    "Weight (%)": (model.feature_importances_ * 100).round(2)
}).sort_values(by="Weight (%)", ascending=False)

feature_descriptions = {
    "Daily_Return": "Daily percentage gain/loss",
    "Close_to_MA7": "Price relative to 7-day average",
    "Close_to_MA30": "Price relative to 30-day average",
    "High_Low_Range": "Intraday high-low spread (%)",
    "Volatility": "30-day standard deviation",
    "Volume": "Trading volume"
}

importance["Description"] = importance["Feature"].map(feature_descriptions)

print("\nFeature Importance\n")
print(importance.to_string(index=False))

# ------------------------------------------------------
# STEP 9 - FUTURE PREDICTION
# ------------------------------------------------------

# Use the most recent row to forecast the next close
latest_data = X.iloc[-1:]
future_return = model.predict(latest_data)[0]

latest_close = float(df["Close"].iloc[-1])
future_price = latest_close * (1 + future_return)

print("\n===== FUTURE PRICE FORECAST =====")
print(f"Current Silver Price : ${latest_close:.2f}")
print(f"Predicted Change     : {future_return * 100:+.2f}%")
print(f"Predicted Next Close : ${future_price:.2f}")

# ------------------------------------------------------
# OPTIONAL BUY / HOLD / SELL SIGNAL
# ------------------------------------------------------

# Simple thresholds — more of a demo than a real trading rule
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
    X_test.index,
    actual_next_prices.values,
    label="Actual Price",
    linewidth=2
)

plt.plot(
    X_test.index,
    predicted_next_prices.values,
    label="Predicted Price",
    linewidth=2
)

plt.gca().yaxis.set_major_formatter(ticker.StrMethodFormatter('${x:,.2f}'))
plt.title("Silver Futures - Actual vs Predicted")
plt.xlabel("Date")
plt.ylabel("Silver Price ($)")
plt.legend()
plt.tight_layout()
plt.show()

# ------------------------------------------------------
# STEP 11 - FEATURE IMPORTANCE CHART
# ------------------------------------------------------

plt.figure(figsize=(8, 5))
plt.barh(importance["Feature"], importance["Weight (%)"])
plt.gca().xaxis.set_major_formatter(ticker.PercentFormatter())
plt.title("Random Forest Feature Importance (%)")
plt.xlabel("Relative Importance (%)")
plt.tight_layout()
plt.show()
