import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score
import time

# Load dataset
print("Loading dataset...")
df = pd.read_csv("cgm.csv", sep="|")
print(f"Dataset loaded: {len(df)} rows, {len(df.columns)} columns")
print(f"Columns: {list(df.columns)}")

# Parse datetime
print("Parsing datetime...")
df["DataDtTm"] = pd.to_datetime(df["DataDtTm"], format="%d%b%y:%H:%M:%S")

# Sort
print("Sorting data...")
df = df.sort_values(["PtID", "DataDtTm"]).reset_index(drop=True)
print(f"Data sorted by PtID and DataDtTm")

# Parameters
horizon = 30   # minutes to forecast
interval = 5   # data frequency (5 min)
steps_ahead = horizon // interval
print(f"Forecast horizon: {horizon} minutes, steps ahead: {steps_ahead}")

# Feature engineering: lag features
print("Creating lag features...")
for lag in range(1, 7):  # last 6 steps (30 minutes back)
    df[f"CGM_lag_{lag}"] = df.groupby("PtID")["CGM"].shift(lag)
    print(f"  Created CGM_lag_{lag}")

# Rolling stats (last 6 readings = 30 minutes)
print("Creating rolling statistics...")
df["CGM_mean_30m"] = df.groupby("PtID")["CGM"].rolling(6).mean().reset_index(level=0, drop=True)
df["CGM_std_30m"] = df.groupby("PtID")["CGM"].rolling(6).std().reset_index(level=0, drop=True)
print("  Created CGM_mean_30m and CGM_std_30m")

# Time features
print("Creating time features...")
df["hour"] = df["DataDtTm"].dt.hour
df["dayofweek"] = df["DataDtTm"].dt.dayofweek
print("  Created hour and dayofweek features")

# Label: CGM 30 minutes into the future
print("Creating labels...")
df["label"] = df.groupby("PtID")["CGM"].shift(-steps_ahead)

# Drop NaNs from lags/labels
print("Dropping NaN values...")
initial_rows = len(df)
df = df.dropna().reset_index(drop=True)
final_rows = len(df)
print(f"  Dropped {initial_rows - final_rows} rows due to NaN values")
print(f"  Final dataset: {final_rows} rows")

# Train/Test split
print("Preparing train/test split...")
X = df.drop(columns=["label", "DataDtTm", "Period", "PtID", "CGM"])
y = df["label"]
print(f"  Features shape: {X.shape}")
print(f"  Labels shape: {y.shape}")
print(f"  Feature names: {list(X.columns)}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
print(f"  Training set: {len(X_train)} samples")
print(f"  Test set: {len(X_test)} samples")

# Train XGBoost
print("\n" + "="*50)
print("TRAINING XGBOOST MODEL")
print("="*50)
print(f"Model parameters:")
print(f"  - n_estimators: 300")
print(f"  - learning_rate: 0.05")
print(f"  - max_depth: 5")

start_time = time.time()
model = xgb.XGBRegressor(
    objective="reg:squarederror",
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5
)
print(f"\nStarting training at {time.strftime('%H:%M:%S')}...")
model.fit(X_train, y_train)
training_time = time.time() - start_time
print(f"Training completed at {time.strftime('%H:%M:%S')}")
print(f"Total training time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")

# Save the trained model
print("\nSaving model...")
model.save_model("cgm_xgboost_model.json")
print("Model saved as 'cgm_xgboost_model.json'")

# Evaluate
print("\n" + "="*50)
print("EVALUATING MODEL")
print("="*50)
print("Making predictions...")
preds = model.predict(X_test)
print("Calculating metrics...")
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)
print(f"RMSE: {rmse:.2f}")
print(f"R²: {r2:.4f}")

# Display prediction details
print("\nPREDICTION DETAILS:")
print("-" * 30)
print(f"Number of predictions: {len(preds)}")
print(f"Prediction range: {preds.min():.1f} - {preds.max():.1f}")
print(f"Prediction mean: {preds.mean():.1f}")
print(f"Prediction std: {preds.std():.1f}")

# Show first few predictions vs actual values
print("\nFIRST 10 PREDICTIONS vs ACTUAL:")
print("-" * 40)
print(f"{'Index':<8} {'Actual':<10} {'Predicted':<10} {'Difference':<12} {'% Error':<10}")
print("-" * 40)
for i in range(min(10, len(preds))):
    actual = y_test.iloc[i]
    predicted = preds[i]
    diff = predicted - actual
    pct_error = (abs(diff) / actual) * 100 if actual != 0 else 0
    print(f"{i:<8} {actual:<10.1f} {predicted:<10.1f} {diff:<+12.1f} {pct_error:<10.1f}%")

# Show last 10 predictions vs actual values
print("\nLAST 10 PREDICTIONS vs ACTUAL:")
print("-" * 40)
print(f"{'Index':<8} {'Actual':<10} {'Predicted':<10} {'Difference':<12} {'% Error':<10}")
print("-" * 40)
for i in range(max(0, len(preds) - 10), len(preds)):
    actual = y_test.iloc[i]
    predicted = preds[i]
    diff = predicted - actual
    pct_error = (abs(diff) / actual) * 100 if actual != 0 else 0
    print(f"{i:<8} {actual:<10.1f} {predicted:<10.1f} {diff:<+12.1f} {pct_error:<10.1f}%")

# Show some statistics about prediction accuracy
print("\nPREDICTION ACCURACY STATISTICS:")
print("-" * 35)
abs_errors = np.abs(preds - y_test)
print(f"Mean Absolute Error: {abs_errors.mean():.2f}")
print(f"Median Absolute Error: {np.median(abs_errors):.2f}")
print(f"Max Absolute Error: {abs_errors.max():.2f}")
print(f"Predictions within ±10% of actual: {((abs_errors / y_test) <= 0.1).sum()} / {len(preds)} ({(abs_errors / y_test <= 0.1).mean()*100:.1f}%)")
print(f"Predictions within ±20% of actual: {((abs_errors / y_test) <= 0.2).sum()} / {len(preds)} ({(abs_errors / y_test <= 0.2).mean()*100:.1f}%)")

print("="*50)

# Display first 2rows X data
print("\nFIRST 2 ROWS OF X_TRAIN (Features):")
print("-" * 50)
print(X_train.head(2).to_string())

print("\nFIRST 2 ROWS OF X_TEST (Features):")
print("-" * 50)
print(X_test.head(2).to_string())

print("\nFIRST 2 ROWS OF Y_TEST (Actual Values):")
print("-" * 50)
print(y_test.head(2).to_string())