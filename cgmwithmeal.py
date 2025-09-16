import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import time

# Load dataset
print("Loading dataset...")
df = pd.read_csv("xgb_U001_30min_v2.csv", parse_dates=["timestamp"])
print(f"Dataset loaded: {len(df)} rows, {len(df.columns)} columns")
print(f"Columns: {list(df.columns)}")

# Prepare features and target
print("\nPreparing features and target...")
X = df.drop(columns=["user_id","timestamp","glucose_mgdl","label_30m"])
y = df["label_30m"]
print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Feature names: {list(X.columns)}")

# Train/Test split
print("\nSplitting data into train/test sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
print(f"Training set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")

# Save test data for later inference
print("\nSaving test data for inference...")
X_test.to_csv("X_test_for_inference.csv", index=False)
y_test.to_csv("y_test_actual_values.csv", index=False)
print("Test data saved:")
print("  - X_test_for_inference.csv (features for testing)")
print("  - y_test_actual_values.csv (actual values for comparison)")

# Train model
print("\n" + "="*50)
print("TRAINING XGBOOST MODEL")
print("="*50)
print("Model parameters:")
print("  - objective: reg:squarederror")
print("  - n_estimators: 400")
print("  - max_depth: 6")
print("  - learning_rate: 0.05")

start_time = time.time()
model = xgb.XGBRegressor(objective="reg:squarederror", n_estimators=400, max_depth=6, learning_rate=0.05)
print(f"\nStarting training at {time.strftime('%H:%M:%S')}...")
model.fit(X_train, y_train)
training_time = time.time() - start_time
print(f"Training completed at {time.strftime('%H:%M:%S')}")
print(f"Total training time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")

# Save the trained model
print("\nSaving model...")
model.save_model("cgmwithmeal_xgboost_model.json")
print("Model saved as 'cgmwithmeal_xgboost_model.json'")

# Make predictions
print("\n" + "="*50)
print("MAKING PREDICTIONS")
print("="*50)
print("Generating predictions on test set...")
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

# Show first few predictions vs actual
print(f"\nFirst 5 predictions vs actual:")
print(f"{'Index':<8} {'Actual':<10} {'Predicted':<10} {'Difference':<12}")
print("-" * 40)
for i in range(min(5, len(preds))):
    actual = y_test.iloc[i]
    predicted = preds[i]
    diff = predicted - actual
    print(f"{i:<8} {actual:<10.1f} {predicted:<10.1f} {diff:<+12.1f}")

print("="*50)
