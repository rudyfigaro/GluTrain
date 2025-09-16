import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
import time

def create_multi_horizon_labels(df, horizons=[30, 60, 90]):
    """
    Create labels for multiple prediction horizons by shifting glucose values forward.
    
    Args:
        df: DataFrame with 'glucose_mgdl' column
        horizons: List of prediction horizons in minutes
    
    Returns:
        DataFrame with additional label columns for each horizon
    """
    df_multi = df.copy()
    
    # Assuming 5-minute intervals (based on your data structure)
    interval_minutes = 5
    
    for horizon in horizons:
        # Calculate how many steps to shift forward
        steps = horizon // interval_minutes
        label_col = f'label_{horizon}m'
        
        # Create forward-shifted labels
        df_multi[label_col] = df_multi['glucose_mgdl'].shift(-steps)
        
        print(f"Created {label_col}: {df_multi[label_col].notna().sum()} valid labels")
    
    return df_multi

def train_multi_horizon_model(df, horizons=[30, 60, 90]):
    """
    Train a multi-output model for multiple prediction horizons.
    """
    print("="*60)
    print("MULTI-HORIZON CGM PREDICTION MODEL")
    print("="*60)
    
    # Create multi-horizon labels
    print("\nCreating multi-horizon labels...")
    df_multi = create_multi_horizon_labels(df, horizons)
    
    # Prepare features and targets
    print("\nPreparing features and targets...")
    feature_cols = [col for col in df_multi.columns if col not in 
                   ['user_id', 'timestamp', 'glucose_mgdl'] + [f'label_{h}m' for h in horizons]]
    
    X = df_multi[feature_cols]
    y_cols = [f'label_{h}m' for h in horizons]
    y = df_multi[y_cols]
    
    print(f"Features shape: {X.shape}")
    print(f"Targets shape: {y.shape}")
    print(f"Feature names: {list(X.columns)}")
    print(f"Target columns: {y_cols}")
    
    # Remove rows with NaN targets (due to forward shifting)
    valid_mask = y.notna().all(axis=1)
    X = X[valid_mask]
    y = y[valid_mask]
    
    print(f"After removing NaN targets: X={X.shape}, y={y.shape}")
    
    # Train/Test split
    print("\nSplitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Save test data for later inference
    print("\nSaving test data for inference...")
    X_test.to_csv("X_test_multi_horizon.csv", index=False)
    y_test.to_csv("y_test_multi_horizon.csv", index=False)
    print("Test data saved:")
    print("  - X_test_multi_horizon.csv (features for testing)")
    print("  - y_test_multi_horizon.csv (actual values for comparison)")
    
    # Train multi-output model
    print("\n" + "="*50)
    print("TRAINING MULTI-OUTPUT XGBOOST MODEL")
    print("="*50)
    print("Model parameters:")
    print("  - objective: reg:squarederror")
    print("  - n_estimators: 400")
    print("  - max_depth: 6")
    print("  - learning_rate: 0.05")
    print(f"  - Outputs: {len(horizons)} horizons ({horizons} minutes)")
    
    start_time = time.time()
    
    # Use MultiOutputRegressor to handle multiple targets
    base_model = xgb.XGBRegressor(
        objective="reg:squarederror", 
        n_estimators=400, 
        max_depth=6, 
        learning_rate=0.05
    )
    model = MultiOutputRegressor(base_model)
    
    print(f"\nStarting training at {time.strftime('%H:%M:%S')}...")
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    print(f"Training completed at {time.strftime('%H:%M:%S')}")
    print(f"Total training time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
    
    # Save the trained model
    print("\nSaving model...")
    # Note: MultiOutputRegressor doesn't have save_model, so we'll save each estimator
    for i, horizon in enumerate(horizons):
        model.estimators_[i].save_model(f"cgm_multi_horizon_{horizon}m_model.json")
    print(f"Models saved as 'cgm_multi_horizon_*m_model.json'")
    
    # Make predictions
    print("\n" + "="*50)
    print("MAKING PREDICTIONS")
    print("="*50)
    print("Generating predictions on test set...")
    preds = model.predict(X_test)
    
    # Calculate metrics for each horizon
    print("\nPREDICTION METRICS BY HORIZON:")
    print("-" * 50)
    for i, horizon in enumerate(horizons):
        rmse = np.sqrt(mean_squared_error(y_test.iloc[:, i], preds[:, i]))
        r2 = r2_score(y_test.iloc[:, i], preds[:, i])
        print(f"{horizon:2d}min horizon: RMSE={rmse:.2f}, R²={r2:.4f}")
    
    # Display prediction details
    print("\nPREDICTION DETAILS:")
    print("-" * 50)
    for i, horizon in enumerate(horizons):
        horizon_preds = preds[:, i]
        print(f"{horizon:2d}min horizon:")
        print(f"  Range: {horizon_preds.min():.1f} - {horizon_preds.max():.1f}")
        print(f"  Mean: {horizon_preds.mean():.1f}")
        print(f"  Std: {horizon_preds.std():.1f}")
    
    # Show first few predictions vs actual for each horizon
    print(f"\nFirst 3 predictions vs actual for each horizon:")
    print("-" * 80)
    for i, horizon in enumerate(horizons):
        print(f"\n{horizon}min horizon:")
        print(f"{'Index':<8} {'Actual':<10} {'Predicted':<10} {'Difference':<12}")
        print("-" * 40)
        for j in range(min(3, len(preds))):
            actual = y_test.iloc[j, i]
            predicted = preds[j, i]
            diff = predicted - actual
            print(f"{j:<8} {actual:<10.1f} {predicted:<10.1f} {diff:<+12.1f}")
    
    return model, X_test, y_test, preds

def load_and_predict_multi_horizon(model_paths, X_test_path, horizons=[30, 60, 90]):
    """
    Load trained models and make predictions on new data.
    """
    print("="*60)
    print("LOADING MODELS AND MAKING PREDICTIONS")
    print("="*60)
    
    # Load test data
    X_test = pd.read_csv(X_test_path)
    print(f"Loaded test data: {X_test.shape}")
    
    # Load models
    models = []
    for i, horizon in enumerate(horizons):
        model_path = f"cgm_multi_horizon_{horizon}m_model.json"
        model = xgb.XGBRegressor()
        model.load_model(model_path)
        models.append(model)
        print(f"Loaded model for {horizon}min horizon")
    
    # Make predictions
    predictions = []
    for i, (model, horizon) in enumerate(zip(models, horizons)):
        pred = model.predict(X_test)
        predictions.append(pred)
        print(f"Generated {horizon}min predictions: {len(pred)} samples")
    
    # Combine predictions
    preds_array = np.column_stack(predictions)
    
    print(f"\nCombined predictions shape: {preds_array.shape}")
    print("Prediction summary:")
    for i, horizon in enumerate(horizons):
        horizon_preds = preds_array[:, i]
        print(f"  {horizon}min: mean={horizon_preds.mean():.1f}, std={horizon_preds.std():.1f}")
    
    return preds_array

if __name__ == "__main__":
    # Load dataset
    print("Loading dataset...")
    df = pd.read_csv("xgb_U002_30min_v2.csv", parse_dates=["timestamp"])
    print(f"Dataset loaded: {len(df)} rows, {len(df.columns)} columns")
    
    # Train multi-horizon model
    horizons = [30, 60, 90]  # Prediction horizons in minutes
    model, X_test, y_test, preds = train_multi_horizon_model(df, horizons)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("You can now use this model to predict glucose levels at:")
    for horizon in horizons:
        print(f"  - {horizon} minutes ahead")
    print("\nTo make predictions on new data, use the load_and_predict_multi_horizon() function.")
