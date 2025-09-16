import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import time

def create_multi_horizon_labels(df, horizons=[30, 60, 90]):
    """
    Create labels for multiple prediction horizons by shifting glucose values forward.
    """
    df_multi = df.copy()
    
    # Assuming 5-minute intervals
    interval_minutes = 5
    
    for horizon in horizons:
        steps = horizon // interval_minutes
        label_col = f'label_{horizon}m'
        df_multi[label_col] = df_multi['glucose_mgdl'].shift(-steps)
        print(f"Created {label_col}: {df_multi[label_col].notna().sum()} valid labels")
    
    return df_multi

def train_single_model_multi_horizon(df, horizons=[30, 60, 90]):
    """
    Train a SINGLE model that predicts all horizons simultaneously.
    This approach flattens the multi-output problem into a single regression task.
    """
    print("="*60)
    print("SINGLE MODEL MULTI-HORIZON CGM PREDICTION")
    print("="*60)
    
    # Create multi-horizon labels
    print("\nCreating multi-horizon labels...")
    df_multi = create_multi_horizon_labels(df, horizons)
    
    # Prepare features
    print("\nPreparing features...")
    feature_cols = [col for col in df_multi.columns if col not in 
                   ['user_id', 'timestamp', 'glucose_mgdl'] + [f'label_{h}m' for h in horizons]]
    
    X = df_multi[feature_cols]
    print(f"Features shape: {X.shape}")
    print(f"Feature names: {list(X.columns)}")
    
    # Create expanded dataset for single model approach
    print("\nCreating expanded dataset for single model...")
    expanded_data = []
    
    for horizon in horizons:
        label_col = f'label_{horizon}m'
        valid_mask = df_multi[label_col].notna()
        
        # Create horizon-specific features
        X_horizon = X[valid_mask].copy()
        y_horizon = df_multi.loc[valid_mask, label_col]
        
        # Add horizon as a feature
        X_horizon['horizon_minutes'] = horizon
        
        # Add to expanded dataset
        for i in range(len(X_horizon)):
            expanded_data.append({
                **X_horizon.iloc[i].to_dict(),
                'target_glucose': y_horizon.iloc[i]
            })
    
    # Convert to DataFrame
    expanded_df = pd.DataFrame(expanded_data)
    print(f"Expanded dataset shape: {expanded_df.shape}")
    print(f"Horizon distribution:")
    print(expanded_df['horizon_minutes'].value_counts().sort_index())
    
    # Prepare final features and target
    X_final = expanded_df.drop(columns=['target_glucose'])
    y_final = expanded_df['target_glucose']
    
    print(f"Final features shape: {X_final.shape}")
    print(f"Final target shape: {y_final.shape}")
    
    # Train/Test split
    print("\nSplitting data into train/test sets...")
    X_train, X_test, y_train, y_test = train_test_split(X_final, y_final, test_size=0.2, random_state=42)
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Save test data
    print("\nSaving test data...")
    X_test.to_csv("X_test_single_model.csv", index=False)
    y_test.to_csv("y_test_single_model.csv", index=False)
    
    # Train single model
    print("\n" + "="*50)
    print("TRAINING SINGLE XGBOOST MODEL")
    print("="*50)
    print("Model parameters:")
    print("  - objective: reg:squarederror")
    print("  - n_estimators: 400")
    print("  - max_depth: 6")
    print("  - learning_rate: 0.05")
    print("  - Single model for all horizons")
    
    start_time = time.time()
    model = xgb.XGBRegressor(
        objective="reg:squarederror", 
        n_estimators=400, 
        max_depth=6, 
        learning_rate=0.05
    )
    
    print(f"\nStarting training at {time.strftime('%H:%M:%S')}...")
    model.fit(X_train, y_train)
    training_time = time.time() - start_time
    print(f"Training completed at {time.strftime('%H:%M:%S')}")
    print(f"Total training time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
    
    # Save the single model
    print("\nSaving model...")
    model.save_model("cgm_single_model_all_horizons.json")
    print("Model saved as 'cgm_single_model_all_horizons.json'")
    
    # Make predictions
    print("\n" + "="*50)
    print("MAKING PREDICTIONS")
    print("="*50)
    preds = model.predict(X_test)
    
    # Calculate overall metrics
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    print(f"Overall RMSE: {rmse:.2f}")
    print(f"Overall R²: {r2:.4f}")
    
    # Calculate metrics by horizon
    print("\nPREDICTION METRICS BY HORIZON:")
    print("-" * 50)
    for horizon in horizons:
        horizon_mask = X_test['horizon_minutes'] == horizon
        if horizon_mask.sum() > 0:
            horizon_actual = y_test[horizon_mask]
            horizon_preds = preds[horizon_mask]
            rmse = np.sqrt(mean_squared_error(horizon_actual, horizon_preds))
            r2 = r2_score(horizon_actual, horizon_preds)
            print(f"{horizon:2d}min horizon: RMSE={rmse:.2f}, R²={r2:.4f} ({horizon_mask.sum()} samples)")
    
    # Show feature importance
    print("\nTOP 10 FEATURE IMPORTANCES:")
    print("-" * 50)
    feature_importance = pd.DataFrame({
        'feature': X_final.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    for i, (_, row) in enumerate(feature_importance.head(10).iterrows()):
        print(f"{i+1:2d}. {row['feature']:<25} {row['importance']:.4f}")
    
    return model, X_test, y_test, preds

def predict_with_single_model(model_path, X_new, horizons=[30, 60, 90]):
    """
    Make predictions using the single model for multiple horizons.
    
    Args:
        model_path: Path to the saved model
        X_new: New feature data (without horizon column)
        horizons: List of horizons to predict
    
    Returns:
        Dictionary with predictions for each horizon
    """
    # Load model
    model = xgb.XGBRegressor()
    model.load_model(model_path)
    
    predictions = {}
    
    for horizon in horizons:
        # Add horizon as a feature
        X_horizon = X_new.copy()
        X_horizon['horizon_minutes'] = horizon
        
        # Make predictions
        pred = model.predict(X_horizon)
        predictions[f'{horizon}min'] = pred
        
        print(f"Generated {horizon}min predictions: {len(pred)} samples")
        print(f"  Mean: {pred.mean():.1f}, Std: {pred.std():.1f}")
    
    return predictions

if __name__ == "__main__":
    # Load dataset
    print("Loading dataset...")
    df = pd.read_csv("xgb_U002_30min_v2.csv", parse_dates=["timestamp"])
    print(f"Dataset loaded: {len(df)} rows, {len(df.columns)} columns")
    
    # Train single model for all horizons
    horizons = [30, 60, 90]
    model, X_test, y_test, preds = train_single_model_multi_horizon(df, horizons)
    
    print("\n" + "="*60)
    print("SINGLE MODEL TRAINING COMPLETED!")
    print("="*60)
    print("This single model can predict glucose levels at:")
    for horizon in horizons:
        print(f"  - {horizon} minutes ahead")
    print("\nTo make predictions, use predict_with_single_model() function.")
    print("The model learns to predict different horizons by using 'horizon_minutes' as a feature.")

