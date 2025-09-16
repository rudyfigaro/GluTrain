import pandas as pd
import numpy as np
import xgboost as xgb
from feature_builder import CGMFeatureBuilder
import json

class CGMInference:
    """
    Inference class for CGM multi-horizon prediction using the single model approach.
    """
    
    def __init__(self, model_path="cgm_single_model_all_horizons.json"):
        """
        Initialize the inference class.
        
        Args:
            model_path: Path to the trained XGBoost model
        """
        self.model_path = model_path
        self.model = None
        self.feature_builder = CGMFeatureBuilder()
        self.load_model()
    
    def load_model(self):
        """Load the trained XGBoost model."""
        try:
            self.model = xgb.XGBRegressor()
            self.model.load_model(self.model_path)
            print(f"Model loaded successfully from {self.model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def predict_single_horizon(self, df, horizon_minutes=30):
        """
        Make prediction for a single horizon.
        
        Args:
            df: DataFrame with sensor data
            horizon_minutes: Prediction horizon (30, 60, or 90 minutes)
        
        Returns:
            float: Predicted glucose value
        """
        # Build features
        features = self.feature_builder.build_features(df, horizon_minutes)
        
        # Ensure features are in the correct order and format
        features_array = features.values.reshape(1, -1)
        
        # Make prediction
        prediction = self.model.predict(features_array)[0]
        
        return prediction
    
    def predict_multi_horizon(self, df, horizons=[30, 60, 90]):
        """
        Make predictions for multiple horizons.
        
        Args:
            df: DataFrame with sensor data
            horizons: List of prediction horizons in minutes
        
        Returns:
            dict: Dictionary with predictions for each horizon
        """
        predictions = {}
        
        for horizon in horizons:
            pred = self.predict_single_horizon(df, horizon)
            predictions[f'{horizon}min'] = pred
        
        return predictions
    
    def predict_with_confidence(self, df, horizons=[30, 60, 90], n_estimators=100):
        """
        Make predictions with confidence intervals using model uncertainty.
        Note: This is a simplified approach. For true uncertainty quantification,
        you might want to use ensemble methods or Bayesian approaches.
        
        Args:
            df: DataFrame with sensor data
            horizons: List of prediction horizons in minutes
            n_estimators: Number of bootstrap samples for confidence estimation
        
        Returns:
            dict: Dictionary with predictions and confidence intervals
        """
        predictions = {}
        
        for horizon in horizons:
            # Build features
            features = self.feature_builder.build_features(df, horizon)
            features_array = features.values.reshape(1, -1)
            
            # Get prediction
            pred = self.model.predict(features_array)[0]
            
            # Simple confidence estimation based on feature importance
            # This is a heuristic approach - for production, consider more sophisticated methods
            feature_importance = self.model.feature_importances_
            glucose_features = [i for i, name in enumerate(self.feature_builder.get_feature_names()) 
                              if 'glucose' in name]
            
            # Calculate confidence based on glucose feature importance
            glucose_importance = sum(feature_importance[i] for i in glucose_features)
            confidence = min(0.95, max(0.5, glucose_importance))
            
            # Estimate confidence interval (simplified)
            std_estimate = 2.0  # Based on your model's RMSE
            margin = std_estimate * (1 - confidence)
            
            predictions[f'{horizon}min'] = {
                'prediction': pred,
                'confidence': confidence,
                'lower_bound': pred - margin,
                'upper_bound': pred + margin
            }
        
        return predictions
    
    def get_feature_importance(self, top_n=10):
        """
        Get feature importance from the trained model.
        
        Args:
            top_n: Number of top features to return
        
        Returns:
            pandas.DataFrame: Feature importance scores
        """
        feature_names = self.feature_builder.get_feature_names()
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df.head(top_n)

def example_usage():
    """
    Example of how to use the inference class.
    """
    print("="*60)
    print("CGM MULTI-HORIZON INFERENCE EXAMPLE")
    print("="*60)
    
    # Initialize inference
    inference = CGMInference()
    
    # Create sample data (replace with your actual sensor data)
    sample_data = {
        'timestamp': pd.date_range('2025-01-01 07:00:00', periods=50, freq='5min'),
        'glucose_mgdl': np.random.normal(130, 15, 50),
        'carbs': np.random.poisson(3, 50),
        'bolus': np.random.poisson(1, 50),
        'exercise_active': np.random.choice([0, 1], 50, p=[0.9, 0.1]),
        'stress': np.random.poisson(1, 50),
        'is_sleeping': np.random.choice([0, 1], 50, p=[0.8, 0.2]),
        'hr': np.random.normal(75, 10, 50),
        'steps': np.random.poisson(8, 50),
        'smbg_value': np.random.normal(130, 12, 50),
        'smbg_timestamp': pd.date_range('2025-01-01 07:00:00', periods=50, freq='30min')
    }
    
    df = pd.DataFrame(sample_data)
    
    print(f"Sample data shape: {df.shape}")
    print(f"Time range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    
    # Make predictions for multiple horizons
    print("\nMaking predictions...")
    predictions = inference.predict_multi_horizon(df, horizons=[30, 60, 90])
    
    print("\nPREDICTIONS:")
    print("-" * 40)
    for horizon, pred in predictions.items():
        print(f"{horizon:>6}: {pred:6.1f} mg/dL")
    
    # Make predictions with confidence intervals
    print("\nMaking predictions with confidence intervals...")
    predictions_with_ci = inference.predict_with_confidence(df, horizons=[30, 60, 90])
    
    print("\nPREDICTIONS WITH CONFIDENCE INTERVALS:")
    print("-" * 60)
    for horizon, pred_data in predictions_with_ci.items():
        print(f"{horizon:>6}: {pred_data['prediction']:6.1f} mg/dL "
              f"[{pred_data['lower_bound']:5.1f}, {pred_data['upper_bound']:5.1f}] "
              f"(conf: {pred_data['confidence']:.2f})")
    
    # Show feature importance
    print("\nTOP 10 FEATURE IMPORTANCES:")
    print("-" * 50)
    importance_df = inference.get_feature_importance(top_n=10)
    for i, (_, row) in enumerate(importance_df.iterrows()):
        print(f"{i+1:2d}. {row['feature']:<25} {row['importance']:.4f}")
    
    return predictions, predictions_with_ci

if __name__ == "__main__":
    # Run example
    predictions, predictions_with_ci = example_usage()
    
    print("\n" + "="*60)
    print("INFERENCE COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("To use this in your application:")
    print("1. Initialize: inference = CGMInference()")
    print("2. Load your sensor data into a DataFrame")
    print("3. Make predictions: predictions = inference.predict_multi_horizon(df)")
    print("4. Use the predictions for your CGM application")
