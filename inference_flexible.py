import pandas as pd
import numpy as np
import xgboost as xgb
from feature_builder import CGMFeatureBuilder
import warnings

class FlexibleCGMInference:
    """
    Flexible CGM inference that handles missing data gracefully.
    """
    
    def __init__(self, model_path="cgm_single_model_all_horizons.json"):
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
    
    def validate_input_data(self, df):
        """
        Validate and provide feedback on input data quality.
        
        Args:
            df: DataFrame with sensor data
        
        Returns:
            dict: Validation results and recommendations
        """
        validation = {
            'required_columns': ['timestamp', 'glucose_mgdl'],
            'optional_columns': ['carbs', 'bolus', 'exercise_active', 'stress', 'is_sleeping', 
                               'hr', 'steps', 'smbg_value', 'smbg_timestamp'],
            'missing_required': [],
            'missing_optional': [],
            'data_quality_score': 0.0,
            'recommendations': []
        }
        
        # Check required columns
        for col in validation['required_columns']:
            if col not in df.columns:
                validation['missing_required'].append(col)
        
        # Check optional columns
        for col in validation['optional_columns']:
            if col not in df.columns:
                validation['missing_optional'].append(col)
        
        # Calculate data quality score
        total_columns = len(validation['required_columns']) + len(validation['optional_columns'])
        available_columns = total_columns - len(validation['missing_required']) - len(validation['missing_optional'])
        validation['data_quality_score'] = available_columns / total_columns
        
        # Generate recommendations
        if validation['missing_required']:
            validation['recommendations'].append(f"CRITICAL: Missing required columns: {validation['missing_required']}")
        
        if 'bolus' in validation['missing_optional']:
            validation['recommendations'].append("WARNING: Missing bolus data - predictions may be less accurate for meal responses")
        
        if 'carbs' in validation['missing_optional']:
            validation['recommendations'].append("WARNING: Missing carbs data - predictions may be less accurate for meal responses")
        
        if 'hr' in validation['missing_optional']:
            validation['recommendations'].append("INFO: Missing heart rate data - predictions may be less accurate for exercise responses")
        
        if 'steps' in validation['missing_optional']:
            validation['recommendations'].append("INFO: Missing steps data - predictions may be less accurate for activity responses")
        
        return validation
    
    def predict_with_quality_assessment(self, df, horizons=[30, 60, 90]):
        """
        Make predictions with data quality assessment.
        
        Args:
            df: DataFrame with sensor data
            horizons: List of prediction horizons in minutes
        
        Returns:
            dict: Predictions with quality assessment
        """
        # Validate input data
        validation = self.validate_input_data(df)
        
        # Make predictions
        predictions = {}
        for horizon in horizons:
            features = self.feature_builder.build_features(df, horizon)
            features_array = features.values.reshape(1, -1)
            pred = self.model.predict(features_array)[0]
            predictions[f'{horizon}min'] = pred
        
        # Calculate confidence based on data quality
        base_confidence = 0.85  # Base confidence for complete data
        quality_penalty = (1 - validation['data_quality_score']) * 0.3
        confidence = max(0.5, base_confidence - quality_penalty)
        
        return {
            'predictions': predictions,
            'data_quality_score': validation['data_quality_score'],
            'confidence': confidence,
            'validation': validation,
            'recommendations': validation['recommendations']
        }
    
    def predict_minimal_data(self, glucose_values, timestamps, horizons=[30, 60, 90]):
        """
        Make predictions with minimal data (just glucose and timestamps).
        
        Args:
            glucose_values: List or array of glucose values
            timestamps: List or array of timestamps
            horizons: List of prediction horizons in minutes
        
        Returns:
            dict: Predictions with minimal data warning
        """
        # Create minimal DataFrame
        df = pd.DataFrame({
            'timestamp': pd.to_datetime(timestamps),
            'glucose_mgdl': glucose_values
        })
        
        # Sort by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Make predictions
        result = self.predict_with_quality_assessment(df, horizons)
        
        # Add warning for minimal data
        result['warnings'] = [
            "Using minimal data (glucose only) - predictions may be less accurate",
            "Consider adding carbs, bolus, and activity data for better accuracy"
        ]
        
        return result
    
    def predict_with_meal_context(self, df, meal_carbs=None, bolus_units=None, 
                                 meal_time=None, horizons=[30, 60, 90]):
        """
        Make predictions with explicit meal context.
        
        Args:
            df: DataFrame with sensor data
            meal_carbs: Carbs in the meal (grams)
            bolus_units: Insulin units given
            meal_time: When the meal was consumed
            horizons: List of prediction horizons in minutes
        
        Returns:
            dict: Predictions with meal context
        """
        # Add meal context to the DataFrame
        df_enhanced = df.copy()
        
        if meal_carbs is not None and meal_time is not None:
            # Add carbs at meal time
            meal_timestamp = pd.to_datetime(meal_time)
            df_enhanced.loc[df_enhanced['timestamp'] == meal_timestamp, 'carbs'] = meal_carbs
        
        if bolus_units is not None and meal_time is not None:
            # Add bolus at meal time
            meal_timestamp = pd.to_datetime(meal_time)
            df_enhanced.loc[df_enhanced['timestamp'] == meal_timestamp, 'bolus'] = bolus_units
        
        # Make predictions
        result = self.predict_with_quality_assessment(df_enhanced, horizons)
        
        # Add meal context info
        result['meal_context'] = {
            'meal_carbs': meal_carbs,
            'bolus_units': bolus_units,
            'meal_time': meal_time
        }
        
        return result

def example_usage():
    """
    Example showing different data quality scenarios.
    """
    print("="*60)
    print("FLEXIBLE CGM INFERENCE EXAMPLES")
    print("="*60)
    
    # Initialize inference
    inference = FlexibleCGMInference()
    
    # Example 1: Complete data
    print("\n1. COMPLETE DATA EXAMPLE:")
    print("-" * 40)
    complete_data = {
        'timestamp': pd.date_range('2025-01-01 07:00:00', periods=50, freq='5min'),
        'glucose_mgdl': np.random.normal(130, 15, 50),
        'carbs': np.random.poisson(3, 50),
        'bolus': np.random.poisson(1, 50),
        'exercise_active': np.random.choice([0, 1], 50, p=[0.9, 0.1]),
        'hr': np.random.normal(75, 10, 50),
        'steps': np.random.poisson(8, 50)
    }
    df_complete = pd.DataFrame(complete_data)
    
    result_complete = inference.predict_with_quality_assessment(df_complete)
    print(f"Data quality score: {result_complete['data_quality_score']:.2f}")
    print(f"Confidence: {result_complete['confidence']:.2f}")
    print("Predictions:", result_complete['predictions'])
    
    # Example 2: Minimal data (glucose only)
    print("\n2. MINIMAL DATA EXAMPLE (glucose only):")
    print("-" * 40)
    glucose_values = np.random.normal(130, 15, 50)
    timestamps = pd.date_range('2025-01-01 07:00:00', periods=50, freq='5min')
    
    result_minimal = inference.predict_minimal_data(glucose_values, timestamps)
    print(f"Data quality score: {result_minimal['data_quality_score']:.2f}")
    print(f"Confidence: {result_minimal['confidence']:.2f}")
    print("Predictions:", result_minimal['predictions'])
    print("Warnings:", result_minimal['warnings'])
    
    # Example 3: With meal context
    print("\n3. MEAL CONTEXT EXAMPLE:")
    print("-" * 40)
    result_meal = inference.predict_with_meal_context(
        df_complete, 
        meal_carbs=45, 
        bolus_units=5, 
        meal_time='2025-01-01 07:30:00'
    )
    print(f"Data quality score: {result_meal['data_quality_score']:.2f}")
    print(f"Confidence: {result_meal['confidence']:.2f}")
    print("Predictions:", result_meal['predictions'])
    print("Meal context:", result_meal['meal_context'])

if __name__ == "__main__":
    example_usage()
