import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json

class JSONCGMFeatureBuilder:
    """
    Feature builder that accepts JSON input from frontend and converts it to the format
    expected by the trained CGM model.
    """
    
    def __init__(self):
        # Define the exact feature order from the trained model
        self.feature_columns = [
            'glucose_lag_5m', 'glucose_lag_10m', 'glucose_lag_15m', 'glucose_lag_20m', 
            'glucose_lag_25m', 'glucose_lag_30m', 'glucose_lag_45m', 'glucose_lag_60m', 
            'glucose_lag_90m', 'glucose_lag_120m', 'glucose_mean_15m', 'glucose_mean_30m', 
            'glucose_mean_60m', 'glucose_std_15m', 'glucose_std_30m', 'glucose_std_60m', 
            'delta_5m', 'delta_15m', 'carbs_last_30m', 'carbs_last_60m', 'carbs_last_120m', 
            'bolus_last_30m', 'bolus_last_60m', 'bolus_last_120m', 'exercise_active', 
            'stress_last_120m', 'is_sleeping', 'hr_mean_15m', 'hr_mean_30m', 'hr_mean_60m', 
            'steps_sum_15m', 'steps_sum_30m', 'steps_sum_60m', 'last_smbg_value', 
            'mins_since_smbg', 'hour', 'dayofweek', 'is_weekend', 'horizon_minutes'
        ]
    
    def parse_json_input(self, json_data):
        """
        Parse JSON input from frontend and convert to structured DataFrame.
        
        Args:
            json_data: JSON data from frontend API
            
        Returns:
            pandas.DataFrame: Structured data for feature building
        """
        # Extract current timestamp
        current_time = pd.to_datetime(json_data.get('timestamp', json_data.get('current_timestamp')))
        
        # Initialize data lists
        data = {
            'timestamp': [],
            'glucose_mgdl': [],
            'carbs': [],
            'bolus': [],
            'exercise_active': [],
            'stress': [],
            'is_sleeping': [],
            'hr': [],
            'steps': [],
            'smbg_value': [],
            'smbg_timestamp': []
        }
        
        # Process glucose readings
        glucose_readings = json_data.get('glucose_readings', json_data.get('recent_glucose', []))
        for reading in glucose_readings:
            data['timestamp'].append(pd.to_datetime(reading['timestamp']))
            data['glucose_mgdl'].append(reading['glucose_mgdl'])
            # Initialize other fields with defaults
            data['carbs'].append(0.0)
            data['bolus'].append(0.0)
            data['exercise_active'].append(0)
            data['stress'].append(0.0)
            data['is_sleeping'].append(0)
            data['hr'].append(np.nan)
            data['steps'].append(0.0)
            data['smbg_value'].append(np.nan)
            data['smbg_timestamp'].append(pd.NaT)
        
        # Process meals
        meals = json_data.get('meals', [])
        for meal in meals:
            meal_time = pd.to_datetime(meal['timestamp'])
            carbs = meal.get('carbs_grams', 0.0)
            bolus = meal.get('bolus_units', 0.0)
            
            # Find closest glucose reading time to add meal data
            if data['timestamp']:
                closest_idx = min(range(len(data['timestamp'])), 
                                key=lambda i: abs((data['timestamp'][i] - meal_time).total_seconds()))
                data['carbs'][closest_idx] = carbs
                data['bolus'][closest_idx] = bolus
        
        # Process activities
        activities = json_data.get('activities', [])
        for activity in activities:
            activity_time = pd.to_datetime(activity['timestamp'])
            exercise = activity.get('exercise_active', 0)
            hr = activity.get('heart_rate', np.nan)
            steps = activity.get('steps', 0.0)
            
            # Find closest glucose reading time to add activity data
            if data['timestamp']:
                closest_idx = min(range(len(data['timestamp'])), 
                                key=lambda i: abs((data['timestamp'][i] - activity_time).total_seconds()))
                data['exercise_active'][closest_idx] = exercise
                data['hr'][closest_idx] = hr
                data['steps'][closest_idx] = steps
        
        # Process vitals
        vitals = json_data.get('vitals', {})
        is_sleeping = vitals.get('is_sleeping', 0)
        stress_level = vitals.get('stress_level', 0.0)
        
        # Apply vitals to all timestamps
        for i in range(len(data['timestamp'])):
            data['is_sleeping'][i] = is_sleeping
            data['stress'][i] = stress_level
        
        # Process SMBG readings
        smbg_readings = json_data.get('smbg_readings', [])
        for smbg in smbg_readings:
            smbg_time = pd.to_datetime(smbg['timestamp'])
            smbg_value = smbg['smbg_value']
            
            # Find closest glucose reading time to add SMBG data
            if data['timestamp']:
                closest_idx = min(range(len(data['timestamp'])), 
                                key=lambda i: abs((data['timestamp'][i] - smbg_time).total_seconds()))
                data['smbg_value'][closest_idx] = smbg_value
                data['smbg_timestamp'][closest_idx] = smbg_time
        
        # Handle meal context (alternative format)
        meal_context = json_data.get('meal_context', {})
        if meal_context:
            last_meal_time = pd.to_datetime(meal_context.get('last_meal_time'))
            last_meal_carbs = meal_context.get('last_meal_carbs', 0.0)
            last_bolus_units = meal_context.get('last_bolus_units', 0.0)
            
            # Find closest glucose reading time to add meal context
            if data['timestamp']:
                closest_idx = min(range(len(data['timestamp'])), 
                                key=lambda i: abs((data['timestamp'][i] - last_meal_time).total_seconds()))
                data['carbs'][closest_idx] = last_meal_carbs
                data['bolus'][closest_idx] = last_bolus_units
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Sort by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        return df
    
    def build_features_from_json(self, json_data, horizon_minutes=30):
        """
        Build features directly from JSON input.
        
        Args:
            json_data: JSON data from frontend API
            horizon_minutes: Prediction horizon (30, 60, or 90 minutes)
            
        Returns:
            pandas.Series: Features in the exact order expected by the model
        """
        # Parse JSON to DataFrame
        df = self.parse_json_input(json_data)
        
        # Build features using the existing logic
        return self._build_features_from_df(df, horizon_minutes)
    
    def _build_features_from_df(self, df, horizon_minutes):
        """
        Build features from DataFrame (internal method).
        """
        if len(df) == 0:
            raise ValueError("No data provided")
        
        # Get the latest timestamp (current time)
        current_time = df['timestamp'].iloc[-1]
        
        # Create feature dictionary
        features = {}
        
        # 1. Glucose lag features
        lag_periods = [5, 10, 15, 20, 25, 30, 45, 60, 90, 120]
        for period in lag_periods:
            lag_time = current_time - timedelta(minutes=period)
            closest_idx = self._find_closest_timestamp(df, lag_time)
            features[f'glucose_lag_{period}m'] = df.loc[closest_idx, 'glucose_mgdl'] if closest_idx is not None else np.nan
        
        # 2. Glucose rolling statistics
        for period in [15, 30, 60]:
            period_start = current_time - timedelta(minutes=period)
            period_data = df[df['timestamp'] >= period_start]['glucose_mgdl']
            
            features[f'glucose_mean_{period}m'] = period_data.mean() if len(period_data) > 0 else np.nan
            features[f'glucose_std_{period}m'] = period_data.std() if len(period_data) > 1 else 0.0
        
        # 3. Glucose deltas
        delta_5m_idx = self._find_closest_timestamp(df, current_time - timedelta(minutes=5))
        delta_15m_idx = self._find_closest_timestamp(df, current_time - timedelta(minutes=15))
        
        current_glucose = df['glucose_mgdl'].iloc[-1]
        features['delta_5m'] = current_glucose - df.loc[delta_5m_idx, 'glucose_mgdl'] if delta_5m_idx is not None else 0.0
        features['delta_15m'] = current_glucose - df.loc[delta_15m_idx, 'glucose_mgdl'] if delta_15m_idx is not None else 0.0
        
        # 4. Carbs and bolus in last periods
        for period in [30, 60, 120]:
            period_start = current_time - timedelta(minutes=period)
            period_carbs = df[df['timestamp'] >= period_start]['carbs'].sum()
            period_bolus = df[df['timestamp'] >= period_start]['bolus'].sum()
            
            features[f'carbs_last_{period}m'] = period_carbs
            features[f'bolus_last_{period}m'] = period_bolus
        
        # 5. Exercise, stress, sleep status
        features['exercise_active'] = df['exercise_active'].iloc[-1] if 'exercise_active' in df.columns else 0
        features['stress_last_120m'] = df[df['timestamp'] >= current_time - timedelta(minutes=120)]['stress'].sum()
        features['is_sleeping'] = df['is_sleeping'].iloc[-1] if 'is_sleeping' in df.columns else 0
        
        # 6. Heart rate and steps statistics
        for period in [15, 30, 60]:
            period_start = current_time - timedelta(minutes=period)
            period_hr = df[df['timestamp'] >= period_start]['hr']
            period_steps = df[df['timestamp'] >= period_start]['steps']
            
            features[f'hr_mean_{period}m'] = period_hr.mean() if len(period_hr) > 0 else np.nan
            features[f'steps_sum_{period}m'] = period_steps.sum() if len(period_steps) > 0 else 0.0
        
        # 7. SMBG information
        smbg_data = df[df['smbg_timestamp'].notna()]
        if len(smbg_data) > 0:
            latest_smbg_idx = smbg_data['smbg_timestamp'].idxmax()
            features['last_smbg_value'] = df.loc[latest_smbg_idx, 'smbg_value']
            smbg_time = df.loc[latest_smbg_idx, 'smbg_timestamp']
            features['mins_since_smbg'] = (current_time - smbg_time).total_seconds() / 60
        else:
            features['last_smbg_value'] = np.nan
            features['mins_since_smbg'] = np.nan
        
        # 8. Time features
        features['hour'] = current_time.hour
        features['dayofweek'] = current_time.weekday()
        features['is_weekend'] = 1 if current_time.weekday() >= 5 else 0
        
        # 9. Horizon feature
        features['horizon_minutes'] = horizon_minutes
        
        # Create Series with features in the exact order expected by the model
        feature_series = pd.Series([features.get(col, np.nan) for col in self.feature_columns], 
                                 index=self.feature_columns)
        
        return feature_series
    
    def _find_closest_timestamp(self, df, target_time):
        """Find the index of the row with timestamp closest to target_time."""
        if len(df) == 0:
            return None
        
        time_diffs = abs(df['timestamp'] - target_time)
        closest_idx = time_diffs.idxmin()
        
        # Only return if within 10 minutes of target time
        if time_diffs[closest_idx] <= timedelta(minutes=10):
            return closest_idx
        else:
            return None
    
    def build_features_batch_from_json(self, json_data, horizons=[30, 60, 90]):
        """
        Build features for multiple prediction horizons from JSON input.
        
        Args:
            json_data: JSON data from frontend API
            horizons: List of prediction horizons in minutes
            
        Returns:
            pandas.DataFrame: Features for each horizon
        """
        all_features = []
        
        for horizon in horizons:
            features = self.build_features_from_json(json_data, horizon)
            features.name = f'horizon_{horizon}m'
            all_features.append(features)
        
        return pd.DataFrame(all_features)
    
    def get_feature_names(self):
        """Return the list of feature names in the correct order."""
        return self.feature_columns.copy()

# Example usage and testing
if __name__ == "__main__":
    # Test with sample JSON input
    sample_json = {
        "user_id": "U002",
        "timestamp": "2025-01-01T07:00:00-04:00",
        "glucose_readings": [
            {"timestamp": "2025-01-01T06:00:00-04:00", "glucose_mgdl": 125.3},
            {"timestamp": "2025-01-01T06:05:00-04:00", "glucose_mgdl": 128.7},
            {"timestamp": "2025-01-01T06:10:00-04:00", "glucose_mgdl": 132.1},
            {"timestamp": "2025-01-01T06:15:00-04:00", "glucose_mgdl": 135.5},
            {"timestamp": "2025-01-01T06:20:00-04:00", "glucose_mgdl": 138.2},
            {"timestamp": "2025-01-01T06:25:00-04:00", "glucose_mgdl": 140.8},
            {"timestamp": "2025-01-01T06:30:00-04:00", "glucose_mgdl": 143.1},
            {"timestamp": "2025-01-01T06:35:00-04:00", "glucose_mgdl": 145.3},
            {"timestamp": "2025-01-01T06:40:00-04:00", "glucose_mgdl": 147.6},
            {"timestamp": "2025-01-01T06:45:00-04:00", "glucose_mgdl": 149.8},
            {"timestamp": "2025-01-01T06:50:00-04:00", "glucose_mgdl": 151.2},
            {"timestamp": "2025-01-01T06:55:00-04:00", "glucose_mgdl": 152.5},
            {"timestamp": "2025-01-01T07:00:00-04:00", "glucose_mgdl": 153.8}
        ],
        "meals": [
            {
                "timestamp": "2025-01-01T06:30:00-04:00",
                "carbs_grams": 45,
                "bolus_units": 5.2
            }
        ],
        "activities": [
            {
                "timestamp": "2025-01-01T06:45:00-04:00",
                "exercise_active": 1,
                "heart_rate": 85,
                "steps": 120
            }
        ],
        "vitals": {
            "is_sleeping": 0,
            "stress_level": 2
        },
        "smbg_readings": [
            {
                "timestamp": "2025-01-01T06:00:00-04:00",
                "smbg_value": 127.0
            }
        ],
        "prediction_horizons": [30, 60, 90]
    }
    
    # Test the JSON feature builder
    builder = JSONCGMFeatureBuilder()
    
    print("Testing JSON feature builder...")
    print(f"Expected features: {len(builder.get_feature_names())}")
    
    # Test single horizon
    features_30m = builder.build_features_from_json(sample_json, horizon_minutes=30)
    print(f"Generated features for 30m: {len(features_30m)}")
    print(f"Features match expected: {list(features_30m.index) == builder.get_feature_names()}")
    
    # Test multiple horizons
    features_multi = builder.build_features_batch_from_json(sample_json, horizons=[30, 60, 90])
    print(f"Generated features for multiple horizons: {features_multi.shape}")
    
    print("\nSample features for 30m horizon:")
    print(features_30m.head(10))
    
    print("\nAll features:")
    for i, (feature, value) in enumerate(features_30m.items()):
        print(f"{i+1:2d}. {feature:<25} {value:>10.2f}")
