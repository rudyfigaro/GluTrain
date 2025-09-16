import pandas as pd
import numpy as np
from datetime import datetime, timedelta

class CGMFeatureBuilder:
    """
    Feature builder for CGM multi-horizon prediction model.
    Creates the exact same features used during model training.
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
        
    def build_features(self, df, horizon_minutes=30):
        """
        Build features for a single prediction point.
        
        Args:
            df: DataFrame with columns ['timestamp', 'glucose_mgdl', 'carbs', 'bolus', 
                                       'exercise_active', 'stress', 'is_sleeping', 
                                       'hr', 'steps', 'smbg_value', 'smbg_timestamp']
            horizon_minutes: Prediction horizon (30, 60, or 90 minutes)
        
        Returns:
            pandas.Series with features in the exact order expected by the model
        """
        # Ensure data is sorted by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Get the latest timestamp (current time)
        current_time = df['timestamp'].iloc[-1]
        
        # Create feature dictionary
        features = {}
        
        # 1. Glucose lag features (5, 10, 15, 20, 25, 30, 45, 60, 90, 120 minutes ago)
        lag_periods = [5, 10, 15, 20, 25, 30, 45, 60, 90, 120]
        for period in lag_periods:
            lag_time = current_time - timedelta(minutes=period)
            # Find the closest glucose reading to the lag time
            closest_idx = self._find_closest_timestamp(df, lag_time)
            features[f'glucose_lag_{period}m'] = df.loc[closest_idx, 'glucose_mgdl'] if closest_idx is not None else np.nan
        
        # 2. Glucose rolling statistics (15, 30, 60 minutes)
        for period in [15, 30, 60]:
            period_start = current_time - timedelta(minutes=period)
            period_data = df[df['timestamp'] >= period_start]['glucose_mgdl']
            
            features[f'glucose_mean_{period}m'] = period_data.mean() if len(period_data) > 0 else np.nan
            features[f'glucose_std_{period}m'] = period_data.std() if len(period_data) > 1 else 0.0
        
        # 3. Glucose deltas (5 and 15 minutes)
        delta_5m_idx = self._find_closest_timestamp(df, current_time - timedelta(minutes=5))
        delta_15m_idx = self._find_closest_timestamp(df, current_time - timedelta(minutes=15))
        
        current_glucose = df['glucose_mgdl'].iloc[-1]
        features['delta_5m'] = current_glucose - df.loc[delta_5m_idx, 'glucose_mgdl'] if delta_5m_idx is not None else 0.0
        features['delta_15m'] = current_glucose - df.loc[delta_15m_idx, 'glucose_mgdl'] if delta_15m_idx is not None else 0.0
        
        # 4. Carbs in last 30, 60, 120 minutes
        for period in [30, 60, 120]:
            period_start = current_time - timedelta(minutes=period)
            period_carbs = df[df['timestamp'] >= period_start]['carbs'].sum() if 'carbs' in df.columns else 0.0
            features[f'carbs_last_{period}m'] = period_carbs
        
        # 5. Bolus in last 30, 60, 120 minutes
        for period in [30, 60, 120]:
            period_start = current_time - timedelta(minutes=period)
            period_bolus = df[df['timestamp'] >= period_start]['bolus'].sum() if 'bolus' in df.columns else 0.0
            features[f'bolus_last_{period}m'] = period_bolus
        
        # 6. Exercise, stress, sleep status
        features['exercise_active'] = df['exercise_active'].iloc[-1] if 'exercise_active' in df.columns else 0
        features['stress_last_120m'] = df[df['timestamp'] >= current_time - timedelta(minutes=120)]['stress'].sum() if 'stress' in df.columns else 0.0
        features['is_sleeping'] = df['is_sleeping'].iloc[-1] if 'is_sleeping' in df.columns else 0
        
        # 7. Heart rate statistics (15, 30, 60 minutes)
        for period in [15, 30, 60]:
            period_start = current_time - timedelta(minutes=period)
            period_hr = df[df['timestamp'] >= period_start]['hr'] if 'hr' in df.columns else pd.Series([np.nan])
            features[f'hr_mean_{period}m'] = period_hr.mean() if len(period_hr) > 0 else np.nan
        
        # 8. Steps statistics (15, 30, 60 minutes)
        for period in [15, 30, 60]:
            period_start = current_time - timedelta(minutes=period)
            period_steps = df[df['timestamp'] >= period_start]['steps'].sum() if 'steps' in df.columns else 0.0
            features[f'steps_sum_{period}m'] = period_steps
        
        # 9. SMBG (fingerstick) information
        if 'smbg_value' in df.columns and 'smbg_timestamp' in df.columns:
            # Find the most recent SMBG reading
            smbg_data = df[df['smbg_timestamp'].notna()]
            if len(smbg_data) > 0:
                latest_smbg_idx = smbg_data['smbg_timestamp'].idxmax()
                features['last_smbg_value'] = df.loc[latest_smbg_idx, 'smbg_value']
                smbg_time = df.loc[latest_smbg_idx, 'smbg_timestamp']
                features['mins_since_smbg'] = (current_time - smbg_time).total_seconds() / 60
            else:
                features['last_smbg_value'] = np.nan
                features['mins_since_smbg'] = np.nan
        else:
            features['last_smbg_value'] = np.nan
            features['mins_since_smbg'] = np.nan
        
        # 10. Time features
        features['hour'] = current_time.hour
        features['dayofweek'] = current_time.weekday()  # 0=Monday, 6=Sunday
        features['is_weekend'] = 1 if current_time.weekday() >= 5 else 0
        
        # 11. Horizon feature (this is the key difference for multi-horizon prediction)
        features['horizon_minutes'] = horizon_minutes
        
        # Create Series with features in the exact order expected by the model
        feature_series = pd.Series([features.get(col, np.nan) for col in self.feature_columns], 
                                 index=self.feature_columns)
        
        return feature_series
    
    def _find_closest_timestamp(self, df, target_time):
        """
        Find the index of the row with timestamp closest to target_time.
        """
        if len(df) == 0:
            return None
        
        time_diffs = abs(df['timestamp'] - target_time)
        closest_idx = time_diffs.idxmin()
        
        # Only return if within 10 minutes of target time
        if time_diffs[closest_idx] <= timedelta(minutes=10):
            return closest_idx
        else:
            return None
    
    def build_features_batch(self, df, horizons=[30, 60, 90]):
        """
        Build features for multiple prediction horizons.
        
        Args:
            df: DataFrame with sensor data
            horizons: List of prediction horizons in minutes
        
        Returns:
            DataFrame with features for each horizon
        """
        all_features = []
        
        for horizon in horizons:
            features = self.build_features(df, horizon)
            features.name = f'horizon_{horizon}m'
            all_features.append(features)
        
        return pd.DataFrame(all_features)
    
    def get_feature_names(self):
        """Return the list of feature names in the correct order."""
        return self.feature_columns.copy()

# Example usage and testing
if __name__ == "__main__":
    # Create sample data for testing
    sample_data = {
        'timestamp': pd.date_range('2025-01-01 07:00:00', periods=100, freq='5min'),
        'glucose_mgdl': np.random.normal(130, 20, 100),
        'carbs': np.random.poisson(5, 100),
        'bolus': np.random.poisson(2, 100),
        'exercise_active': np.random.choice([0, 1], 100, p=[0.9, 0.1]),
        'stress': np.random.poisson(1, 100),
        'is_sleeping': np.random.choice([0, 1], 100, p=[0.8, 0.2]),
        'hr': np.random.normal(80, 15, 100),
        'steps': np.random.poisson(10, 100),
        'smbg_value': np.random.normal(130, 15, 100),
        'smbg_timestamp': pd.date_range('2025-01-01 07:00:00', periods=100, freq='30min')
    }
    
    df = pd.DataFrame(sample_data)
    
    # Test the feature builder
    builder = CGMFeatureBuilder()
    
    print("Testing feature builder...")
    print(f"Expected features: {len(builder.get_feature_names())}")
    
    # Test single horizon
    features_30m = builder.build_features(df, horizon_minutes=30)
    print(f"Generated features for 30m: {len(features_30m)}")
    print(f"Features match expected: {list(features_30m.index) == builder.get_feature_names()}")
    
    # Test multiple horizons
    features_multi = builder.build_features_batch(df, horizons=[30, 60, 90])
    print(f"Generated features for multiple horizons: {features_multi.shape}")
    
    print("\nSample features for 30m horizon:")
    print(features_30m.head(10))

