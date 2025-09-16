from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import xgboost as xgb
from json_feature_builder import JSONCGMFeatureBuilder
import traceback

app = Flask(__name__)

# Initialize the feature builder and model
feature_builder = JSONCGMFeatureBuilder()
model = None

def load_model():
    """Load the trained XGBoost model."""
    global model
    try:
        model = xgb.XGBRegressor()
        model.load_model("cgm_single_model_all_horizons.json")
        print("Model loaded successfully")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "service": "CGM Multi-Horizon Prediction API"
    })

@app.route('/predict', methods=['POST'])
def predict_glucose():
    """
    Main prediction endpoint that accepts JSON input from frontend.
    """
    try:
        # Get JSON data from request
        json_data = request.get_json()
        
        if not json_data:
            return jsonify({
                "success": False,
                "error": "No JSON data provided"
            }), 400
        
        # Extract prediction horizons
        horizons = json_data.get('prediction_horizons', [30, 60, 90])
        
        # Validate horizons
        valid_horizons = [h for h in horizons if h in [30, 60, 90]]
        if not valid_horizons:
            return jsonify({
                "success": False,
                "error": "Invalid prediction horizons. Must be 30, 60, or 90 minutes."
            }), 400
        
        # Build features for each horizon
        predictions = {}
        confidence_scores = {}
        
        for horizon in valid_horizons:
            try:
                # Build features from JSON
                features = feature_builder.build_features_from_json(json_data, horizon)
                features_array = features.values.reshape(1, -1)
                
                # Make prediction
                pred = model.predict(features_array)[0]
                predictions[f'{horizon}min'] = round(pred, 1)
                
                # Calculate confidence (simplified approach)
                # In production, you might want more sophisticated uncertainty quantification
                base_confidence = 0.85
                
                # Adjust confidence based on data quality
                glucose_readings = json_data.get('glucose_readings', [])
                has_meals = 'meals' in json_data and len(json_data['meals']) > 0
                has_activities = 'activities' in json_data and len(json_data['activities']) > 0
                
                if len(glucose_readings) < 10:
                    base_confidence -= 0.1
                if not has_meals:
                    base_confidence -= 0.05
                if not has_activities:
                    base_confidence -= 0.05
                
                confidence_scores[f'{horizon}min'] = max(0.5, base_confidence)
                
            except Exception as e:
                return jsonify({
                    "success": False,
                    "error": f"Error processing {horizon}min prediction: {str(e)}"
                }), 500
        
        # Calculate data quality score
        data_quality_score = calculate_data_quality(json_data)
        
        # Generate recommendations
        recommendations = generate_recommendations(json_data)
        
        # Prepare response
        response = {
            "success": True,
            "user_id": json_data.get('user_id', 'unknown'),
            "timestamp": json_data.get('timestamp', json_data.get('current_timestamp')),
            "predictions": predictions,
            "confidence_scores": confidence_scores,
            "data_quality": {
                "score": data_quality_score,
                "recommendations": recommendations
            },
            "model_info": {
                "version": "1.0",
                "horizons_available": [30, 60, 90],
                "horizons_predicted": valid_horizons
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Internal server error: {str(e)}",
            "traceback": traceback.format_exc()
        }), 500

def calculate_data_quality(json_data):
    """
    Calculate data quality score based on available features.
    """
    score = 0.0
    max_score = 10.0
    
    # Glucose data (required)
    glucose_readings = json_data.get('glucose_readings', [])
    if len(glucose_readings) >= 20:
        score += 3.0
    elif len(glucose_readings) >= 10:
        score += 2.0
    elif len(glucose_readings) >= 5:
        score += 1.0
    
    # Meal data
    if 'meals' in json_data and len(json_data['meals']) > 0:
        score += 2.0
    
    # Activity data
    if 'activities' in json_data and len(json_data['activities']) > 0:
        score += 1.5
    
    # Vitals data
    if 'vitals' in json_data:
        score += 1.0
    
    # SMBG data
    if 'smbg_readings' in json_data and len(json_data['smbg_readings']) > 0:
        score += 1.0
    
    # Meal context (alternative format)
    if 'meal_context' in json_data:
        score += 1.5
    
    return min(1.0, score / max_score)

def generate_recommendations(json_data):
    """
    Generate recommendations based on missing data.
    """
    recommendations = []
    
    glucose_readings = json_data.get('glucose_readings', [])
    if len(glucose_readings) < 20:
        recommendations.append("Add more historical glucose readings (20+ recommended) for better accuracy")
    
    if 'meals' not in json_data or len(json_data.get('meals', [])) == 0:
        if 'meal_context' not in json_data:
            recommendations.append("Add meal data (carbs and bolus) for better meal response prediction")
    
    if 'activities' not in json_data or len(json_data.get('activities', [])) == 0:
        recommendations.append("Add activity data (exercise, heart rate, steps) for better activity response prediction")
    
    if 'vitals' not in json_data:
        recommendations.append("Add vital signs (sleep status, stress level) for better overall prediction")
    
    if 'smbg_readings' not in json_data or len(json_data.get('smbg_readings', [])) == 0:
        recommendations.append("Add fingerstick (SMBG) readings for calibration and validation")
    
    if not recommendations:
        recommendations.append("Data quality is excellent! All recommended features are available.")
    
    return recommendations

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """
    Batch prediction endpoint for multiple users.
    """
    try:
        json_data = request.get_json()
        
        if not json_data or 'predictions' not in json_data:
            return jsonify({
                "success": False,
                "error": "No batch data provided. Expected format: {'predictions': [...]}"
            }), 400
        
        batch_predictions = json_data['predictions']
        results = []
        
        for user_data in batch_predictions:
            try:
                # Use the same prediction logic as single prediction
                horizons = user_data.get('prediction_horizons', [30, 60, 90])
                valid_horizons = [h for h in horizons if h in [30, 60, 90]]
                
                predictions = {}
                for horizon in valid_horizons:
                    features = feature_builder.build_features_from_json(user_data, horizon)
                    features_array = features.values.reshape(1, -1)
                    pred = model.predict(features_array)[0]
                    predictions[f'{horizon}min'] = round(pred, 1)
                
                results.append({
                    "user_id": user_data.get('user_id', 'unknown'),
                    "timestamp": user_data.get('timestamp'),
                    "predictions": predictions,
                    "success": True
                })
                
            except Exception as e:
                results.append({
                    "user_id": user_data.get('user_id', 'unknown'),
                    "success": False,
                    "error": str(e)
                })
        
        return jsonify({
            "success": True,
            "batch_results": results,
            "total_processed": len(results)
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Batch processing error: {str(e)}"
        }), 500

@app.route('/features', methods=['POST'])
def get_features():
    """
    Endpoint to get the features that would be generated from JSON input.
    Useful for debugging and understanding what the model sees.
    """
    try:
        json_data = request.get_json()
        horizon = json_data.get('horizon_minutes', 30)
        
        features = feature_builder.build_features_from_json(json_data, horizon)
        
        return jsonify({
            "success": True,
            "horizon_minutes": horizon,
            "features": features.to_dict(),
            "feature_names": list(features.index)
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

if __name__ == '__main__':
    # Load model on startup
    if load_model():
        print("Starting CGM Prediction API...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model. Exiting.")
