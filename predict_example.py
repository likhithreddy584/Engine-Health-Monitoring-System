"""
Example: Using the Trained Model for Predictions

This script demonstrates how to use the saved engine health monitoring model
to make predictions on new engine sensor data.
"""

import numpy as np
import pandas as pd
import joblib


def predict_engine_health(sensor_data):
    """
    Predict engine health status using the trained model.
    
    Parameters:
    -----------
    sensor_data : dict or pd.DataFrame
        Engine sensor readings with the following keys:
        - engine_temperature
        - oil_pressure
        - rpm
        - vibration_level
        - fuel_consumption
        - engine_load
        - coolant_temperature
        - exhaust_temperature
        - oil_temperature
        - air_intake_temperature
    
    Returns:
    --------
    dict
        Prediction results including status and probability
    """
    try:
        # Load the saved model and scaler
        model = joblib.load('best_engine_health_model.pkl')
        scaler = joblib.load('feature_scaler.pkl')
        
        # Convert to DataFrame if dict
        if isinstance(sensor_data, dict):
            df = pd.DataFrame([sensor_data])
        else:
            df = sensor_data
        
        # Ensure correct column order
        feature_names = [
            'engine_temperature', 'oil_pressure', 'rpm', 'vibration_level',
            'fuel_consumption', 'engine_load', 'coolant_temperature',
            'exhaust_temperature', 'oil_temperature', 'air_intake_temperature'
        ]
        df = df[feature_names]
        
        # Scale features
        scaled_data = scaler.transform(df)
        
        # Make prediction
        prediction = model.predict(scaled_data)[0]
        probability = model.predict_proba(scaled_data)[0]
        
        result = {
            'health_status': int(prediction),
            'status_text': 'Faulty' if prediction == 1 else 'Healthy',
            'healthy_probability': float(probability[0]),
            'faulty_probability': float(probability[1]),
            'confidence': float(max(probability))
        }
        
        return result
        
    except FileNotFoundError:
        print("Error: Model files not found. Please run the Jupyter notebook first to train and save the model.")
        return None
    except Exception as e:
        print(f"Error making prediction: {str(e)}")
        return None


# Example usage
if __name__ == "__main__":
    print("="*80)
    print("Engine Health Monitoring - Prediction Example")
    print("="*80)
    
    # Example 1: Healthy engine
    print("\n1. Testing with HEALTHY engine parameters:")
    healthy_engine = {
        'engine_temperature': 90.0,
        'oil_pressure': 45.0,
        'rpm': 2500.0,
        'vibration_level': 5.0,
        'fuel_consumption': 10.0,
        'engine_load': 45.0,
        'coolant_temperature': 87.0,
        'exhaust_temperature': 400.0,
        'oil_temperature': 100.0,
        'air_intake_temperature': 30.0
    }
    
    result = predict_engine_health(healthy_engine)
    if result:
        print(f"   Status: {result['status_text']}")
        print(f"   Healthy Probability: {result['healthy_probability']:.2%}")
        print(f"   Faulty Probability: {result['faulty_probability']:.2%}")
        print(f"   Confidence: {result['confidence']:.2%}")
    
    # Example 2: Faulty engine (overheating)
    print("\n2. Testing with FAULTY engine parameters (overheating):")
    faulty_engine = {
        'engine_temperature': 115.0,  # High temperature
        'oil_pressure': 40.0,
        'rpm': 2800.0,
        'vibration_level': 12.0,  # High vibration
        'fuel_consumption': 15.0,  # High consumption
        'engine_load': 65.0,
        'coolant_temperature': 105.0,  # High coolant temp
        'exhaust_temperature': 550.0,  # High exhaust temp
        'oil_temperature': 125.0,  # High oil temp
        'air_intake_temperature': 35.0
    }
    
    result = predict_engine_health(faulty_engine)
    if result:
        print(f"   Status: {result['status_text']}")
        print(f"   Healthy Probability: {result['healthy_probability']:.2%}")
        print(f"   Faulty Probability: {result['faulty_probability']:.2%}")
        print(f"   Confidence: {result['confidence']:.2%}")
    
    # Example 3: Faulty engine (low oil pressure)
    print("\n3. Testing with FAULTY engine parameters (low oil pressure):")
    low_pressure_engine = {
        'engine_temperature': 95.0,
        'oil_pressure': 15.0,  # Very low pressure
        'rpm': 2400.0,
        'vibration_level': 10.0,  # High vibration
        'fuel_consumption': 12.0,
        'engine_load': 50.0,
        'coolant_temperature': 90.0,
        'exhaust_temperature': 420.0,
        'oil_temperature': 115.0,
        'air_intake_temperature': 32.0
    }
    
    result = predict_engine_health(low_pressure_engine)
    if result:
        print(f"   Status: {result['status_text']}")
        print(f"   Healthy Probability: {result['healthy_probability']:.2%}")
        print(f"   Faulty Probability: {result['faulty_probability']:.2%}")
        print(f"   Confidence: {result['confidence']:.2%}")
    
    print("\n" + "="*80)
    print("Prediction examples complete!")
    print("="*80)
    print("\nNote: To use this script, first run the Jupyter notebook to train")
    print("      and save the model (best_engine_health_model.pkl and feature_scaler.pkl)")
