"""
Engine Health Monitoring - Synthetic Dataset Generator

This script generates synthetic engine sensor data for machine learning analysis.
The dataset includes various engine parameters and a binary health status indicator.

Features:
- Engine Temperature (°C)
- Oil Pressure (PSI)
- RPM (Revolutions Per Minute)
- Vibration Level (mm/s)
- Fuel Consumption (L/h)
- Engine Load (%)
- Coolant Temperature (°C)
- Exhaust Temperature (°C)
- Oil Temperature (°C)
- Air Intake Temperature (°C)

Target:
- Health Status: 0 (Healthy), 1 (Faulty)
"""

import numpy as np
import pandas as pd
from datetime import datetime
import os


def generate_healthy_engine_data(n_samples):
    """
    Generate data for healthy engine conditions.
    Healthy engines have normal operating parameters within expected ranges.
    """
    # Use consistent seed for reproducibility
    np.random.seed(42)
    
    data = {
        # Normal operating temperature range: 85-95°C
        'engine_temperature': np.random.normal(90, 3, n_samples),
        
        # Normal oil pressure: 25-65 PSI
        'oil_pressure': np.random.normal(45, 8, n_samples),
        
        # Normal RPM range: 1000-4000
        'rpm': np.random.normal(2500, 600, n_samples),
        
        # Low vibration for healthy engines: 2-8 mm/s
        'vibration_level': np.random.normal(5, 1.5, n_samples),
        
        # Normal fuel consumption: 5-15 L/h
        'fuel_consumption': np.random.normal(10, 2, n_samples),
        
        # Normal engine load: 20-70%
        'engine_load': np.random.normal(45, 12, n_samples),
        
        # Normal coolant temperature: 80-95°C
        'coolant_temperature': np.random.normal(87, 4, n_samples),
        
        # Normal exhaust temperature: 300-500°C
        'exhaust_temperature': np.random.normal(400, 40, n_samples),
        
        # Normal oil temperature: 90-110°C
        'oil_temperature': np.random.normal(100, 5, n_samples),
        
        # Normal air intake temperature: 20-40°C
        'air_intake_temperature': np.random.normal(30, 5, n_samples),
        
        # Health status: 0 (Healthy)
        'health_status': np.zeros(n_samples, dtype=int)
    }
    
    return pd.DataFrame(data)


def generate_faulty_engine_data(n_samples):
    """
    Generate data for faulty engine conditions.
    Faulty engines show abnormal parameters indicating potential issues.
    """
    # Use different seed than healthy data to ensure different distributions
    # while maintaining reproducibility
    np.random.seed(123)
    
    # Different types of faults
    fault_types = ['overheating', 'low_oil_pressure', 'high_vibration', 'abnormal_load']
    
    data_frames = []
    samples_per_fault = n_samples // len(fault_types)
    
    # Overheating fault
    overheating_data = {
        'engine_temperature': np.random.normal(110, 8, samples_per_fault),  # High temp
        'oil_pressure': np.random.normal(40, 10, samples_per_fault),
        'rpm': np.random.normal(2800, 700, samples_per_fault),
        'vibration_level': np.random.normal(8, 2, samples_per_fault),  # Elevated
        'fuel_consumption': np.random.normal(14, 3, samples_per_fault),  # Higher consumption
        'engine_load': np.random.normal(60, 15, samples_per_fault),
        'coolant_temperature': np.random.normal(105, 6, samples_per_fault),  # High
        'exhaust_temperature': np.random.normal(550, 50, samples_per_fault),  # High
        'oil_temperature': np.random.normal(125, 8, samples_per_fault),  # High
        'air_intake_temperature': np.random.normal(35, 6, samples_per_fault),
        'health_status': np.ones(samples_per_fault, dtype=int)
    }
    data_frames.append(pd.DataFrame(overheating_data))
    
    # Low oil pressure fault
    low_pressure_data = {
        'engine_temperature': np.random.normal(95, 6, samples_per_fault),
        'oil_pressure': np.random.normal(18, 5, samples_per_fault),  # Very low
        'rpm': np.random.normal(2400, 650, samples_per_fault),
        'vibration_level': np.random.normal(9, 2.5, samples_per_fault),  # High
        'fuel_consumption': np.random.normal(12, 3, samples_per_fault),
        'engine_load': np.random.normal(50, 15, samples_per_fault),
        'coolant_temperature': np.random.normal(90, 5, samples_per_fault),
        'exhaust_temperature': np.random.normal(420, 45, samples_per_fault),
        'oil_temperature': np.random.normal(115, 7, samples_per_fault),  # Elevated
        'air_intake_temperature': np.random.normal(32, 5, samples_per_fault),
        'health_status': np.ones(samples_per_fault, dtype=int)
    }
    data_frames.append(pd.DataFrame(low_pressure_data))
    
    # High vibration fault (mechanical issues)
    high_vibration_data = {
        'engine_temperature': np.random.normal(92, 5, samples_per_fault),
        'oil_pressure': np.random.normal(42, 9, samples_per_fault),
        'rpm': np.random.normal(2700, 750, samples_per_fault),
        'vibration_level': np.random.normal(15, 3, samples_per_fault),  # Very high
        'fuel_consumption': np.random.normal(13, 3, samples_per_fault),
        'engine_load': np.random.normal(55, 18, samples_per_fault),
        'coolant_temperature': np.random.normal(88, 5, samples_per_fault),
        'exhaust_temperature': np.random.normal(430, 50, samples_per_fault),
        'oil_temperature': np.random.normal(105, 6, samples_per_fault),
        'air_intake_temperature': np.random.normal(31, 5, samples_per_fault),
        'health_status': np.ones(samples_per_fault, dtype=int)
    }
    data_frames.append(pd.DataFrame(high_vibration_data))
    
    # Abnormal engine load (efficiency issues)
    abnormal_load_data = {
        'engine_temperature': np.random.normal(97, 7, samples_per_fault),
        'oil_pressure': np.random.normal(38, 9, samples_per_fault),
        'rpm': np.random.normal(3000, 800, samples_per_fault),
        'vibration_level': np.random.normal(7, 2, samples_per_fault),
        'fuel_consumption': np.random.normal(16, 3, samples_per_fault),  # High consumption
        'engine_load': np.random.normal(80, 12, samples_per_fault),  # Very high load
        'coolant_temperature': np.random.normal(98, 6, samples_per_fault),
        'exhaust_temperature': np.random.normal(520, 55, samples_per_fault),
        'oil_temperature': np.random.normal(118, 7, samples_per_fault),
        'air_intake_temperature': np.random.normal(33, 6, samples_per_fault),
        'health_status': np.ones(samples_per_fault, dtype=int)
    }
    data_frames.append(pd.DataFrame(abnormal_load_data))
    
    return pd.concat(data_frames, ignore_index=True)


def generate_engine_dataset(n_healthy=5000, n_faulty=5000, output_file='engine_sensor_data.csv'):
    """
    Generate complete engine sensor dataset with both healthy and faulty samples.
    
    Parameters:
    -----------
    n_healthy : int
        Number of healthy engine samples
    n_faulty : int
        Number of faulty engine samples
    output_file : str
        Name of the output CSV file
    
    Returns:
    --------
    pd.DataFrame
        Complete dataset with all samples
    """
    print(f"Generating {n_healthy} healthy engine samples...")
    healthy_data = generate_healthy_engine_data(n_healthy)
    
    print(f"Generating {n_faulty} faulty engine samples...")
    faulty_data = generate_faulty_engine_data(n_faulty)
    
    # Combine datasets
    complete_dataset = pd.concat([healthy_data, faulty_data], ignore_index=True)
    
    # Shuffle the dataset
    complete_dataset = complete_dataset.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Clip values to realistic ranges
    complete_dataset['engine_temperature'] = complete_dataset['engine_temperature'].clip(60, 130)
    complete_dataset['oil_pressure'] = complete_dataset['oil_pressure'].clip(10, 80)
    complete_dataset['rpm'] = complete_dataset['rpm'].clip(800, 5000)
    complete_dataset['vibration_level'] = complete_dataset['vibration_level'].clip(1, 25)
    complete_dataset['fuel_consumption'] = complete_dataset['fuel_consumption'].clip(3, 25)
    complete_dataset['engine_load'] = complete_dataset['engine_load'].clip(10, 100)
    complete_dataset['coolant_temperature'] = complete_dataset['coolant_temperature'].clip(60, 120)
    complete_dataset['exhaust_temperature'] = complete_dataset['exhaust_temperature'].clip(250, 650)
    complete_dataset['oil_temperature'] = complete_dataset['oil_temperature'].clip(70, 140)
    complete_dataset['air_intake_temperature'] = complete_dataset['air_intake_temperature'].clip(15, 50)
    
    # Round values for readability
    numeric_columns = complete_dataset.select_dtypes(include=[np.number]).columns
    for col in numeric_columns:
        if col != 'health_status':
            complete_dataset[col] = complete_dataset[col].round(2)
    
    # Save to CSV
    complete_dataset.to_csv(output_file, index=False)
    print(f"\nDataset generated successfully!")
    print(f"Saved to: {output_file}")
    print(f"\nDataset Summary:")
    print(f"Total samples: {len(complete_dataset)}")
    print(f"Healthy samples: {(complete_dataset['health_status'] == 0).sum()}")
    print(f"Faulty samples: {(complete_dataset['health_status'] == 1).sum()}")
    print(f"\nFeatures: {list(complete_dataset.columns[:-1])}")
    print(f"\nFirst few rows:")
    print(complete_dataset.head())
    print(f"\nDataset statistics:")
    print(complete_dataset.describe())
    
    return complete_dataset


if __name__ == "__main__":
    # Generate the dataset
    dataset = generate_engine_dataset(n_healthy=5000, n_faulty=5000)
    print("\n" + "="*80)
    print("Dataset generation complete! You can now use 'engine_sensor_data.csv' for ML analysis.")
    print("="*80)
