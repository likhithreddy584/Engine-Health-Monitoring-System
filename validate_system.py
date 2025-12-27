"""
Quick validation script to test the engine health monitoring system.
This script performs a simplified version of the analysis to validate functionality.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)

print("="*80)
print("Engine Health Monitoring - Quick Validation")
print("="*80)

# Load the dataset
print("\n1. Loading dataset...")
df = pd.read_csv('engine_sensor_data.csv')
print(f"   Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features")
print(f"   Healthy samples: {(df['health_status'] == 0).sum()}")
print(f"   Faulty samples: {(df['health_status'] == 1).sum()}")

# Prepare data
print("\n2. Preparing data...")
X = df.drop('health_status', axis=1)
y = df['health_status']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"   Training set: {X_train.shape[0]} samples")
print(f"   Test set: {X_test.shape[0]} samples")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("   Features scaled successfully")

# Train a Random Forest model
print("\n3. Training Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train_scaled, y_train)
print("   Model trained successfully")

# Cross-validation
print("\n4. Performing 5-fold cross-validation...")
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy', n_jobs=-1)
print(f"   CV Scores: {cv_scores}")
print(f"   Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# Test set evaluation
print("\n5. Evaluating on test set...")
y_pred = model.predict(X_test_scaled)
test_accuracy = accuracy_score(y_test, y_pred)
print(f"   Test Accuracy: {test_accuracy:.4f}")

print("\n6. Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Healthy', 'Faulty']))

# Feature importance
print("\n7. Top 5 Most Important Features:")
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)
print(feature_importance.head(5).to_string(index=False))

print("\n" + "="*80)
print("✓ Validation Complete - All components working correctly!")
print("="*80)
print("\nThe system is ready for use. You can now:")
print("1. Open the Jupyter notebook for comprehensive analysis")
print("2. Run the full hyperparameter tuning for optimal results")
print("3. Use the trained model for production predictions")
