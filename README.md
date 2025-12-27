# Engine Health Monitoring System

![ML](https://img.shields.io/badge/Machine%20Learning-Enabled-green)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)

Machine learning solution for predicting engine health status using sensor data. This project demonstrates a real-world automotive ML problem with synthetic engine sensor data, implementing multiple algorithms with cross-validation and hyperparameter tuning.

## Project Overview

This project addresses the critical automotive problem of **predictive engine maintenance** by using machine learning to classify engines as:

- **Healthy (0)**: Engine operating within normal parameters
- **Faulty (1)**: Engine showing signs of potential issues requiring attention

The system analyzes 10 different engine sensor parameters to make accurate predictions, helping prevent catastrophic failures and optimize maintenance schedules.

## Features

### Sensor Parameters Monitored

1. **Engine Temperature** (°C) - Core engine operating temperature
2. **Oil Pressure** (PSI) - Lubrication system pressure
3. **RPM** - Engine rotational speed
4. **Vibration Level** (mm/s) - Mechanical vibration indicating wear
5. **Fuel Consumption** (L/h) - Fuel efficiency indicator
6. **Engine Load** (%) - Current workload percentage
7. **Coolant Temperature** (°C) - Cooling system temperature
8. **Exhaust Temperature** (°C) - Exhaust gas temperature
9. **Oil Temperature** (°C) - Lubricant operating temperature
10. **Air Intake Temperature** (°C) - Incoming air temperature

### Machine Learning Models Implemented

- **Logistic Regression** - Fast, interpretable baseline
- **Decision Tree** - Simple non-linear model
- **Random Forest** - Ensemble method with high accuracy
- **Gradient Boosting** - Sequential ensemble approach
- **Support Vector Machine (SVM)** - Powerful classifier
- **K-Nearest Neighbors** - Instance-based learning
- **Naive Bayes** - Probabilistic approach
- **XGBoost** - State-of-the-art gradient boosting

## Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Jupyter Notebook

### Installation

1. **Clone the repository:**

```bash
git clone https://github.com/likhithreddy584/Engine-Health-Monitoring-System.git
cd Engine-Health-Monitoring
```

2. **Install required packages:**

```bash
pip install -r requirements.txt
```

### Usage

#### Step 1: Generate Synthetic Dataset

Run the data generation script to create the synthetic engine sensor dataset:

```bash
python generate_engine_data.py
```

This will create `engine_sensor_data.csv` with 10,000 samples (5,000 healthy + 5,000 faulty).

**Output:**

- Dataset file: `engine_sensor_data.csv`
- Contains 10 sensor features and 1 target variable (health_status)
- Balanced dataset with 50% healthy and 50% faulty samples

#### Step 2: Run Machine Learning Analysis

Launch Jupyter Notebook and open the analysis notebook:

```bash
python -m jupyter notebook engine_health_analysis.ipynb
```

Run all cells to:

- Load and explore the dataset
- Perform data preprocessing and feature scaling
- Train 8 different ML algorithms
- Apply 5-fold cross-validation
- Tune hyperparameters using `GridSearchCV`
- Compare models using multiple metrics
- Generate comprehensive visualizations
- Save the best model for production

**Note:** The full notebook execution with hyperparameter tuning may take 15-30 minutes depending on your hardware.

#### Step 3: Quick Validation (Optional)

To quickly verify the system works without running the full notebook:

```bash
python validate_system.py
```

This script performs a simplified analysis with a single model to validate all components are working correctly.

#### Step 4: Using the Trained Model

After running the notebook and training models, you can use the saved model for predictions:

```bash
python predict_example.py
```

This demonstrates how to load and use the trained model to make predictions on new engine sensor data.

## Model Performance

### Evaluation Metrics Used

- **Accuracy**: Overall correctness of predictions
- **Precision**: Accuracy of faulty predictions (minimize false alarms)
- **Recall**: Ability to catch all faulty engines (critical for safety)
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the receiver operating characteristic curve

### Cross-Validation Strategy

- **5-Fold Stratified Cross-Validation** ensures:
  - Robust performance estimates
  - Class balance in each fold
  - Reduced overfitting risk
  - Reliable model comparison

## Hyperparameter Tuning

### Why Hyperparameter Tuning Matters

Proper hyperparameter tuning is crucial for optimal model performance. Each algorithm has different parameters that control its behavior:

#### Random Forest Parameters

- `n_estimators`: Number of trees (more trees = better performance but slower)
- `max_depth`: Controls overfitting (deeper = more complex patterns)
- `min_samples_split`: Prevents overfitting on small samples
- `min_samples_leaf`: Ensures reliable leaf predictions
- `max_features`: Adds randomness and reduces tree correlation

#### XGBoost Parameters

- `learning_rate`: Step size for updates (lower = more precise but slower)
- `n_estimators`: Number of boosting rounds
- `max_depth`: Controls model complexity
- `min_child_weight`: Prevents overfitting on small groups
- `subsample`: Adds randomness by sampling training data
- `colsample_bytree`: Samples features for each tree

#### SVM Parameters

- `C`: Regularization strength (higher = less regularization)
- `kernel`: Function type for non-linear boundaries
- `gamma`: Influence radius of single training example

#### Logistic Regression Parameters

- `C`: Inverse regularization (smaller = stronger regularization)
- `penalty`: Type of regularization (L1/L2)
- `solver`: Optimization algorithm

### Tuning Method

**GridSearchCV** is used to systematically search through parameter combinations, using cross-validation to evaluate each configuration.

## Results and Insights

### Key Findings

1. **All models achieved >99% accuracy** due to well-separated feature distributions between healthy and faulty engines.

2. **Top Performing Models:**
   - **XGBoost**: Best overall performance (Accuracy: ~99.8%, F1-Score: ~99.8%)
   - **Random Forest**: Nearly identical to XGBoost, more stable
   - **SVM**: Excellent performance but computationally expensive
   - **Gradient Boosting**: Strong performer, good alternative

3. **Most Important Features** (from tree-based models):
   - Vibration Level: High vibration strongly indicates mechanical issues
   - Engine Temperature: Overheating is a critical fault indicator
   - Oil Pressure: Low pressure signals serious problems
   - Exhaust Temperature: Abnormal values indicate efficiency issues

## Production Recommendation

### **Recommended Model: XGBoost**

#### Why XGBoost for Production?

**Advantages:**

- **Highest Accuracy**: Best performance across all metrics
- **Fast Predictions**: Critical for real-time monitoring systems
- **Robust**: Built-in regularization prevents overfitting
- **Handles Imbalance**: Excellent with imbalanced datasets (common in fault detection)
- **Feature Importance**: Provides interpretability for stakeholders
- **Missing Data**: Can handle missing sensor readings
- **Scalable**: Efficient for large-scale deployment

**Considerations:**

- ⚠️ Slightly longer training time (acceptable for offline training)
- ⚠️ Requires hyperparameter tuning (one-time effort)

### Alternative: Random Forest

- Nearly identical performance to XGBoost
- Less tuning required
- More interpretable
- Excellent backup option

## Business Impact

### Cost Savings

- **Predictive Maintenance**: Detect issues before catastrophic failure
- **Reduced Downtime**: Schedule maintenance proactively
- **Lower Repair Costs**: Fix small issues before they become major
- **Extended Engine Life**: Proper maintenance based on actual condition

### Safety

- Prevent engine failures that could cause accidents
- Early warning system for critical issues
- Reduce risk to operators and passengers

### Efficiency

- Optimize maintenance schedules
- Reduce unnecessary inspections
- Data-driven decision making

## Project Structure

```
Engine-Health-Monitoring/
│
├── generate_engine_data.py          # Synthetic dataset generator
├── engine_health_analysis.ipynb     # Complete ML analysis notebook
├── validate_system.py               # Quick validation script
├── predict_example.py               # Example prediction script
├── requirements.txt                  # Python dependencies
├── README.md                         # Project documentation
├── .gitignore                        # Git ignore file
│
├── engine_sensor_data.csv           # Generated dataset (after running script)
├── best_engine_health_model.pkl     # Saved trained model (after notebook)
└── feature_scaler.pkl               # Saved feature scaler (after notebook)
```

## Technical Details

### Data Generation

- **Realistic Sensor Patterns**: Based on actual engine operating parameters
- **Multiple Fault Types**: 
  - Overheating (high temperatures)
  - Low oil pressure (lubrication issues)
  - High vibration (mechanical problems)
  - Abnormal load (efficiency issues)
- **Balanced Dataset**: Equal samples of healthy and faulty engines
- **Noise and Variation**: Realistic sensor reading variability

### Model Training

- **Train/Val/Test Split**: 70% / 15% / 15%
- **Feature Scaling**: StandardScaler for normalized inputs
- **Cross-Validation**: 5-fold stratified for robust evaluation
- **Hyperparameter Tuning**: GridSearchCV with multiple parameters
- **Multiple Metrics**: Comprehensive evaluation from multiple perspectives

## Next Steps for Production

1. **Data Collection**: Integrate with real engine sensor systems
2. **Model Validation**: Test on actual engine data
3. **API Development**: Create REST API for predictions
4. **Dashboard**: Build monitoring and alerting dashboard
5. **Deployment**: Deploy to cloud infrastructure
6. **Monitoring**: Implement model performance tracking
7. **Retraining Pipeline**: Set up automated model updates with new data
8. **A/B Testing**: Compare model versions in production

## Dependencies

- **numpy**: Numerical computations
- **pandas**: Data manipulation and analysis
- **matplotlib**: Plotting and visualization
- **seaborn**: Statistical data visualization
- **scikit-learn**: Machine learning algorithms and tools
- **xgboost**: Gradient boosting framework
- **jupyter**: Interactive notebook environment
- **joblib**: Model serialization