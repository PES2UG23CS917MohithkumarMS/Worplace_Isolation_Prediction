# Workplace Social Isolation Prediction using XGBoost

A machine learning project that predicts workplace social isolation ratings using XGBoost classifier with SMOTE balancing and SHAP explainability.

## 📋 Overview

This project analyzes workplace data to predict social isolation ratings (1-5 scale) using various employee and workplace features. The project implements multiple machine learning algorithms and employs advanced techniques like feature selection, hyperparameter tuning, and SHAP (SHapley Additive exPlanations) values for model interpretability.

## 🎯 Features

- **Data Preprocessing**: Handles missing values, outliers, and feature scaling
- **Feature Engineering**: Correlation analysis and SelectKBest feature selection
- **Class Imbalance Handling**: SMOTE (Synthetic Minority Over-sampling Technique)
- **Multiple ML Models**: 
  - XGBoost (Gradient Boosting)
  - Random Forest (RF)
  - Support Vector Machine (SVM)
  - K-Nearest Neighbors (KNN)
  - Gradient Boosting Decision Trees (GBDT)
- **Hyperparameter Tuning**: RandomizedSearchCV for optimal parameters across all models
- **Model Comparison**: Performance benchmarking across different algorithms
- **Model Explainability**: SHAP values for feature importance and prediction interpretation
- **Comprehensive Evaluation**: ROC curves, confusion matrix, and classification reports

## 📊 Dataset

The project uses `realistic_synthetic_workplace_isolation (1).csv` containing workplace features and social isolation ratings (target variable).

**Target Variable**: `social_isolation_rating` (1-5 scale, adjusted to 0-4 for XGBoost)

## 🛠️ Installation

### Prerequisites

```bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn shap joblib
```

### Required Libraries

- `pandas` - Data manipulation and analysis
- `numpy` - Numerical operations
- `scikit-learn` - Machine learning tools (KNN, SVM, RF, GBDT)
- `xgboost` - Gradient boosting framework
- `imbalanced-learn` - SMOTE for class balancing
- `matplotlib` & `seaborn` - Data visualization
- `shap` - Model explainability
- `joblib` - Model persistence

## 🚀 Usage

### 1. Data Preprocessing

```python
# Load data
df = pd.read_csv("realistic_synthetic_workplace_isolation (1).csv")

# Handle missing values, outliers, and encoding
# Apply StandardScaler for feature normalization
```

### 2. Feature Selection

The project implements two feature selection approaches:

- **Correlation Analysis**: Identifies features correlated with the target
- **SelectKBest**: Selects top 15 features using f_regression scoring

### 3. Model Training

The project trains and compares multiple machine learning models:

#### XGBoost Classifier
```python
from xgboost import XGBClassifier

xgb_clf = XGBClassifier(
    n_estimators=400,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    objective='multi:softmax',
    num_class=5,
    random_state=42
)
xgb_clf.fit(X_train, y_train)
```

#### Random Forest Classifier
```python
from sklearn.ensemble import RandomForestClassifier

rf_clf = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)
rf_clf.fit(X_train, y_train)
```

#### Gradient Boosting Classifier (GBDT)
```python
from sklearn.ensemble import GradientBoostingClassifier

gb_clf = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=5,
    subsample=0.8,
    random_state=42
)
gb_clf.fit(X_train, y_train)
```

#### Support Vector Machine (SVM)
```python
from sklearn.svm import SVC

svm_clf = SVC(
    kernel='rbf',
    C=10,
    gamma='scale',
    probability=True,
    random_state=42
)
svm_clf.fit(X_train, y_train)
```

#### K-Nearest Neighbors (KNN)
```python
from sklearn.neighbors import KNeighborsClassifier

knn_clf = KNeighborsClassifier(
    n_neighbors=7,
    weights='distance',
    metric='euclidean'
)
knn_clf.fit(X_train, y_train)
```

### 4. Hyperparameter Tuning

Each model undergoes hyperparameter optimization using RandomizedSearchCV:

#### XGBoost
```python
xgb_param_grid = {
    'n_estimators': [200, 400, 600],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [4, 6, 8],
    'subsample': [0.7, 0.8, 1.0],
    'colsample_bytree': [0.7, 0.8, 1.0],
    'gamma': [0, 0.1, 0.3],
}
```

#### Random Forest
```python
rf_param_grid = {
    'n_estimators': [100, 200, 300, 500],
    'max_depth': [10, 15, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}
```

#### Gradient Boosting (GBDT)
```python
gb_param_grid = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'max_depth': [3, 5, 7],
    'subsample': [0.7, 0.8, 0.9, 1.0],
    'min_samples_split': [2, 5, 10]
}
```

#### SVM
```python
svm_param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.001, 0.01],
    'kernel': ['rbf', 'poly', 'sigmoid']
}
```

#### KNN
```python
knn_param_grid = {
    'n_neighbors': [3, 5, 7, 9, 11],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan', 'minkowski'],
    'p': [1, 2]
}
```

### 5. Model Evaluation

The project provides comprehensive evaluation metrics:

- **Accuracy Score**: Overall model accuracy
- **Classification Report**: Precision, recall, F1-score per class
- **Confusion Matrix**: Detailed prediction breakdown
- **ROC Curves**: Multi-class ROC-AUC analysis

### 6. Model Explainability (SHAP)

```python
# Generate SHAP values
explainer = shap.TreeExplainer(best_xgb, X_train, model_output='raw')
shap_values = explainer(X_test)

# Visualizations:
# - Feature importance plot
# - SHAP summary plot
# - SHAP dependence plot
# - SHAP waterfall plot
```

## 📁 Project Structure

```
.
├── codmav_1.py                                    # Main script
├── realistic_synthetic_workplace_isolation (1).csv # Dataset
├── trained_models/                                # Saved models directory
│   ├── xgboost_classifier_initial.joblib          # Initial model
│   └── xgboost_classifier_tuned.joblib            # Tuned model
└── README.md                                       # This file
```

## 📈 Model Performance

The project provides comprehensive performance comparison across all models:

### Evaluation Metrics for Each Model

1. **XGBoost**: Optimized gradient boosting with best hyperparameters
2. **Random Forest**: Ensemble learning with decision trees
3. **Gradient Boosting (GBDT)**: Sequential ensemble boosting
4. **SVM**: Support vector classification with RBF/polynomial kernels
5. **KNN**: Instance-based learning with optimized k-value

### Performance Outputs

- **Accuracy Scores**: Overall accuracy for each model
- **Classification Reports**: Precision, recall, F1-score per class
- **Confusion Matrices**: Detailed prediction breakdown
- **ROC-AUC Curves**: Multi-class performance visualization
- **Training Time**: Computational efficiency comparison
- **Cross-Validation Scores**: Generalization performance

### Model Comparison Table

The script generates a comparison showing:
- Model name
- Best parameters found
- Test accuracy
- Training time
- CV score (mean ± std)

## 🔍 Key Components

### Data Preprocessing Pipeline

1. Missing value detection and handling
2. Outlier treatment using IQR method
3. Label encoding for categorical variables
4. Feature scaling using StandardScaler

### Feature Selection

- Correlation heatmap visualization
- SelectKBest with f_regression (top 15 features)
- Feature score visualization

### Class Balancing

- SMOTE oversampling to handle imbalanced classes
- Applied to training data only (prevents data leakage)

### Model Training & Comparison

- **XGBoost**: Fast, efficient gradient boosting with regularization
- **Random Forest**: Robust ensemble learning, resistant to overfitting
- **Gradient Boosting (GBDT)**: Sequential boosting for high accuracy
- **SVM**: Effective in high-dimensional spaces
- **KNN**: Simple, interpretable instance-based learning

### Model Interpretability

- **SHAP Feature Importance**: Global feature importance ranking
- **SHAP Summary Plot**: Feature impact distribution
- **SHAP Dependence Plot**: Feature interaction analysis
- **SHAP Waterfall Plot**: Individual prediction explanation
- **Cross-Model Comparison**: Performance benchmarking across algorithms

## 💾 Saved Models

Models are saved in the `trained_models/` directory:

- `xgboost_classifier_initial.joblib`: Initial XGBoost model before tuning
- `xgboost_classifier_tuned.joblib`: Optimized XGBoost model
- `random_forest_tuned.joblib`: Tuned Random Forest model
- `gradient_boosting_tuned.joblib`: Tuned GBDT model
- `svm_tuned.joblib`: Tuned SVM model
- `knn_tuned.joblib`: Tuned KNN model

### Loading Saved Models

```python
import joblib

# Load any tuned model
xgb_model = joblib.load("trained_models/xgboost_classifier_tuned.joblib")
rf_model = joblib.load("trained_models/random_forest_tuned.joblib")
gb_model = joblib.load("trained_models/gradient_boosting_tuned.joblib")
svm_model = joblib.load("trained_models/svm_tuned.joblib")
knn_model = joblib.load("trained_models/knn_tuned.joblib")

# Make predictions
predictions = xgb_model.predict(X_new)
```

## 📊 Visualizations

The project generates multiple visualizations:

1. **Correlation Heatmap**: Feature correlations
2. **Feature Score Bar Plot**: Top 15 features by SelectKBest
3. **SHAP Feature Importance**: Top features by mean |SHAP value|
4. **ROC Curves**: Multi-class ROC-AUC performance for all models
5. **Model Comparison Bar Chart**: Accuracy comparison across all algorithms
6. **Confusion Matrices**: Heatmaps for each model's predictions
7. **SHAP Summary Plot**: Feature impact on predictions (XGBoost)
8. **SHAP Dependence Plot**: Feature interaction effects
9. **SHAP Waterfall Plot**: Single prediction breakdown
10. **Training Time Comparison**: Computational efficiency across models

## ⚙️ Configuration

### Model-Specific Hyperparameter Search Spaces

#### XGBoost Parameters
- `n_estimators`: [200, 400, 600]
- `learning_rate`: [0.01, 0.05, 0.1]
- `max_depth`: [4, 6, 8]
- `subsample`: [0.7, 0.8, 1.0]
- `colsample_bytree`: [0.7, 0.8, 1.0]
- `gamma`: [0, 0.1, 0.3]

#### Random Forest Parameters
- `n_estimators`: [100, 200, 300, 500]
- `max_depth`: [10, 15, 20, None]
- `min_samples_split`: [2, 5, 10]
- `min_samples_leaf`: [1, 2, 4]
- `max_features`: ['sqrt', 'log2']

#### Gradient Boosting Parameters
- `n_estimators`: [100, 200, 300]
- `learning_rate`: [0.01, 0.05, 0.1, 0.2]
- `max_depth`: [3, 5, 7]
- `subsample`: [0.7, 0.8, 0.9, 1.0]
- `min_samples_split`: [2, 5, 10]

#### SVM Parameters
- `C`: [0.1, 1, 10, 100]
- `gamma`: ['scale', 'auto', 0.001, 0.01]
- `kernel`: ['rbf', 'poly', 'sigmoid']

#### KNN Parameters
- `n_neighbors`: [3, 5, 7, 9, 11]
- `weights`: ['uniform', 'distance']
- `metric`: ['euclidean', 'manhattan', 'minkowski']
- `p`: [1, 2]

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- Additional feature engineering techniques
- Deep learning models (Neural Networks, LSTM)
- Ensemble methods combining multiple models
- Advanced visualization dashboards
- Real-time prediction API
- Cross-validation strategies
- Ensemble stacking and voting classifiers
- Hyperparameter optimization with Optuna or Bayesian methods

## 📝 Notes

- **Target Adjustment**: Original ratings (1-5) are adjusted to (0-4) for XGBoost compatibility
- **Train-Test Split**: 80-20 split with stratification
- **Random State**: 42 (for reproducibility)
- **SHAP Output**: 'raw' model output for multi-class classification

## 🐛 Troubleshooting

### Common Issues

1. **SHAP Installation**: If SHAP fails to install, use `pip install shap --upgrade`
2. **Memory Issues**: Large datasets may require increasing system memory or sampling
3. **ROC Curve Errors**: Ensure proper one-hot encoding of multi-class targets
4. **SVM Long Training Time**: SVM can be slow on large datasets; consider reducing data size or using SGDClassifier
5. **KNN Performance**: Ensure features are properly scaled; KNN is distance-based and sensitive to feature scales

### Model-Specific Notes

- **XGBoost**: Best for structured/tabular data with complex patterns
- **Random Forest**: Good baseline model, handles non-linear relationships well
- **GBDT**: Similar to XGBoost but may be slower; good interpretability
- **SVM**: Excellent for smaller datasets, can struggle with very large datasets
- **KNN**: Fast prediction but slow training on large datasets; sensitive to outliers

## 📚 References

- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [SHAP Documentation](https://shap.readthedocs.io/)
- [imbalanced-learn](https://imbalanced-learn.org/)
- [scikit-learn](https://scikit-learn.org/)
- [Random Forest Guide](https://scikit-learn.org/stable/modules/ensemble.html#forest)
- [SVM Documentation](https://scikit-learn.org/stable/modules/svm.html)
- [KNN Documentation](https://scikit-learn.org/stable/modules/neighbors.html)
- [Gradient Boosting](https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosting)