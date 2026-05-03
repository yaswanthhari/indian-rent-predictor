import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

def train_model(df):
    print("Preparing Indian data for model training...")
    
    # Select features that drive rent in India
    features = [
        'BHK', 'Size', 'Bathroom', 'City_encoded', 
        'Furnishing_encoded', 'Area_Type_encoded', 
        'size_per_bhk', 'bathroom_per_bhk'
    ]
    
    X = df[features]
    y = df['Rent']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training XGBoost Regressor (Tuning for unique patterns)...")
    # Using slightly deeper trees to capture specific city/size/bhk combinations
    param_grid = {
        'n_estimators': [200, 300],
        'max_depth': [5, 7, 9],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.8, 1.0]
    }
    
    xgb = XGBRegressor(objective='reg:squarederror', random_state=42)
    grid_search = GridSearchCV(estimator=xgb, param_grid=param_grid, cv=3, scoring='neg_mean_squared_error', verbose=1)
    grid_search.fit(X_train, y_train)
    
    best_model = grid_search.best_estimator_
    print(f"Best parameters: {grid_search.best_params_}")
    
    # Evaluation
    y_pred = best_model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Results on Indian Test Set:")
    print(f"RMSE: Rs.{rmse:.2f}")
    print(f"MAE: Rs.{mae:.2f}")
    print(f"R2 Score: {r2:.4f}")
    
    # Feature Importance
    importances = best_model.feature_importances_
    indices = np.argsort(importances)
    
    plt.figure(figsize=(10, 8))
    plt.title('Key Drivers of Rent in India')
    plt.barh(range(len(indices)), importances[indices], align='center')
    plt.yticks(range(len(indices)), [features[i] for i in indices])

    
    return best_model, (rmse, mae, r2)
