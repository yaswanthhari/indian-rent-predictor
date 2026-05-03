# 🏠 Rental Price Analysis & Prediction

A complete Data Science project to analyze short-term rental markets and predict nightly prices using **XGBoost** and **Streamlit**.

## 📊 Project Overview
This project solves the "Dynamic Pricing" problem for short-term rentals. By analyzing thousands of listings from Amsterdam (Inside Airbnb), it builds a machine learning model that predicts the optimal nightly price for any property based on its location, type, and availability.

## 🚀 Features
- **Automated Data Pipeline**: Fetches real-world data directly from Inside Airbnb.
- **Geospatial Engineering**: Calculates distance-to-center features using Haversine formula.
- **XGBoost Model**: High-performance gradient boosting model with GridSearchCV hyperparameter tuning.
- **Interactive Dashboard**: A Streamlit web application for real-time price predictions.
- **Visual EDA**: Automated generation of price distributions, neighborhood trends, and feature importance charts.

## 🛠️ Tech Stack
- **Language**: Python 3.x
- **Data**: Pandas, Numpy
- **Machine Learning**: Scikit-Learn, XGBoost
- **Web App**: Streamlit
- **Visualization**: Matplotlib, Seaborn

## 📂 Project Structure
- `main.py`: Orchestrates the entire pipeline (Data -> Model -> Artifacts).
- `data_loader.py`: Handles data downloading and ingestion.
- `eda_cleaning.py`: Performs data cleaning and visualization.
- `features.py`: Executes feature engineering and encoding.
- `model_training.py`: Trains and evaluates the XGBoost model.
- `app.py`: The Streamlit interactive dashboard.
- `project_guide.md`: A detailed guide explaining the concepts behind the project.

## 🚦 Getting Started

### 1. Install Dependencies
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn requests streamlit joblib
```

### 2. Run the Pipeline
This will download the data, train the model, and save the charts.
```bash
python main.py
```

### 3. Launch the Dashboard
```bash
streamlit run app.py
```

## 📈 Performance
- **MAE**: $82.25
- **RMSE**: $119.69
- **Key Driver**: Location (Distance to Center) and Room Type are the most significant predictors of price.

---
*Created as part of a Data Science Portfolio project.*
