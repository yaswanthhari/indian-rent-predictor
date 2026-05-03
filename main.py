import os
import joblib
from data_loader import load_data
from eda_cleaning import clean_data, visualize_data
from features import engineer_features
from model_training import train_model

def main():
    print("--- Starting Indian Rental Price Analysis Pipeline ---")
    

    
    # Step 1: Load Data
    df = load_data(data_path)
    
    # Step 2: Cleaning & EDA
    df = clean_data(df)
    visualize_data(df)
    
    # Step 3: Feature Engineering
    df, le_city, le_furnishing, le_area = engineer_features(df)
    
    # Step 4: Model Training
    model, metrics = train_model(df)
    rmse, mae, r2 = metrics
    
    # Step 5: Save Model and Encoders
    print(f"Saving Indian Model artifacts...")
    joblib.dump(model, model_save_path)
    joblib.dump(le_city, le_city_path)
    joblib.dump(le_furnishing, le_furnishing_path)
    joblib.dump(le_area, le_area_path)
    
    # Step 6: Save Report
    with open(output_report, 'w') as f:
        f.write("Indian House Rent Analysis - Final Report\n")
        f.write("=========================================\n")
        f.write(f"Cities: Mumbai, Bangalore, Delhi, Chennai, Hyderabad, Kolkata\n")
        f.write(f"Total Listings Analyzed: {len(df)}\n\n")
        f.write("Model Performance:\n")
        f.write(f"- RMSE: Rs.{rmse:.2f}\n")
        f.write(f"- MAE: Rs.{mae:.2f}\n")
        f.write(f"- R2 Score: {r2:.4f}\n")
    
    print(f"--- Pipeline Finished Successfully ---")
    print(f"Report saved to {output_report}")

if __name__ == "__main__":
    main()
