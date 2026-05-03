import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def clean_data(df):
    print("Cleaning Indian House Rent data...")
    
    # 1. Handle missing values (Indian dataset is usually clean but just in case)
    df = df.dropna()
    
    # 2. Basic Filtering (Remove extreme outliers to improve uniqueness and model performance)
    # Rents can vary wildly in India, but let's cap it for a stable portfolio project
    # Typical rent range 5k to 5L
    df = df[(df['Rent'] >= 2000) & (df['Rent'] <= 500000)]
    
    # 3. Clean Categorical strings (Strip whitespaces)
    categorical_cols = ['Area Type', 'City', 'Furnishing Status', 'Tenant Preferred', 'Point of Contact']
    for col in categorical_cols:
        df[col] = df[col].str.strip()
    
    print(f"Data cleaned. Remaining rows: {len(df)}")
    return df

def visualize_data(df):
    print("Generating Indian Market visualizations...")
    
    # Rent distribution by City
    plt.figure(figsize=(12, 6))
    sns.boxplot(x='City', y='Rent', data=df)
    plt.yscale('log') # Use log scale for rent as it varies significantly
    plt.title('Rent Distribution by Indian City (Log Scale)')
    plt.ylabel('Rent (₹)')
    plt.savefig('rent_by_city.png')
    plt.close()
    
    # BHK vs Rent
    plt.figure(figsize=(10, 6))
    sns.barplot(x='BHK', y='Rent', data=df)
    plt.title('Average Rent by BHK')
    plt.ylabel('Rent (₹)')
    plt.savefig('rent_by_bhk.png')
    plt.close()
    
    # Furnishing vs Rent
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='Furnishing Status', y='Rent', data=df)
    plt.yscale('log')
    plt.title('Rent by Furnishing Status')
    plt.savefig('rent_by_furnishing.png')
    plt.close()
    
    print("Visualizations saved to current directory.")

if __name__ == "__main__":
    from data_loader import load_data
    df = load_data("house_rent_india.csv")
    df = clean_data(df)
    visualize_data(df)
