import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def engineer_features(df):
    print("Engineering features for Indian Rental market...")
    
    # 1. Encoding Categorical Variables
    le_city = LabelEncoder()
    df['City_encoded'] = le_city.fit_transform(df['City'])
    
    le_furnishing = LabelEncoder()
    df['Furnishing_encoded'] = le_furnishing.fit_transform(df['Furnishing Status'])
    
    le_area = LabelEncoder()
    df['Area_Type_encoded'] = le_area.fit_transform(df['Area Type'])
    
    # 2. Size per BHK (Feature to improve uniqueness)
    df['size_per_bhk'] = df['Size'] / (df['BHK'] + 0.1) # Add small epsilon to avoid div by zero
    
    # 3. Bathroom density
    df['bathroom_per_bhk'] = df['Bathroom'] / (df['BHK'] + 0.1)
    
    print("Feature engineering complete.")
    # Return encoders so we can save them for Streamlit
    return df, le_city, le_furnishing, le_area

if __name__ == "__main__":
    # Test
    pass
