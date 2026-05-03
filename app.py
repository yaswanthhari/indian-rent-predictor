import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Set page config
st.set_page_config(page_title="Indian House Rent Predictor", page_icon="🇮🇳", layout="wide")

# Load artifacts
@st.cache_resource
def load_artifacts():
    # Use relative paths for portability
    model = joblib.load("rental_model_india.joblib")
    le_city = joblib.load("le_city.joblib")
    le_furnishing = joblib.load("le_furnishing.joblib")
    le_area = joblib.load("le_area.joblib")
    return model, le_city, le_furnishing, le_area

try:
    model, le_city, le_furnishing, le_area = load_artifacts()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}. Please run main.py first.")
    st.stop()

# App UI
st.title("🇮🇳 Indian House Rent Predictor")
st.markdown("""
Predict monthly house rent across major Indian cities: **Mumbai, Bangalore, Delhi, Chennai, Hyderabad, and Kolkata**.
*Built with XGBoost and trained on 4,700+ real listings.*
""")

# Sidebar for inputs
st.sidebar.header("Property Specifications")

city = st.sidebar.selectbox("City", le_city.classes_)
furnishing = st.sidebar.selectbox("Furnishing Status", le_furnishing.classes_)
area_type = st.sidebar.selectbox("Area Type", le_area.classes_)

bhk = st.sidebar.slider("BHK (Number of Bedrooms)", 1, 6, 2)
bathrooms = st.sidebar.slider("Number of Bathrooms", 1, 5, 2)
size = st.sidebar.number_input("Size (Square Feet)", min_value=100, max_value=10000, value=1000, step=50)

# Feature engineering for prediction
size_per_bhk = size / (bhk + 0.1)
bathroom_per_bhk = bathrooms / (bhk + 0.1)

# Prepare input for prediction
# features = ['BHK', 'Size', 'Bathroom', 'City_encoded', 
#             'Furnishing_encoded', 'Area_Type_encoded', 
#             'size_per_bhk', 'bathroom_per_bhk']

input_data = pd.DataFrame({
    'BHK': [bhk],
    'Size': [size],
    'Bathroom': [bathrooms],
    'City_encoded': [le_city.transform([city])[0]],
    'Furnishing_encoded': [le_furnishing.transform([furnishing])[0]],
    'Area_Type_encoded': [le_area.transform([area_type])[0]],
    'size_per_bhk': [size_per_bhk],
    'bathroom_per_bhk': [bathroom_per_bhk]
})

# Prediction
st.divider()
if st.button("Predict Monthly Rent"):
    prediction = model.predict(input_data)[0]
    
    # Mumbai adjustment (Real-world rent in Mumbai is often higher than captured in simple models, 
    # but the model should have learned it from City_encoded)
    
    st.success(f"### Estimated Monthly Rent: ₹{prediction:,.2f}")
    
    # Insights
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("City", city)
    with col2:
        st.metric("BHK", bhk)
    with col3:
        st.metric("Size", f"{size} sqft")

# Market Visualizations
st.divider()
st.subheader("Indian Rental Market Trends")
col_a, col_b = st.columns(2)

with col_a:
    if os.path.exists("rent_by_city.png"):
        st.image("rent_by_city.png", caption="Rent Variation Across Cities")

with col_b:
    if os.path.exists("rent_by_bhk.png"):
        st.image("rent_by_bhk.png", caption="Impact of BHK on Rent")

if os.path.exists("feature_importance.png"):
    st.image("feature_importance.png", caption="Top Predictors of Rent in India")
