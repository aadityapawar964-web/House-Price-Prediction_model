
import streamlit as st
import pandas as pd
import pickle
import os

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# Load trained model
@st.cache_resource
def load_model():
    with open("house_price_model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

# Application heading
st.title("🏠 House Price Prediction")
st.write("Predict house prices using Machine Learning.")

st.divider()

# Input fields
st.subheader("Enter House Details")

area_sqft = st.number_input(
    "Area (Square Feet)",
    min_value=100,
    max_value=10000,
    value=1500
)

bedrooms = st.number_input(
    "Number of Bedrooms",
    min_value=1,
    max_value=10,
    value=3
)

bathrooms = st.number_input(
    "Number of Bathrooms",
    min_value=1,
    max_value=10,
    value=2
)

age_years = st.number_input(
    "House Age (Years)",
    min_value=0,
    max_value=100,
    value=5
)

distance_km = st.number_input(
    "Distance from City Center (KM)",
    min_value=0.0,
    max_value=100.0,
    value=5.0
)

location_score = st.slider(
    "Location Score",
    min_value=1,
    max_value=10,
    value=8
)

parking = st.number_input(
    "Parking Spaces",
    min_value=0,
    max_value=5,
    value=1
)

# Prediction button
if st.button("Predict House Price"):

    input_data = pd.DataFrame([{
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age_years": age_years,
        "distance_km": distance_km,
        "location_score": location_score,
        "parking": parking
    }])

    prediction = model.predict(input_data)[0]

    st.success(
        f"Estimated House Price: ₹{prediction:.2f} Lakhs"
    )

    st.write("House Details:")
    st.dataframe(input_data)
