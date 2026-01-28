import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load the saved model and scaler
with open('diabetes_model.pkl', 'rb') as f:
    saved_data = pickle.load(f)
    model = saved_data['model']
    scaler = saved_data['scaler']

st.title("Classification Prediction App")
st.write("Enter the feature values to predict the class.")

# Create input fields for features (Example based on dataset dimensions)
def get_user_input():
    # In a real scenario, you'd name these based on your dataset columns
    f1 = st.sidebar.slider('Feature 1', 0.0, 30.0, 15.0)
    f2 = st.sidebar.slider('Feature 2', 0.0, 30.0, 15.0)
    f3 = st.sidebar.slider('Feature 3', 0.0, 30.0, 15.0)
    # ... add more features as needed to match the training data (e.g., 30 for breast cancer)
    
    # Placeholder for simplicity: using mean values for other features
    features = np.zeros((1, 30)) 
    features[0, 0] = f1
    features[0, 1] = f2
    features[0, 2] = f3
    return features

user_input = get_user_input()

if st.button('Predict'):
    # Scaling the input
    scaled_input = scaler.transform(user_input)
    prediction = model.predict(scaled_input)
    probability = model.predict_proba(scaled_input)

    st.subheader('Result')
    status = "Positive" if prediction[0] == 1 else "Negative"
    st.write(f"The model predicts: **{status}**")
    st.write(f"Confidence: {np.max(probability)*100:.2f}%")