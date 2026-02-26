# app.py

import streamlit as st
import pandas as pd
import joblib
from pymongo import MongoClient
from config import *

# ------------------------------
# 1️⃣ MongoDB Connection
# ------------------------------
client = MongoClient(MONGO_URI)
db = client[DATABASE_NAME]
prediction_collection = db[PREDICTION_COLLECTION]

# ------------------------------
# 2️⃣ Load Saved Files
# ------------------------------
model = joblib.load("model.pkl")
label_encoders = joblib.load("encoders.pkl")
categorical_columns = joblib.load("categorical_columns.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# Load target encoder only if exists
try:
    target_encoder = joblib.load("target_encoder.pkl")
except:
    target_encoder = None

st.title("🌦 Weather Prediction ML App")
st.write("Enter Weather Details:")

user_input = {}

# ------------------------------
# 3️⃣ Create Input Fields
# ------------------------------
for col in feature_columns:

    if col in categorical_columns:
        # Dropdown for categorical features
        classes = label_encoders[col].classes_
        user_input[col] = st.selectbox(f"Select {col}", classes)
    else:
        # Numeric input
        user_input[col] = st.number_input(f"Enter {col}")

# ------------------------------
# 4️⃣ Prediction Logic
# ------------------------------
if st.button("Predict"):

    input_df = pd.DataFrame([user_input])

    # Encode categorical feature columns only
    for col in categorical_columns:
        if col in input_df.columns:
            input_df[col] = label_encoders[col].transform(
                input_df[col].astype(str)
            )

    prediction = model.predict(input_df)[0]

    # Decode target if encoded
    if target_encoder is not None:
        prediction = target_encoder.inverse_transform([prediction])[0]

    st.success(f"Prediction Result: {prediction}")

    # Store prediction in MongoDB
    result_data = {
        "input": user_input,
        "prediction": prediction
    }

    prediction_collection.insert_one(result_data)

    st.info("Prediction stored in MongoDB successfully!")