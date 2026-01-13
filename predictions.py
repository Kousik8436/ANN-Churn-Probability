import tensorflow as tf
from tensorflow.keras.models import load_model
import pickle
import numpy as np
import pandas as pd

# 1. Load trained artifacts

model = load_model("model.h5")

with open("onehot_encoder_geo.pkl", "rb") as f:
    onehot_encoder_geo = pickle.load(f)

with open("label_encoder_gender.pkl", "rb") as f:
    label_encoder_gender = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)


# 2. Raw input data

input_data = {
    "CreditScore": 700,
    "Geography": "Germany",
    "Gender": "Female",
    "Age": 20,
    "Tenure": 2,
    "Balance": 50000,
    "NumOfProducts": 2,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 100000,
}

# 3. PREPROCESSING (PASTE HERE)

input_df = pd.DataFrame([input_data])

# Encode Gender
input_df["Gender"] = label_encoder_gender.transform(input_df["Gender"])

# Encode Geography
geo_encoded = onehot_encoder_geo.transform(
    pd.DataFrame(input_df["Geography"], columns=["Geography"])
)

geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder_geo.get_feature_names_out(["Geography"])
)

# Drop original Geography
input_df = input_df.drop("Geography", axis=1)

# Combine
input_df = pd.concat([input_df, geo_encoded_df], axis=1)

# Scale
input_scaled = scaler.transform(input_df)

# 4. Prediction

prediction = model.predict(input_scaled)
prediction_proba = prediction[0][0]

if prediction_proba >= 0.5:
    print("The customer is likely to churn.")
else:
    print("The customer is not likely to churn.")
