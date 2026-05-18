# ================================
# IPL Runs Prediction Model
# Using Linear Regression
# ================================

# Step 1 — Import Libraries

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


# ================================
# Step 2 — Load Dataset
# ================================

df = pd.read_csv("ipl.csv")

print("Dataset Loaded Successfully!\n")

print(df.head())

print("\nColumns:")
print(df.columns)


# ================================
# Step 3 — Clean Data
# ================================

# Remove * from HS column if present
df["HS"] = df["HS"].astype(str).str.replace("*", "", regex=False)

# Convert HS column to numeric
df["HS"] = pd.to_numeric(df["HS"])


# ================================
# Step 4 — Select Features
# ================================

X = df[[
    "Mat",
    "Inns",
    "NO",
    "HS",
    "AVG",
    "BF",
    "SR",
    "100",
    "50",
    "4s",
    "6s"
]]

# Target column
y = df["Runs"]


# ================================
# Step 5 — Split Data
# ================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ================================
# Step 6 — Create Model
# ================================

model = LinearRegression()


# ================================
# Step 7 — Train Model
# ================================

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")


# ================================
# Step 8 — Make Predictions
# ================================

predictions = model.predict(X_test)

print("\nPredictions:")
print(predictions)


# ================================
# Step 9 — Check Accuracy
# ================================

mae = mean_absolute_error(y_test, predictions)

r2 = r2_score(y_test, predictions)

print("\nMean Absolute Error:", mae)

print("R2 Score:", r2)


# ================================
# Step 10 — Model Parameters
# ================================

print("\nModel Coefficients:")
print(model.coef_)

print("\nModel Intercept:")
print(model.intercept_)


# ================================
# Step 11 — Custom Prediction
# ================================

# Example input:
# Mat, Inns, NO, HS, AVG, BF, SR, 100, 50, 4s, 6s

custom_input = [[
    14,
    14,
    2,
    120,
    45,
    500,
    150,
    1,
    5,
    60,
    30
]]

prediction = model.predict(custom_input)

print("\nPredicted Runs:")
print(prediction)


# ================================
# Step 12 — Save Model
# ================================

# import pickle

# pickle.dump(model, open("ipl_model.pkl", "wb"))

# print("\nModel Saved Successfully as ipl_model.pkl")


# # ================================
# # Step 13 — Load Saved Model
# # ================================

# loaded_model = pickle.load(open("ipl_model.pkl", "rb"))

# loaded_prediction = loaded_model.predict(custom_input)

# print("\nPrediction From Loaded Model:")
# print(loaded_prediction)