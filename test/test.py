import sys
import os

# Adds the parent directory to the python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np

train_df = pd.read_csv("./train.csv")

def process_csv_advanced(df):
  df = df.copy()

  # Standard NA handling
  categorical_cols = df.select_dtypes(include=["object"]).columns
  numerical_cols = df.select_dtypes(exclude=["object"]).columns
  df[categorical_cols] = df[categorical_cols].fillna("None")
  df[numerical_cols] = df[numerical_cols].fillna(0)

  # Manual encoding for some fields
  qual_map = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "None": 0}
  qual_cols = [
    "ExterQual",
    "ExterCond",
    "BsmtQual",
    "BsmtCond",
    "HeatingQC",
    "KitchenQual",
    "FireplaceQu",
    "GarageQual",
    "GarageCond",
    "PoolQC",
  ]

  for col in qual_cols:
    if col in df.columns:
      df[col] = df[col].map(qual_map).fillna(0)

  bsmt_map = {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1, "None": 0}
  for col in ["BsmtFinType1", "BsmtFinType2"]:
    if col in df.columns:
      df[col] = df[col].map(bsmt_map).fillna(0)

  df["BsmtExposure"] = (
    df["BsmtExposure"]
    .map({"Gd": 4, "Av": 3, "Mn": 2, "No": 1, "None": 0})
    .fillna(0)
  )

  df["Functional"] = (
    df["Functional"]
    .map(
      {
        "Typ": 8,
        "Min1": 7,
        "Min2": 6,
        "Mod": 5,
        "Maj1": 4,
        "Maj2": 3,
        "Sev": 2,
        "Sal": 1,
      }
    )
    .fillna(0)
  )
  df["CentralAir"] = df["CentralAir"].map({"Y": 1, "N": 0}).fillna(0)

  # One-Hot Encode the REMAINING verbal columns (like MSZoning)
  return pd.get_dummies(df, dtype=int)

train_encoded = process_csv_advanced(train_df)
X = train_encoded.drop(["Id", "SalePrice"], axis=1)
y = train_encoded["SalePrice"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=None) # random_state=42

from linear_regression import LinearRegression
linear = LinearRegression(L=1e-9, epoch=10000)
linear.train(X_train, y_train)
predict = linear.predict(X_test)
loss = linear.rmse(predict.reshape(-1, 1), np.array(y_test).reshape(-1, 1))

print(f"\n\nValidation Error (RMSE): ${loss:,.2f}\n")

comparison_df = pd.DataFrame({
    "Actual Price": y_test[:10].values,
    "Predicted Price": predict[:10].flatten(),
    "Difference": y_test[:10].values - predict[:10].flatten()
})

# Format for readability
pd.options.display.float_format = '{:,.2f}'.format
print(comparison_df)