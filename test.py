from main import LinearRegression

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np

train_df = pd.read_csv("./test/train.csv")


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

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression(L=1e-9, epoch=10000)
lr.train(X_train, y_train)
predict = lr.predict(X_val)
loss = lr.rmse(predict.reshape(-1, 1), np.array(y_val).reshape(-1, 1))

# print(predict[:30].reshape(-1, 1))
print(f"\n\nValidation Error (RMSE): ${loss:,.2f}")

####################################
# TESTING PHASE (ON TESTING DATA) #
##################################
test_df = pd.read_csv("test/test.csv")

test_encoded = process_csv_advanced(test_df)
X_test = test_encoded.reindex(columns=X.columns, fill_value=0)

predictions = lr.predict(X_test)

submission = pd.DataFrame({"Id": test_df["Id"], "SalePrice": predictions})

submission.to_csv("test/submission.csv", index=False)
