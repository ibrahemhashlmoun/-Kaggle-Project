"""
preprocessing.py
================
Data preparation (Data Preprocessing) for the Bank Customer Churn project.

Steps:
  1. Load the data from Churn_Modelling.csv
  2. Check for and remove duplicate rows (if any)
  3. Drop columns that are useless for prediction (RowNumber, CustomerId, Surname)
  4. Convert text columns to numbers:
       - Gender     -> Label Encoding  (Female = 0, Male = 1)
       - Geography  -> One-Hot Encoding (Geography_Germany, Geography_Spain)
  5. Split into Features (X) and Target (y = Exited)
  6. Split into Training Set (80%) and Testing Set (20%)
  7. Feature Scaling with StandardScaler (fit on the training data only)
  8. Save the prepared files to the data/ folder so that
     logistic_regression.py and neural_network.py can load them.

Run:
    python preprocessing.py
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_FILE = "Churn_Modelling.csv"
OUTPUT_DIR = "data"
TARGET = "Exited"
RANDOM_STATE = 42   # fixed seed so results are the same every run


def load_data(path=DATA_FILE):
    """Read the CSV file into a DataFrame."""
    return pd.read_csv(path)


def clean_data(df):
    """Remove duplicates and columns that carry no predictive information."""
    n_dup = df.duplicated().sum()
    print(f"Duplicate rows found: {n_dup}")
    if n_dup > 0:
        df = df.drop_duplicates()
        print(f"Removed {n_dup} duplicate rows.")

    # A customer must appear only once
    n_dup_id = df.duplicated(subset=["CustomerId"]).sum()
    print(f"Duplicate CustomerId values: {n_dup_id}")
    if n_dup_id > 0:
        df = df.drop_duplicates(subset=["CustomerId"])

    print(f"Missing values in the whole table: {df.isnull().sum().sum()}")

    # RowNumber   : just a row counter
    # CustomerId  : a random identifier
    # Surname     : the customer's family name
    # None of these tell us anything about whether a customer will leave.
    df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])
    return df


def encode_data(df):
    """Convert text columns into numbers."""
    df = df.copy()
    # Gender has only two values -> 0 / 1 is enough (Label Encoding)
    df["Gender"] = df["Gender"].map({"Female": 0, "Male": 1})

    # Geography has three values with no order -> One-Hot Encoding.
    # drop_first=True removes France: if Germany = 0 and Spain = 0 the customer is from France.
    df = pd.get_dummies(df, columns=["Geography"], drop_first=True, dtype=int)
    return df


def split_and_scale(df):
    """Split into X / y, then train / test, then standardize."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # stratify=y keeps the same churn ratio (about 20%) in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Standardization: z = (x - mean) / std
    # fit only on the training data so no information leaks from the test set
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

    return X_train_scaled, X_test_scaled, y_train.reset_index(drop=True), y_test.reset_index(drop=True)


def main():
    df = load_data()
    print(f"Original shape: {df.shape}")
    df = clean_data(df)
    df = encode_data(df)
    print(f"Shape after cleaning and encoding: {df.shape}")
    print(f"Features used: {[c for c in df.columns if c != TARGET]}")

    X_train, X_test, y_train, y_test = split_and_scale(df)
    print(f"Training set: {X_train.shape[0]} rows | Testing set: {X_test.shape[0]} rows")
    print(f"Churn ratio  -> train: {y_train.mean():.3f} | test: {y_test.mean():.3f}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    X_train.to_csv(os.path.join(OUTPUT_DIR, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(OUTPUT_DIR, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(OUTPUT_DIR, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(OUTPUT_DIR, "y_test.csv"), index=False)
    print(f"Saved prepared data to the '{OUTPUT_DIR}/' folder.")


def load_prepared_data():
    """Used by the model files: load the training and testing sets."""
    if not os.path.exists(os.path.join(OUTPUT_DIR, "X_train.csv")):
        print("Prepared data not found - running preprocessing first...")
        main()
    X_train = pd.read_csv(os.path.join(OUTPUT_DIR, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(OUTPUT_DIR, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(OUTPUT_DIR, "y_train.csv"))[TARGET]
    y_test = pd.read_csv(os.path.join(OUTPUT_DIR, "y_test.csv"))[TARGET]
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    main()
