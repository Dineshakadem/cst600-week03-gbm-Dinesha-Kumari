import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer

def preprocess_data():
    # Load dataset
    data = load_breast_cancer(as_frame=True)
    df = data.frame

    X = df.drop(columns=["target"])
    y = df["target"]

    # Train/test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Save preprocessed data
    X_train.to_csv("data/processed/X_train.csv", index=False)
    X_test.to_csv("data/processed/X_test.csv", index=False)
    y_train.to_csv("data/processed/y_train.csv", index=False)
    y_test.to_csv("data/processed/y_test.csv", index=False)
    print("Preprocessed data saved to data/processed/")

    return X_train, X_test, y_train, y_test
