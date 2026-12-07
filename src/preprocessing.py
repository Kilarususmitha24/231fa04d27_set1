
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

def load_data():
    return pd.read_csv("set1_used_car_price.csv")

def preprocess_data(df):

    X = df.drop("price_band", axis=1)
    y = df["price_band"]

    numeric_features = [
        "vehicle_age_years",
        "kilometers_driven",
        "engine_cc"
    ]

    categorical_features = [
        "owner_type",
        "fuel_type",
        "transmission",
        "service_history"
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test, preprocessor


if __name__ == "__main__":

    df = load_data()

    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print("Preprocessing completed successfully!")
    print("Training data:", X_train_processed.shape)
    print("Testing data:", X_test_processed.shape)
    print("Training labels:", y_train.shape)
    print("Testing labels:", y_test.shape)
