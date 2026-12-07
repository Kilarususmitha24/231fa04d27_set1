
import sys
import os

sys.path.insert(0, os.path.abspath("src"))

from preprocessing import load_data, preprocess_data
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline


def test_data_loading():
    df = load_data()

    assert df.shape[0] > 0
    assert "price_band" in df.columns


def test_preprocessing():
    df = load_data()

    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)

    assert len(X_train) == 480
    assert len(X_test) == 120

    transformed = preprocessor.fit_transform(X_train)

    assert transformed.shape[0] == 480


def test_model_training():
    df = load_data()

    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=10,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    assert len(predictions) == 120
