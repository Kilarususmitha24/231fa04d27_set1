
from preprocessing import load_data, preprocess_data
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import joblib
import os

def run_pipeline():
    print("STEP 1: Loading Dataset")
    df = load_data()
    print("Dataset loaded:", df.shape)

    print("\nSTEP 2: Preprocessing Data")
    X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)
    print("Preprocessing completed")

    print("\nSTEP 3: Training Model")
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        ))
    ])
    model.fit(X_train, y_train)
    print("Model training completed")

    print("\nSTEP 4: Evaluating Model")
    predictions = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Macro F1:", f1_score(
        y_test, predictions, average="macro", zero_division=0
    ))

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/pipeline_model.pkl")
    print("\nPipeline model saved successfully!")

if __name__ == "__main__":
    run_pipeline()
