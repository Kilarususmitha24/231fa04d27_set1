
import joblib
import os

from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from preprocessing import load_data, preprocess_data

df = load_data()

X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )
}

os.makedirs("models", exist_ok=True)

for name, classifier in models.items():

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)

    filename = name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(model, "models/" + filename)

    print(name, "trained successfully!")
    print("Model saved:", filename)

print("\nBoth models trained successfully!")
