
import mlflow
import mlflow.sklearn
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from preprocessing import load_data, preprocess_data
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

df = load_data()

X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)

mlflow.set_experiment("Used_Car_Price_Prediction")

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

for name, classifier in models.items():

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    with mlflow.start_run(run_name=name):

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        mlflow.log_param("model_name", name)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)

        mlflow.log_metric(
            "accuracy", accuracy_score(y_test, predictions)
        )

        mlflow.log_metric(
            "macro_precision",
            precision_score(y_test, predictions, average="macro", zero_division=0)
        )

        mlflow.log_metric(
            "macro_recall",
            recall_score(y_test, predictions, average="macro", zero_division=0)
        )

        mlflow.log_metric(
            "macro_f1",
            f1_score(y_test, predictions, average="macro", zero_division=0)
        )

        mlflow.sklearn.log_model(
    model,
    name="model",
    skops_trusted_types=["numpy.dtype", "sklearn.tree._tree.Tree"]
)

        print(name, "logged successfully!")

print("MLflow tracking completed!")
