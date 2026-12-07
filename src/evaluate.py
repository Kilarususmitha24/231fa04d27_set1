
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

from preprocessing import load_data, preprocess_data

df = load_data()

X_train, X_test, y_train, y_test, preprocessor = preprocess_data(df)

models = {
    "Random Forest": "models/random_forest.pkl",
    "Logistic Regression": "models/logistic_regression.pkl"
}

results = []

for name, path in models.items():

    model = joblib.load(path)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average="macro", zero_division=0)
    recall = recall_score(y_test, predictions, average="macro", zero_division=0)
    f1 = f1_score(y_test, predictions, average="macro", zero_division=0)

    print("\nMODEL:", name)
    print("Accuracy:", accuracy)
    print("Macro Precision:", precision)
    print("Macro Recall:", recall)
    print("Macro F1:", f1)

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    cm = confusion_matrix(
        y_test, predictions,
        labels=["budget", "mid_range", "premium"]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["budget", "mid_range", "premium"]
    )

    display.plot(cmap="Blues")
    plt.title(name + " Confusion Matrix")
    plt.savefig("reports/" + name.lower().replace(" ", "_") + "_confusion.png")
    plt.savefig("reports/" + name.lower().replace(" ", "_") + "_confusion.png")
    plt.close()

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df)

best_index = results_df["F1 Score"].idxmax()
best_name = results_df.loc[best_index, "Model"]

best_path = models[best_name]

joblib.dump(joblib.load(best_path), "models/best_model.pkl")

print("\nBest Model:", best_name)
print("Best model saved successfully!")
