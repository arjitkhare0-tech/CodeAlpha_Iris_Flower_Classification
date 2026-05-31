import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

def main():
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target

    df = X.copy()
    df["target"] = y
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))

    print("Dataset shape:", df.shape)
    print(df.head())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(n_estimators=120, random_state=42))
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print("\nAccuracy:", round(acc * 100, 2), "%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    Path("outputs").mkdir(exist_ok=True)

    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=iris.target_names)
    disp.plot()
    plt.title("Iris Classification - Confusion Matrix")
    plt.savefig("outputs/confusion_matrix.png", bbox_inches="tight")
    plt.close()

    importances = model.named_steps["classifier"].feature_importances_
    plt.figure(figsize=(8, 5))
    plt.barh(X.columns, importances)
    plt.xlabel("Feature Importance")
    plt.title("Feature Importance for Iris Classification")
    plt.savefig("outputs/feature_importance.png", bbox_inches="tight")
    plt.close()

    joblib.dump(model, "outputs/iris_model.pkl")
    print("\nModel saved to outputs/iris_model.pkl")
    print("Charts saved in outputs folder.")

if __name__ == "__main__":
    from pathlib import Path
    main()
