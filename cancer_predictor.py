import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def load_and_explore_data():
    dataset = load_breast_cancer()
    df = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    df["target"] = dataset.target

    print("=== Dataset Overview ===")
    print(f"Total Samples: {df.shape[0]} | Total Features: {df.shape[1] - 1}")
    print(f"Missing Values: {df.isnull().sum().sum()}")
    print("Class Distribution:")
    for idx, name in enumerate(dataset.target_names):
        count = (df["target"] == idx).sum()
        print(f"  - {name.capitalize()} ({idx}): {count} samples")

    return df, dataset.feature_names, dataset.target_names


def train_and_evaluate(df, feature_names, target_names):
    X = df[feature_names]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=150, random_state=42),
    }

    best_model = None
    best_accuracy = 0.0
    best_name = ""

    print("\n=== Model Comparison ===")
    for name, model in models.items():
        if name == "Logistic Regression":
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        print(f"{name} Accuracy: {acc * 100:.2f}%")

        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model
            best_name = name

    print(f"\nSelected Best Model: {best_name} ({best_accuracy * 100:.2f}%)")
    final_preds = (
        best_model.predict(X_test_scaled)
        if best_name == "Logistic Regression"
        else best_model.predict(X_test)
    )

    print("\n=== Classification Report ===")
    print(classification_report(y_test, final_preds, target_names=target_names))

    print("=== Confusion Matrix ===")
    print(confusion_matrix(y_test, final_preds))

    return best_model, best_name, scaler, X_test, y_test


def interactive_demo(model, model_name, scaler, X_test, y_test, target_names):
    print("\n=== Live Sample Prediction Demo ===")
    while True:
        choice = input(f"Enter a test sample index (0 to {len(X_test) - 1}) or 'q' to quit: ").strip()
        if choice.lower() == "q":
            print("Exiting diagnostic predictor.")
            break
        if not choice.isdigit() or not (0 <= int(choice) < len(X_test)):
            print("Invalid index. Please enter a valid number.\n")
            continue

        idx = int(choice)
        sample = X_test.iloc[[idx]]
        actual_label = target_names[y_test.iloc[idx]]

        if model_name == "Logistic Regression":
            pred_idx = model.predict(scaler.transform(sample))[0]
            confidence = np.max(model.predict_proba(scaler.transform(sample))) * 100
        else:
            pred_idx = model.predict(sample)[0]
            confidence = np.max(model.predict_proba(sample)) * 100

        predicted_label = target_names[pred_idx]
        print(f"Sample #{idx} -> Predicted: {predicted_label.upper()} ({confidence:.2f}% confidence) | Actual: {actual_label.upper()}\n")


if __name__ == "__main__":
    df, feature_names, target_names = load_and_explore_data()
    best_model, best_name, scaler, X_test, y_test = train_and_evaluate(df, feature_names, target_names)
    interactive_demo(best_model, best_name, scaler, X_test, y_test, target_names)
