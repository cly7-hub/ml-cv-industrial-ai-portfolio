from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_dataset():
    data = load_breast_cancer(as_frame=True)
    x = data.frame.drop(columns=["target"])
    y = data.frame["target"]
    return x, y


def main():
    output_dir = Path("outputs/structured_data_classification")
    output_dir.mkdir(parents=True, exist_ok=True)
    x, y = load_dataset()
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

    candidates = {
        "logistic_regression": Pipeline(
            [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))]
        ),
        "random_forest": RandomForestClassifier(random_state=42, class_weight="balanced"),
    }

    rows = []
    for name, model in candidates.items():
        score = cross_val_score(model, x_train, y_train, cv=5, scoring="f1").mean()
        rows.append({"model": name, "cv_f1": score})
    pd.DataFrame(rows).to_csv(output_dir / "model_comparison.csv", index=False)

    search = GridSearchCV(
        RandomForestClassifier(random_state=42, class_weight="balanced"),
        param_grid={"n_estimators": [100, 200], "max_depth": [None, 5, 10], "min_samples_leaf": [1, 3]},
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    search.fit(x_train, y_train)
    best_model = search.best_estimator_
    predictions = best_model.predict(x_test)
    report = classification_report(y_test, predictions, output_dict=True)
    pd.DataFrame(report).transpose().to_csv(output_dir / "classification_report.csv")
    joblib.dump(best_model, output_dir / "random_forest_model.joblib")

    display = ConfusionMatrixDisplay.from_estimator(best_model, x_test, y_test, cmap="Blues")
    display.figure_.tight_layout()
    display.figure_.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(display.figure_)

    importances = pd.Series(best_model.feature_importances_, index=x.columns).sort_values(ascending=False).head(15)
    plt.figure(figsize=(8, 5))
    sns.barplot(x=importances.values, y=importances.index, color="#3572A5")
    plt.title("Top Feature Importances")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=160)
    print("Best params:", search.best_params_)
    print("Accuracy:", report["accuracy"])
    print("Saved outputs to", output_dir)


if __name__ == "__main__":
    main()

