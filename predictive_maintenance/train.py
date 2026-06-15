from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split


def make_sensor_data(n=2200, seed=13):
    rng = np.random.default_rng(seed)
    time = np.arange(n)
    load = rng.normal(0.55, 0.12, n).clip(0.2, 0.95)
    drift = np.linspace(0, 1.0, n)
    temperature = 45 + 14 * load + 8 * drift + rng.normal(0, 1.8, n)
    vibration = 0.8 + 0.9 * load + 1.3 * np.maximum(drift - 0.55, 0) + rng.normal(0, 0.12, n)
    current = 8 + 4.2 * load + rng.normal(0, 0.45, n)
    pressure = 3.0 + 0.4 * load - 0.5 * np.maximum(drift - 0.7, 0) + rng.normal(0, 0.08, n)
    risk = 0.04 * temperature + 1.7 * vibration + 0.15 * current - 0.8 * pressure
    warning_threshold, abnormal_threshold = np.quantile(risk, [0.72, 0.9])
    state = np.where(risk > abnormal_threshold, "abnormal", np.where(risk > warning_threshold, "warning", "normal"))
    return pd.DataFrame(
        {
            "time": time,
            "temperature": temperature,
            "vibration": vibration,
            "current": current,
            "pressure": pressure,
            "state": state,
        }
    )


def add_window_features(df, window=12):
    feature_df = df.copy()
    for col in ["temperature", "vibration", "current", "pressure"]:
        feature_df[f"{col}_mean_{window}"] = feature_df[col].rolling(window).mean()
        feature_df[f"{col}_std_{window}"] = feature_df[col].rolling(window).std()
        feature_df[f"{col}_max_{window}"] = feature_df[col].rolling(window).max()
    return feature_df.dropna().reset_index(drop=True)


def main():
    output_dir = Path("outputs/predictive_maintenance")
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = make_sensor_data()
    data = add_window_features(raw)
    raw.to_csv(output_dir / "sensor_demo_raw.csv", index=False)
    data.to_csv(output_dir / "sensor_features.csv", index=False)
    x = data.drop(columns=["time", "state"])
    y = data["state"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=240, random_state=42, class_weight="balanced", min_samples_leaf=2)
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    report = classification_report(y_test, pred, output_dict=True)
    pd.DataFrame(report).transpose().to_csv(output_dir / "classification_report.csv")

    display = ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Greens")
    display.figure_.tight_layout()
    display.figure_.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(display.figure_)

    importances = pd.Series(model.feature_importances_, index=x.columns).sort_values(ascending=False).head(12)
    importances.to_csv(output_dir / "feature_importance.csv")
    print(pd.DataFrame(report).transpose())
    print("Saved outputs to", output_dir)


if __name__ == "__main__":
    main()
