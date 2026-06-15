from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_demo_data(n=900, seed=7):
    rng = np.random.default_rng(seed)
    brands = np.array(["Apex", "Nova", "Mecha", "Orion", "Lite"])
    categories = np.array(["phone", "headset", "camera", "watch"])
    brand = rng.choice(brands, n)
    category = rng.choice(categories, n)
    rating = np.round(rng.normal(4.2, 0.35, n).clip(2.8, 5.0), 1)
    sales = rng.lognormal(mean=6.0, sigma=0.8, size=n).astype(int)
    keyword_premium = rng.binomial(1, 0.28, n)
    category_base = pd.Series(category).map({"phone": 1800, "headset": 280, "camera": 1300, "watch": 850}).to_numpy()
    brand_delta = pd.Series(brand).map({"Apex": 500, "Nova": 260, "Mecha": 120, "Orion": 360, "Lite": -120}).to_numpy()
    price = category_base + brand_delta + rating * 140 + keyword_premium * 420 + np.log1p(sales) * 35 + rng.normal(0, 130, n)
    return pd.DataFrame(
        {
            "brand": brand,
            "category": category,
            "rating": rating,
            "sales": sales,
            "has_premium_keyword": keyword_premium,
            "price": price.round(2),
        }
    )


def main():
    output_dir = Path("outputs/product_price_prediction")
    output_dir.mkdir(parents=True, exist_ok=True)
    df = make_demo_data()
    df.to_csv(output_dir / "demo_products.csv", index=False)
    x = df.drop(columns=["price"])
    y = df["price"]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    categorical = ["brand", "category"]
    numeric = ["rating", "sales", "has_premium_keyword"]
    preprocessor = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", StandardScaler(), numeric),
        ]
    )
    model = Pipeline(
        [
            ("preprocess", preprocessor),
            ("model", RandomForestRegressor(n_estimators=220, random_state=42, min_samples_leaf=2)),
        ]
    )
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    metrics = {"mae": mean_absolute_error(y_test, pred), "r2": r2_score(y_test, pred)}
    pd.Series(metrics).to_csv(output_dir / "metrics.csv")

    plt.figure(figsize=(6, 5))
    plt.scatter(y_test, pred, s=18, alpha=0.65)
    lo, hi = y_test.min(), y_test.max()
    plt.plot([lo, hi], [lo, hi], color="black", linewidth=1)
    plt.xlabel("Actual price")
    plt.ylabel("Predicted price")
    plt.title("Product Price Prediction")
    plt.tight_layout()
    plt.savefig(output_dir / "prediction_scatter.png", dpi=160)
    print(metrics)
    print("Saved outputs to", output_dir)


if __name__ == "__main__":
    main()

