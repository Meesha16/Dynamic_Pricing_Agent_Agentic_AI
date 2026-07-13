import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.agents.constraint_agent import check_constraints
from src.config.paths import MODEL_DATA, XGBOOST_MODEL


def load_model():
    return joblib.load(XGBOOST_MODEL)

def load_data():
    df = pd.read_csv(MODEL_DATA)

    # Model was trained without qty
    X = df.drop(columns=["qty"])

    return X


def get_product(df, index=0):
    return df.iloc[index].copy()


def generate_prices(current_price):
    minimum = current_price * 0.8
    maximum = current_price * 1.2

    return np.arange(minimum, maximum + 0.01, 2)


def update_features(product, new_price):

    product = product.copy()

    product["unit_price"] = new_price

    product["price_gap"] = (
        new_price - product["avg_comp_price"]
    )

    product["price_gap_percentage"] = (
        product["price_gap"]
        / product["avg_comp_price"]
    ) * 100

    product["price_change"] = (
        new_price - product["lag_price"]
    )

    product["price_change_percentage"] = (
        product["price_change"]
        / product["lag_price"]
    ) * 100

    product["premium_over_cheapest"] = (
        new_price - product["min_comp_price"]
    )

    return product

def predict_demand(model, product):
    prediction = model.predict(pd.DataFrame([product]))[0]
    return max(0.0, prediction)

def calculate_revenue(price, demand):
    return price * demand


def optimize_price(model, product):

    current_price = product["unit_price"]

    candidate_prices = generate_prices(current_price)

    results = []

    for price in candidate_prices:

        # Update all dependent features
        temp = update_features(product, price)

        # Predict demand using XGBoost
        demand = predict_demand(model, temp)

        # Calculate revenue
        revenue = calculate_revenue(price, demand)

        # Check business constraints
        valid, reasons = check_constraints(
            product=temp,
            candidate_price=price,
            predicted_demand=demand
        )

        print(f"Testing Price : {price:.2f}")
        print(f"Predicted Demand : {demand:.3f}")
        print(f"Revenue : {revenue:.2f}")
        print(f"Valid : {valid}")

        if not valid:
            print("Rejected:", reasons)
            continue

        results.append(
            {
                "Price": price,
                "Demand": demand,
                "Revenue": revenue
            }
        )

    return pd.DataFrame(results)


def main():
    df = pd.read_csv(MODEL_DATA)

    # Find the product with the highest historical demand
    best_index = df["qty"].idxmax()

    print(f"Testing row: {best_index}")
    print(df.loc[best_index, ["qty", "unit_price"]])

    X = df.drop(columns=["qty"])

    product = X.iloc[best_index].copy()

    model = load_model()
    print("\n==============================")
    print("ORIGINAL PRODUCT")
    print("==============================")

    print(
        product[
            [
                "unit_price",
                "lag_price",
                "avg_comp_price",
                "price_gap",
                "price_gap_percentage",
                "price_change",
                "price_change_percentage",
                "premium_over_cheapest",
            ]
        ]
    )
    print("Selected Index:", product.name)
    print("Unit Price:", product["unit_price"])
    print("Model Prediction:", predict_demand(model, product))
    results = optimize_price(model, product)

    print("\n==============================")
    print("ALL RESULTS")
    print("==============================")

    print(results)

    best = results.loc[results["Revenue"].idxmax()]

    print("\n==============================")
    print("BEST RECOMMENDATION")
    print("==============================")

    print(best)

    plt.figure(figsize=(8, 5))
    plt.plot(results["Price"], results["Revenue"], marker="o")
    plt.title("Revenue vs Price")
    plt.xlabel("Price")
    plt.ylabel("Revenue")
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(results["Price"], results["Demand"], marker="o")
    plt.title("Demand vs Price")
    plt.xlabel("Price")
    plt.ylabel("Predicted Demand")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()