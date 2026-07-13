import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from src.config.paths import MODEL_DATA, RANDOM_FOREST_MODEL, XGBOOST_MODEL
from src.models.train_test_split import load_csv, train_test_features, split_features

def save_model(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"Saved model to {path}")

def print_results(name, mae, rmse, r2):
    print(name)
    print(f"MAE  : {mae:.3f}")
    print(f"RMSE : {rmse:.3f}")
    print(f"R²   : {r2:.3f}")

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2= r2_score(y_test, predictions)
    return mae, rmse, r2

def train_xg(X_train, y_train):
    model = XGBRegressor(n_estimators = 300, learning_rate = 0.5, max_depth =6, random_state = 42)
    model.fit(X_train, y_train)
    return model

def train_rf(X_train, y_train):
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    return model

def train_lr(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def main():
    df = load_csv()
    X, y = split_features(df)
    X_train, y_train, X_test, y_test = train_test_features(X, y)
    lr = train_lr(X_train,y_train)
    rf = train_rf(X_train,y_train)
    xgb = train_xg(X_train,y_train)
    models = {"Linear Regression": lr,"Random Forest": rf,"XGBoost": xgb}
    best_model = None
    best_r2 = float("-inf")
    for name, model in models.items():
        mae, rmse, r2 = evaluate_model( model, X_test,y_test)
        print_results(name, mae,rmse,r2)
    save_model(rf, RANDOM_FOREST_MODEL)
    save_model(xgb, XGBOOST_MODEL)

if __name__ == "__main__":
    main()

