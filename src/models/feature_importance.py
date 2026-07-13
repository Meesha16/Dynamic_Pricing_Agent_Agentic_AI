import pandas as pd 
import joblib
import matplotlib.pyplot as plt

from src.config.paths import (MODEL_DATA, XGBOOST_MODEL, MODEL_OUTPUT)

def plot_importance(importance):
    plt.figure(figsize=(10,8))
    top = importance.head(15)
    plt.barh(top["Feature"],top["Importance"])
    plt.gca().invert_yaxis()
    plt.title("Top 15 Important Features")
    plt.tight_layout()
    plt.savefig(MODEL_OUTPUT / "feature_importance.png")
    plt.close()
    print("Feature importance saved.")

def print_top_features(importance):
    print()
    print(importance.head(15))

def get_feature_importance(model, X):
    importance = pd.DataFrame({"Feature": X.columns,"Importance": model.feature_importances_})
    importance = importance.sort_values(by="Importance",ascending=False)
    return importance

def load_model():
    return joblib.load(XGBOOST_MODEL)

def load_data():
    df = pd.read_csv(MODEL_DATA)
    X = df.drop(columns=['qty'])
    return X

def main():
    model = load_model()
    X = load_data()
    importance = get_feature_importance(model,X)
    print_top_features(importance)
    plot_importance(importance)
    print(importance[importance["Feature"].str.contains("price")])

if __name__ == "__main__":
    main()


    

