import pandas as pd
from sklearn.model_selection import train_test_split
from src.config.paths import MODEL_DATA

def print_shapes( X_train,X_test,y_train,y_test):
    print()
    print(f"X Train : {X_train.shape}")
    print(f"X Test  : {X_test.shape}")
    print(f"y Train : {y_train.shape}")
    print(f"y Test  : {y_test.shape}")

def train_test_features(X,y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state=42)
    return X_train, y_train, X_test, y_test

def split_features(df):
    X = df.drop(columns=["qty"])
    y = df["qty"]
    return X, y

def load_csv():
    return pd.read_csv(MODEL_DATA)

def main():
    df = load_csv()
    X, y = split_features(df)
    X_train, y_train, X_test, y_test = train_test_features(X,y)
    #print_shapes( X_train,X_test,y_train,y_test)


if __name__ == '__main__':
    main()