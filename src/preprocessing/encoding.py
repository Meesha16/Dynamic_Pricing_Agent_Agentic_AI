import pandas as pd 
from sklearn.preprocessing import OneHotEncoder
from src.config.paths import FEATURED_DATA, MODEL_DATA

def save_df(df):
    df.to_csv(MODEL_DATA, index = False)

def combine_data(X,y):
    df = pd.concat([X,y], axis=1)
    return df

def encode(X):
    categorical_columns = get_cat_columns(X)
    X = pd.get_dummies(X, columns = categorical_columns, drop_first = True)
    return X

def get_cat_columns(X):
    cat_columns = X.select_dtypes(include = 'object').columns.tolist()
    return cat_columns

def sepearte_target(df):
    X = df.drop(columns = 'qty')
    y = df['qty']
    return X,y

def feature_selection(df):
    df.drop(columns = ["product_id","total_price"],inplace=True)

def load_csv():
    df = pd.read_csv(FEATURED_DATA)
    return df

def main():
    df = load_csv()
    feature_selection(df)
    X, y = sepearte_target(df)
    X = encode(X)
    df = combine_data(X,y)
    save_df(df)

if __name__ == "__main__":
    main()