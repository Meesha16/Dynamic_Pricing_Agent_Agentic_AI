import pandas as pd 
from src.config.paths import PROCESSED_DATA, FEATURED_DATA

def save_data(df):
    df.to_csv(FEATURED_DATA,index=False)
    print("Saved CSV")

def premium_over_cheapest(df):
    df["premium_over_cheapest"] = (df["unit_price"] - df["min_comp_price"])
    return df

def cheapest_competitor(df):
    df['min_comp_price'] = (df[['comp_1','comp_2','comp_3']].min(axis=1))
    return df

def competitor_price_spread(df):
    df["competitor_price_spread"] = (df[["comp_1", "comp_2", "comp_3"]].std(axis=1))
    return df

def price_change_percentage(df):
    print("Entered price_change percentage")
    df['price_change_percentage'] = ((df['unit_price']-df['lag_price'])/df['lag_price']) * 100
    return df

def price_change(df):
    print("Entered price change")
    df['price_change'] = (df['unit_price']-df['lag_price'])
    return df

def price_gap_percentage(df):
    print("Entered price gap percentage")
    df['price_gap_percentage'] = ((df['unit_price']-df['avg_comp_price']) / df['avg_comp_price']) * 100
    return df

def price_gap(df):
    print("Entered price gap")
    df["price_gap"] = (df["unit_price"] -df['avg_comp_price'])
    return df

def competitor_features(df):
    print("Entered competitor features")
    df['avg_comp_price'] = (df[["comp_1","comp_2","comp_3"]].mean(axis=1))
    return df

def load_data():
    print("Load data")
    df = pd.read_csv(PROCESSED_DATA)
    return df

def main():
    df = load_data()
    df = competitor_features(df)
    df = price_gap(df)
    df = price_gap_percentage(df)
    df = price_change(df)
    df = price_change_percentage(df)
    df = competitor_price_spread(df)
    df = cheapest_competitor(df)
    df = premium_over_cheapest(df)
    save_data(df)

if __name__ == "__main__":
    main()
