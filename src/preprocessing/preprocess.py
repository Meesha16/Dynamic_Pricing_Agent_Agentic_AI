import pandas as pd 
from src.config.paths import RAW_DATA, PROCESSED_DATA

def load_data():
    print("Load Data")
    df = pd.read_csv(RAW_DATA)
    print("Loaded sucessfully\n")
    return df

def inspect_data(df):
    print("Inspecting Data")
    print(f"\nShape: {df.shape}")
    print("Data types:")
    print(df.dtypes)
    print("Missing values")
    print(df.isnull().sum())
    print("Duplicated values")
    print(df.duplicated().sum())
    print("\nSummary Statistics:")
    print(df.describe(include="all"))    

def remove_duplicates(df):
    print("Removing duplicates")
    df.drop_duplicates(inplace=True)

def save_data(df):
    df.to_csv(PROCESSED_DATA, index=False)

def main():

    df = load_data()

    inspect_data(df)

    remove_duplicates(df)

    save_data(df)


if __name__ == "__main__":
    main()




