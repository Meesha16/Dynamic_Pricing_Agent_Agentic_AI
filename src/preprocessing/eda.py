import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sb

from src.config.paths import PROCESSED_DATA, EDA_OUTPUT

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(EDA_OUTPUT/filename)
    plt.close()


def product_analysis(df):
    print(f"\nUnique Products: {df['product_id'].nunique()}")
    print(f"\nUnique Categories: {df['product_category_name'].nunique()}")
    print("\nProducts per Category:")
    print(df["product_category_name"].value_counts())

    plt.figure(figsize=(12,6))
    sb.countplot(
        data=df,
        y="product_category_name",
        order=df["product_category_name"].value_counts().index
    )
    plt.title("Products per Category")
    plt.tight_layout()
    plt.savefig(EDA_OUTPUT / "products_per_category.png")
    plt.close()
    print("Done Analysis")

def pricing_analysis(df):
    print(f"\n Avergae Price: {df['unit_price'].mean():.2f}")
    print(f"\n Min Price: {df['unit_price'].min():.2f}")
    print(f"\n Max Price: {df['unit_price'].max():.2f}")
    print(f"\n Median Price: {df['unit_price'].median():.2f}")
    print(f"\n Std Deviation : {df['unit_price'].std():.2f}")
    plt.figure(figsize=(10,6))
    sb.histplot(
        data=df,
        x="unit_price",
        bins=30,
        kde=True
    )
    plt.title("Distribution of Unit Price")
    plt.xlabel("Unit Price")
    plt.ylabel("Frequency")
    save_plot("price_distribution.png")
    #boxplot
    plt.figure(figsize=(8,4))

    sb.boxplot(
        x=df["unit_price"]
    )

    plt.title("Unit Price Boxplot")
    save_plot("price_boxplot.png")
    # histogram
    plt.figure(figsize=(10,6))
    sb.histplot(
        data=df,
        x="lag_price",
        bins=30,
        kde=True
    )

    plt.title("Lag Price Distribution")
    save_plot("lag_price_distribution.png")
    #
    df["price_change"] = df["unit_price"] - df["lag_price"]
    plt.figure(figsize=(10,6))
    sb.histplot(
        data=df,
        x="price_change",
        bins=30,
        kde=True
    )

    plt.title("Price Change Distribution")
    save_plot("price_change_distribution.png")
    print("Pricing Analysis Complete.")

def demand_analysis(df):

    print("\n" + "="*70)
    print("DEMAND ANALYSIS")
    print("="*70)

    print(f"\nAverage Quantity Sold : {df['qty'].mean():.2f}")
    print(f"Minimum Quantity Sold : {df['qty'].min()}")
    print(f"Maximum Quantity Sold : {df['qty'].max()}")
    print(f"Median Quantity Sold  : {df['qty'].median()}")
    plt.figure(figsize=(10,6))
    sb.histplot(
        data=df,
        x="qty",
        bins=25,
        kde=True
    )

    plt.title("Distribution of Quantity Sold")
    plt.xlabel("Quantity Sold")
    plt.ylabel("Frequency")
    save_plot("qty_distribution.png")
    plt.figure(figsize=(10,4))
    sb.boxplot(x=df["qty"])
    plt.title("Quantity Sold Boxplot")
    save_plot("qty_boxplot.png")
    plt.figure(figsize=(10,6))
    sb.scatterplot(
        data=df,
        x="unit_price",
        y="qty"
    )
    plt.title("Unit Price vs Quantity Sold")
    plt.xlabel("Unit Price")
    plt.ylabel("Quantity Sold")
    save_plot("price_vs_qty.png")
    plt.figure(figsize=(10,6))
    sb.scatterplot(
        data=df,
        x="customers",
        y="qty"
    )
    plt.title("Customers vs Quantity Sold")
    save_plot("customers_vs_qty.png")

def correlation_analysis(df):
    numeric_df = df.select_dtypes(include="number")
    plt.figure(figsize=(15,10))
    sb.heatmap(
        numeric_df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )
    plt.title("Correlation Heatmap")
    save_plot("correlation_heatmap.png")

def dataset_overview(df):
    print(f"\nRows: {df.shape[0]}")
    print(f"\nColumns: {df.shape[1]}")
    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nSummary Statistics:")
    print(df.describe(include="all"))
    print("Done Overview")

def load_data():
    df = pd.read_csv(PROCESSED_DATA)
    return df

def main():
    df = load_data()
    #dataset_overview(df)
    #product_analysis(df)
    #pricing_analysis(df)
    demand_analysis(df)
    correlation_analysis(df)

if __name__ == "__main__":
    main()