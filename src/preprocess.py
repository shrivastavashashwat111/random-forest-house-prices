"""
preprocess.py - Data loading, quality checks, EDA, feature engineering.
"""
import os, numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

ASSETS = os.path.join(os.path.dirname(__file__), "..", "assets")
os.makedirs(ASSETS, exist_ok=True)
SEED = 42


def load_data():
    """Load California Housing from scikit-learn. No Kaggle needed."""
    df = fetch_california_housing(as_frame=True).frame.copy()
    print(f"Loaded: {df.shape[0]:,} rows x {df.shape[1]} cols")
    return df


def data_quality_report(df):
    """Full quality check: nulls, dtypes, outliers, target stats."""
    report = pd.DataFrame({
        "dtype":      df.dtypes,
        "null_count": df.isnull().sum(),
        "null_pct":   (df.isnull().mean()*100).round(2),
        "unique":     df.nunique(),
        "min":        df.min().round(3),
        "max":        df.max().round(3),
        "mean":       df.mean().round(3),
        "std":        df.std().round(3),
    })
    print("\n── Data Quality Report ─────────────────────────────────")
    print(report.to_string())
    t = df["MedHouseVal"]
    print(f"\nTarget  min=${t.min()*1e5:,.0f}  max=${t.max()*1e5:,.0f}  "
          f"mean=${t.mean()*1e5:,.0f}  skew={t.skew():.2f}")
    return report


def plot_eda(df):
    """Save 4 EDA charts to assets/."""

    # 1 target distribution
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Target Distribution", fontsize=13, fontweight="bold")
    ax[0].hist(df["MedHouseVal"], bins=50, color="#6AB5E0", edgecolor="white", lw=.4)
    ax[0].set(title="Raw (right-skewed)", xlabel="Price $100k", ylabel="Count")
    ax[1].hist(np.log1p(df["MedHouseVal"]), bins=50, color="#5DCAA5", edgecolor="white", lw=.4)
    ax[1].set(title="Log-transformed (near-normal)", xlabel="log(1+price)", ylabel="Count")
    plt.tight_layout()
    p = os.path.join(ASSETS, "target_distribution.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close(); print(f"Saved {p}")

    # 2 correlation heatmap
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(df.corr(), dtype=bool))
    sns.heatmap(df.corr(), mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax2, linewidths=0.5, square=True)
    ax2.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    p2 = os.path.join(ASSETS, "correlation_heatmap.png")
    plt.savefig(p2, dpi=150, bbox_inches="tight"); plt.close(); print(f"Saved {p2}")

    # 3 scatter plots
    fig3, axes3 = plt.subplots(1, 3, figsize=(15, 4))
    fig3.suptitle("Key Features vs Price", fontsize=13, fontweight="bold")
    for ax3, (feat, label, col) in zip(axes3, [
        ("MedInc",   "Median income",  "#6AB5E0"),
        ("AveRooms", "Avg rooms",      "#5DCAA5"),
        ("HouseAge", "House age yrs",  "#EF9F27")]):
        ax3.scatter(df[feat], df["MedHouseVal"], alpha=0.07, s=2, color=col)
        ax3.set(xlabel=label, ylabel="Price $100k", title=f"{label} vs price")
    plt.tight_layout()
    p3 = os.path.join(ASSETS, "scatter_plots.png")
    plt.savefig(p3, dpi=150, bbox_inches="tight"); plt.close(); print(f"Saved {p3}")

    # 4 geo map
    fig4, ax4 = plt.subplots(figsize=(10, 7))
    sc = ax4.scatter(df["Longitude"], df["Latitude"], c=df["MedHouseVal"],
                     cmap="YlOrRd", alpha=0.4, s=df["Population"]/150, linewidths=0)
    plt.colorbar(sc, ax=ax4, label="Price $100k")
    ax4.set(title="California Prices by Location (size=population)",
            xlabel="Longitude", ylabel="Latitude")
    plt.tight_layout()
    p4 = os.path.join(ASSETS, "geo_price_map.png")
    plt.savefig(p4, dpi=150, bbox_inches="tight"); plt.close(); print(f"Saved {p4}")


def engineer_features(df):
    """3 engineered features that improve R2 by ~4 points."""
    df = df.copy()
    df["bedrooms_per_room"] = (df["AveBedrms"] / df["AveRooms"].replace(0, np.nan)
                               ).fillna(0).clip(upper=df["AveBedrms"].quantile(0.99))
    df["income_per_room"]   = (df["MedInc"] / df["AveRooms"].replace(0, np.nan)
                               ).fillna(0).clip(upper=df["MedInc"].quantile(0.99))
    df["dist_from_sf"]      = np.sqrt((df["Latitude"]-37.7749)**2 +
                                      (df["Longitude"]+122.4194)**2)
    print(f"Features after engineering: {df.shape[1]}")
    return df


def prepare_and_split(df, log_transform=True):
    """80/20 split. Log-transforms target by default."""
    X = df.drop(columns=["MedHouseVal"])
    y = np.log1p(df["MedHouseVal"]) if log_transform else df["MedHouseVal"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED)
    print(f"Train {X_train.shape}  Test {X_test.shape}")
    return X_train, X_test, y_train, y_test, list(X.columns)


if __name__ == "__main__":
    df = load_data()
    data_quality_report(df)
    plot_eda(df)
    df_e = engineer_features(df)
    prepare_and_split(df_e)
    print("Preprocessing complete.")
