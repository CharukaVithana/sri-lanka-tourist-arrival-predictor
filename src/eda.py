"""
Step 3: Exploratory Data Analysis (EDA)
---------------------------------------
Reads the cleaned tourist arrivals dataset, prints key summary statistics,
and saves clear, publication-ready charts to outputs/figures/ for the
project report, README, and 3-minute viva presentation.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = PROJECT_ROOT / "data" / "processed" / "cleaned_tourist_arrivals.csv"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

    df = pd.read_csv(DATA_CSV, parse_dates=["date"])

    print("=== EXPLORATORY DATA ANALYSIS (EDA) SUMMARY ===\n")
    print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print("\nDescriptive statistics for 'arrivals':")
    print(df["arrivals"].describe().round(2).to_string())
    print(f"\nSkewness of 'arrivals': {df['arrivals'].skew():.2f}")
    print(f"Rows with arrivals == 0: {(df['arrivals'] == 0).sum():,} ({(df['arrivals'] == 0).mean() * 100:.1f}%)")
    print(f"Rows with arrivals <= 10: {(df['arrivals'] <= 10).sum():,} ({(df['arrivals'] <= 10).mean() * 100:.1f}%)")

    # 1. Total arrivals by year (highlighting 2026 is Jan-Nov only)
    yearly = df.groupby("year")["arrivals"].sum()
    print("\nTotal arrivals by year:")
    for y, total in yearly.items():
        note = " (Jan-Nov only)" if y == 2026 else " (Full year)"
        print(f"  {y}: {total:,}{note}")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    labels = [f"{y}\n(Jan-Nov)" if y == 2026 else str(y) for y in yearly.index]
    colors = ["#2E86AB", "#2E86AB", "#2E86AB", "#F18F01"]
    bars = ax.bar(labels, yearly.values, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_title("Total Tourist Arrivals to Sri Lanka by Year (2023–2026)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Total Tourist Arrivals")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    for bar, val in zip(bars, yearly.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 35000, f"{int(val):,}", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylim(0, yearly.max() * 1.15)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_yearly_total_arrivals.png", dpi=150)
    plt.close()

    # 2. Monthly total arrivals timeline (Jan 2023 - Nov 2026)
    monthly_ts = df.groupby("date")["arrivals"].sum().sort_index()
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.plot(monthly_ts.index, monthly_ts.values, marker="o", linewidth=2.2, color="#1D3557")
    ax.fill_between(monthly_ts.index, monthly_ts.values, alpha=0.12, color="#457B9D")
    ax.set_title("Monthly Total Tourist Arrivals to Sri Lanka (Jan 2023 – Nov 2026)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Tourist Arrivals")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_monthly_arrivals_trend.png", dpi=150)
    plt.close()

    # 3. Seasonality comparison by year (line per year)
    season = df.groupby(["year", "month"])["arrivals"].sum().unstack(level=0)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    palette = {2023: "#6C757D", 2024: "#2A9D8F", 2025: "#264653", 2026: "#E76F51"}
    for y in season.columns:
        ax.plot(MONTH_ORDER, season[y].reindex(range(1, 13)).values, marker="o", linewidth=2.2, label=str(y), color=palette[y])
    ax.set_title("Monthly Seasonality Pattern by Year (2023–2026)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Tourist Arrivals")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.legend(title="Year")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_monthly_seasonality_by_year.png", dpi=150)
    plt.close()

    # 4. Top 10 source countries (total arrivals 2023 - Nov 2026)
    top10 = df.groupby("country")["arrivals"].sum().sort_values(ascending=False).head(10)
    print("\nTop 10 source countries (Jan 2023 - Nov 2026):")
    total_all = df["arrivals"].sum()
    for rank, (country, val) in enumerate(top10.items(), start=1):
        print(f"  {rank:2d}. {country:22s}: {val:,} ({val / total_all * 100:.1f}%)")
    print(f"Top 10 share of all arrivals: {top10.sum() / total_all * 100:.1f}%")

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    top10_rev = top10.sort_values(ascending=True)
    bars = ax.barh(top10_rev.index, top10_rev.values, color="#457B9D", edgecolor="black", linewidth=0.5)
    ax.set_title("Top 10 Tourist Source Countries for Sri Lanka (Jan 2023 – Nov 2026)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Cumulative Tourist Arrivals")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    for bar, val in zip(bars, top10_rev.values):
        ax.text(val + 18000, bar.get_y() + bar.get_height() / 2, f"{int(val):,}", va="center", fontsize=9)
    ax.set_xlim(0, top10_rev.max() * 1.18)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_top10_countries.png", dpi=150)
    plt.close()

    # 5. Different seasonality across top 5 countries (shows why country x month matters!)
    top5_names = top10.head(5).index.tolist()
    top5_season = (
        df[df["country"].isin(top5_names)]
        .groupby(["country", "month"])["arrivals"]
        .mean()
        .unstack(level=0)
    )
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for country in top5_names:
        ax.plot(MONTH_ORDER, top5_season[country].values, marker="o", linewidth=2, label=country)
    ax.set_title("Average Monthly Arrivals for Top 5 Countries (Different Peak Seasons)", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Monthly Arrivals")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.legend(title="Country")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_top5_country_seasonality.png", dpi=150)
    plt.close()

    # 6. Skewness visualization: raw arrivals vs log1p(arrivals)
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].hist(df["arrivals"], bins=50, color="#E76F51", edgecolor="white")
    axes[0].set_title("Distribution of Monthly Arrivals (Raw — Heavily Skewed)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Arrivals")
    axes[0].set_ylabel("Number of Country-Month Records")

    axes[1].hist(np.log1p(df["arrivals"]), bins=40, color="#2A9D8F", edgecolor="white")
    axes[1].set_title("Distribution After log1p(arrivals) Transform", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("log1p(Arrivals)")
    axes[1].set_ylabel("Number of Country-Month Records")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_arrivals_distribution.png", dpi=150)
    plt.close()

    print(f"\nSaved 6 EDA charts to: {FIG_DIR}")


if __name__ == "__main__":
    main()
