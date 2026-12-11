import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

YEAR = 2025
OUTPUT = Path("outputs")
FIGURES = OUTPUT / "figures"

OUTPUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

SEASONS = ["Winter", "Spring", "Summer", "Fall"]

# Connect to SQLite database
conn = sqlite3.connect("outputs/air_quality.sqlite")

# Retrieve cleaned data from SQL
air = pd.read_sql_query(
    "SELECT * FROM air_quality",
    conn
)

# Convert date column back to datetime
air["date"] = pd.to_datetime(air["date"])

# Restore seasonal ordering
air["season"] = pd.Categorical(
    air["season"],
    categories=SEASONS,
    ordered=True
)

print("Data successfully loaded from SQLite!")
print(air.head())

###descriptive statistics
def summarize(group_cols):

    result = air.groupby(
        group_cols,
        observed=True
    ).agg(
        expected_days=("concentration", "size"),
        n=("concentration", "count"),
        mean=("concentration", "mean"),
        median=("concentration", "median"),
        std=("concentration", "std"),
        minimum=("concentration", "min"),
        maximum=("concentration", "max")
    ).reset_index()

    result["coverage_pct"] = (
        100 * result["n"] / result["expected_days"]
    )

    return result


# Annual, monthly, and seasonal summaries
annual = summarize(["pollutant", "county", "unit"])

monthly = summarize(
    ["pollutant", "county", "unit", "month"]
)

seasonal = summarize(
    ["pollutant", "county", "unit", "season"]
)


# Export summary tables
for name, table in [
    ("annual", annual),
    ("monthly", monthly),
    ("seasonal", seasonal)
]:
    table.to_csv(
        OUTPUT / f"{name}_summary.csv",
        index=False
    )

# Display annual averages
print("Annual averages:")

print(
    annual[
        ["pollutant", "county", "mean", "n", "unit"]
    ].round(4).to_string(index=False)
)
# Display seasonal averages
print("\nSeasonal averages:")

season_comparison = seasonal.pivot(
    index=["pollutant", "county"],
    columns="season",
    values="mean"
).reindex(columns=SEASONS)

print(season_comparison.round(4).to_string())

###seasonal pattern
# Identify peak and lowest seasons
pattern = pd.DataFrame({

    "peak_season": season_comparison.idxmax(axis=1),

    "lowest_season": season_comparison.idxmin(axis=1),

    "peak_mean": season_comparison.max(axis=1),

    "lowest_mean": season_comparison.min(axis=1)

})


# Calculate annual mean
annual_mean = annual.set_index(
    ["pollutant", "county"]
)["mean"]


# Calculate relative seasonal range
pattern["relative_seasonal_range_pct"] = (
    100 *
    (pattern["peak_mean"] - pattern["lowest_mean"])
    / annual_mean.where(annual_mean > 0)
)


# Export seasonal patterns
pattern.reset_index().to_csv(
    OUTPUT / "seasonal_patterns.csv",
    index=False
)


print("\nSeasonal pattern comparison:")

print(pattern.round(3).to_string())
conn.close()

print("\nSQL database connection closed.")

