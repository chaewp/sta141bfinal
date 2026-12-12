import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

YEAR = 2025

OUTPUT = Path("outputs")
FIGURES = OUTPUT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

COUNTIES = [
    "Fresno",
    "Los Angeles",
    "Sacramento",
    "San Francisco"
]

POLLUTANTS = ["PM2.5", "Ozone"]

UNITS = {
    "PM2.5": "µg/m³",
    "Ozone": "ppm"
}

SEASONS = ["Winter", "Spring", "Summer", "Fall"]

sns.set_theme(style="whitegrid", context="notebook")

# Load data from SQLite
conn = sqlite3.connect("outputs/air_quality.sqlite")

air = pd.read_sql_query(
    "SELECT * FROM air_quality",
    conn
)

air["date"] = pd.to_datetime(air["date"])

air["season"] = pd.Categorical(
    air["season"],
    categories=SEASONS,
    ordered=True
)
conn.close()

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


# Create summary tables
annual = summarize(
    ["pollutant", "county", "unit"]
)

monthly = summarize(
    ["pollutant", "county", "unit", "month"]
)

seasonal = summarize(
    ["pollutant", "county", "unit", "season"]
)

def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

# Figure 1: annual average by county, separate pollutant panels.
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, pollutant in zip(axes, POLLUTANTS):
    subset = annual[annual.pollutant == pollutant].set_index("county").reindex(COUNTIES)
    ax.bar(subset.index, subset["mean"])
    ax.set_title(pollutant)
    ax.set_ylabel(f"Mean daily concentration ({UNITS[pollutant]})")
    ax.tick_params(axis="x", rotation=25)
    ax.set_ylim(bottom=0)
fig.suptitle(f"Figure 1. Annual mean of daily concentrations, {YEAR}")
save_figure(fig, "01_annual_comparison.png")

# Figure 2: monthly averages with county lines, separate y scales.
fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
for ax, pollutant in zip(axes, POLLUTANTS):
    for county in COUNTIES:
        d = monthly[(monthly.pollutant == pollutant) & (monthly.county == county)].sort_values("month")
        ax.plot(d.month, d["mean"], marker="o", label=county)
    ax.set_title(pollutant)
    ax.set_ylabel(f"Mean ({UNITS[pollutant]})")
    ax.legend(ncol=2)
axes[-1].set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
axes[-1].set_xlabel("Month")
fig.suptitle(f"Figure 2. Monthly mean concentrations, {YEAR}")
save_figure(fig, "02_monthly_trends.png")

# Figure 3: seasonal means, grouped bars.
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, pollutant in zip(axes, POLLUTANTS):
    subset = seasonal[seasonal.pollutant == pollutant]
    sns.barplot(data=subset, x="season", y="mean", hue="county",
                order=SEASONS, hue_order=COUNTIES, errorbar=None, ax=ax)
    ax.set_title(pollutant)
    ax.set_ylabel(f"Mean ({UNITS[pollutant]})")
    ax.set_xlabel("Season")
    ax.legend(title="County", fontsize=8)
fig.suptitle(f"Figure 3. Seasonal mean concentrations, {YEAR}")
save_figure(fig, "03_seasonal_means.png")

# Figure 4: daily concentration distributions, four counties per season.
fig, axes = plt.subplots(2, 1, figsize=(13, 10))
for ax, pollutant in zip(axes, POLLUTANTS):
    sns.boxplot(data=air[air.pollutant == pollutant], x="season", y="concentration",
                hue="county", order=SEASONS, hue_order=COUNTIES, ax=ax)
    ax.set_title(pollutant)
    ax.set_ylabel(f"Daily concentration ({UNITS[pollutant]})")
    ax.set_xlabel("Season")
    ax.legend(title="County", ncol=2, fontsize=9)
fig.suptitle(f"Figure 4. Daily concentration distributions by season, {YEAR}")
save_figure(fig, "04_seasonal_boxplots.png")
#%%
# Figure 5: heatmaps (independent color scales and units).
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, pollutant in zip(axes, POLLUTANTS):
    table = seasonal[seasonal.pollutant == pollutant].pivot(index="county", columns="season", values="mean")
    table = table.reindex(index=COUNTIES, columns=SEASONS)
    sns.heatmap(table, annot=True, fmt=".2f" if pollutant == "PM2.5" else ".3f",
                cmap="YlOrRd", cbar_kws={"label": UNITS[pollutant]}, ax=ax)
    ax.set_title(pollutant)
    ax.set_xlabel("Season")
    ax.set_ylabel("")
fig.suptitle(f"Figure 5. Seasonal concentration heatmaps, {YEAR}")
save_figure(fig, "05_seasonal_heatmaps.png")

# Figure 6: directly compare relative seasonal patterns within each county.
relative = seasonal.merge(annual[["pollutant", "county", "mean"]].rename(columns={"mean": "annual_mean"}),
                          on=["pollutant", "county"], validate="many_to_one")
relative["relative_index"] = 100 * relative["mean"] / relative.annual_mean.where(relative.annual_mean > 0)
relative.to_csv(OUTPUT / "relative_seasonal_index.csv", index=False)
fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
for ax, county in zip(axes.flat, COUNTIES):
    for pollutant in POLLUTANTS:
        d = relative[(relative.county == county) & (relative.pollutant == pollutant)].set_index("season").reindex(SEASONS)
        ax.plot(SEASONS, d.relative_index, marker="o", label=pollutant)
    ax.axhline(100, linestyle="--", color="gray", linewidth=1)
    ax.set_title(county)
    ax.set_ylabel("Relative concentration (annual mean = 100)")
    ax.legend()
fig.suptitle(f"Figure 6. Relative seasonal patterns of PM2.5 and ozone, {YEAR}")
save_figure(fig, "06_relative_seasonal_patterns.png")
