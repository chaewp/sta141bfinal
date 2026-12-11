from pathlib import Path
import hashlib
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

YEAR = 2025
DATA = Path("../data/Raw Data")
OUTPUT = Path("outputs")
FIGURES = OUTPUT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

COUNTIES = ["Fresno", "Los Angeles", "Sacramento", "San Francisco"]
COUNTY_TOKENS = {name.replace(" ", "").lower(): name for name in COUNTIES}
POLLUTANTS = ["PM2.5", "Ozone"]
FOLDERS = {"PM2.5": DATA / "PM2.5", "Ozone": DATA / "Ozone"}
UNITS = {"PM2.5": "µg/m³", "Ozone": "ppm"}  # verify with original source
SEASONS = ["Winter", "Spring", "Summer", "Fall"]
SEASON_MAP = {12: "Winter", 1: "Winter", 2: "Winter",
              3: "Spring", 4: "Spring", 5: "Spring",
              6: "Summer", 7: "Summer", 8: "Summer",
              9: "Fall", 10: "Fall", 11: "Fall"}
MONTH_COLS = [f"mth{i}" for i in range(1, 13)]
EXPECTED_DAYS = len(pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31"))
sns.set_theme(style="whitegrid", context="notebook")

def clean_file(path, pollutant):
    # Identify county from filename, including the SF ozone file without a year.
    tokens = path.stem.lower().split("_")
    matches = [COUNTY_TOKENS[t] for t in tokens if t in COUNTY_TOKENS]
    if len(matches) != 1:
        raise ValueError(f"Cannot identify one county from {path.name}")
    county = matches[0]

    raw = pd.read_csv(path, nrows=31, dtype=str)
    raw.columns = raw.columns.str.strip()
    if set(raw.columns) != {"dom", *MONTH_COLS}:
        raise ValueError(f"Unexpected columns in {path.name}")
    raw["dom"] = pd.to_numeric(raw["dom"], errors="raise")
    if sorted(raw["dom"].tolist()) != list(range(1, 32)):
        raise ValueError(f"Expected day numbers 1–31 in {path.name}")

    df = raw.melt(id_vars="dom", value_vars=MONTH_COLS,
                  var_name="month_col", value_name="raw_value")
    df["month"] = df["month_col"].str.replace("mth", "", regex=False).astype(int)
    df["date"] = pd.to_datetime(pd.DataFrame({"year": YEAR,
                      "month": df["month"], "day": df["dom"]}), errors="coerce")
    df = df.dropna(subset=["date"]).copy()
    values = df["raw_value"].astype("string").str.strip().replace("", pd.NA)
    df["concentration"] = pd.to_numeric(values, errors="coerce").astype(float)
    unexpected = values.notna() & df["concentration"].isna()
    if unexpected.any():
        raise ValueError(f"Unrecognized values in {path.name}: {values[unexpected].tolist()}")
    df["county"] = county
    df["pollutant"] = pollutant
    df["unit"] = UNITS[pollutant]
    df["year"] = YEAR
    df["season"] = pd.Categorical(df["month"].map(SEASON_MAP),
                                  categories=SEASONS, ordered=True)
    df["source_file"] = path.name
    df["negative_flag"] = df["concentration"] < 0
    if len(df) != EXPECTED_DAYS:
        raise ValueError(f"Unexpected date coverage in {path.name}")
    return df[["date", "year", "month", "season", "county", "pollutant",
               "concentration", "unit", "negative_flag", "source_file"]]

#combine to one file 8->1
frames = []
manifest = []
for pollutant, folder in FOLDERS.items():
    files = sorted(folder.glob("*.csv"))
    if len(files) != 4:
        raise ValueError(f"Expected 4 CSV files in {folder.resolve()}, found {len(files)}")
    for path in files:
        frames.append(clean_file(path, pollutant))
        manifest.append({"file": path.as_posix(),
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})

air = pd.concat(frames, ignore_index=True).sort_values(
    ["pollutant", "county", "date"]).reset_index(drop=True)
assert not air.duplicated(["date", "county", "pollutant"]).any()
assert len(air) == EXPECTED_DAYS * len(COUNTIES) * len(POLLUTANTS)
assert set(air["county"]) == set(COUNTIES)
assert air.groupby(["county", "pollutant"]).size().eq(EXPECTED_DAYS).all()

air.to_csv(OUTPUT / "cleaned_air_quality.csv", index=False)
pd.DataFrame(manifest).to_csv(OUTPUT / "input_manifest.csv", index=False)
print(f"Calendar rows: {len(air):,}; nonmissing: {air.concentration.count():,}")
print(air.head().to_string(index=False))

#data quality & sensitivity check
coverage = air.groupby(["county", "pollutant"], observed=True).agg(
    expected=("concentration", "size"), available=("concentration", "count"),
    negative_readings=("negative_flag", "sum")).reset_index()
coverage["missing"] = coverage["expected"] - coverage["available"]
coverage["coverage_pct"] = 100 * coverage["available"] / coverage["expected"]
coverage.to_csv(OUTPUT / "data_coverage.csv", index=False)
print(coverage.round(2).to_string(index=False))
print("\nFlagged negative measurements:")
print(air.loc[air.negative_flag, ["date", "county", "pollutant", "concentration"]].to_string(index=False))

keys = ["pollutant", "county", "season"]
base = air.groupby(keys, observed=True)["concentration"].mean()
without_neg = air.assign(concentration=air.concentration.mask(air.negative_flag))
alternative = without_neg.groupby(keys, observed=True)["concentration"].mean()
sensitivity = pd.concat([base.rename("mean_all"), alternative.rename("mean_without_negatives")], axis=1)
sensitivity["difference"] = sensitivity.mean_without_negatives - sensitivity.mean_all
sensitivity.to_csv(OUTPUT / "negative_value_sensitivity.csv")

#sql

import sqlite3

# Create SQLite database
conn = sqlite3.connect(
    "outputs/air_quality.sqlite"
)

# Store cleaned data in SQLite
air.to_sql(
    "air_quality",
    conn,
    if_exists="replace",
    index=False
)

print("SQLite database created")

query = """
SELECT
    county,
    pollutant,
    AVG(concentration) AS average_concentration
FROM air_quality
GROUP BY county, pollutant;
"""

result = pd.read_sql_query(query, conn)
print(result.to_string(index=False))

conn.close()
print("Database connection closed.")