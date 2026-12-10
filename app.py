#!/usr/bin/env python
# coding: utf-8

# # 🌪️ Tornado Alley in motion — a KDD analysis of 73 years of U.S. tornadoes (1950-2022)
# 
# **Programming for Data Science — Final project** · ESILV · Instructor: Walid KHERIJI
# 
# **Team members**
# - Vianney ROBERT
# - Lavinia ZOLZETTICH
# - Simon LECLERCQ
# - Yohann BADUY
# 
# **GitHub repository:** https://github.com/vianneyyyyyy/tornado-kdd
# 
# **Main dataset:** *U.S. Tornadoes 1950-2022*, NOAA Storm Prediction Center (SPC) Severe Weather Database, CSV version published by the TidyTuesday project (2023-05-16).
# **External dataset (bonus):** *U.S. state areas and populations* (U.S. Census Bureau figures, `jakevdp/data-USstates` repository).

# ## 1. Project overview
# 
# ### 1.1 What is this dataset about? (human-readable description)
# 
# Every time a tornado touches the ground in the United States, the **National Weather Service** surveys the damage and records it in the **Storm Prediction Center (SPC) database**. This file contains **every recorded tornado from January 1950 to December 2022, about 68,700 rows**.
# 
# Each row is **one tornado (or one state segment of a tornado that crossed a state border)** and answers three questions, which makes the dataset **multidimensional**:
# 
# | Dimension | Question | Columns |
# |---|---|---|
# | ⏱️ **Temporal** | *When* did it happen? | `yr`, `mo`, `dy`, `date`, `time` (local time), `datetime_utc` |
# | 🌍 **Spatial** | *Where* did it happen? | `st` (state), `slat`/`slon` (touchdown point), `elat`/`elon` (lift-off point) |
# | 📊 **Analytical** | *What* was it like? | `mag` (F/EF intensity 0-5), `inj` (injuries), `fat` (fatalities), `loss` (property loss, USD), `len` (track length, miles), `wid` (width, yards) |
# 
# The **EF (Enhanced Fujita) scale**, which replaced the F scale in 2007, rates a tornado from **EF0** (light damage, winds under about 135 km/h) to **EF5** (total destruction, winds over 320 km/h). EF2 and above are called *significant* tornadoes, and EF4-EF5 are called *violent* tornadoes.
# 
# ### 1.2 Why this dataset?
# Tornadoes kill about 70 people a year in the U.S. on average. Weather scientists are debating whether the hotspot is moving: *Tornado Alley* (Texas → Oklahoma → Kansas) versus *Dixie Alley* (Mississippi → Alabama → Tennessee). This dataset lets us test that question with data.
# 
# ### 1.3 KDD process followed (Fayyad et al., 1996)
# 1. **Selection**: load the NOAA dataset and an external Census dataset.
# 2. **Pre-processing**: handle missing and placeholder values, remove duplicated multi-state segments.
# 3. **Transformation**: derive season, time of day, region, intensity class and casualty flags.
# 4. **Data mining**: (Q1) grouping queries · (Q2) frequent pattern mining (Apriori) · (Q3) time-series forecasting (SARIMA / Holt-Winters) · (Q4) spatial clustering (DBSCAN with haversine distance).
# 5. **Interpretation / evaluation**: indicators, metrics and an interactive **Dash dashboard**.

# ### 1.4 Data dictionary (original columns)
# 
# | Column | Meaning | Column | Meaning |
# |---|---|---|---|
# | `om` | Tornado number (ID within a year) | `slat`, `slon` | Starting latitude / longitude |
# | `yr`, `mo`, `dy` | Year, month, day | `elat`, `elon` | Ending latitude / longitude (0 = unknown) |
# | `date`, `time` | Local date and time (CST) | `len` | Track length (miles) |
# | `tz` | Time zone | `wid` | Track width (yards) |
# | `datetime_utc` | Date-time in UTC | `ns` | Number of states crossed |
# | `st`, `stf` | State abbreviation / state FIPS code | `sn` | 1 = full track (or single-state), 0 = state segment |
# | `mag` | F/EF magnitude (0-5; missing = unrated "EF-U") | `f1`…`f4` | County FIPS codes crossed |
# | `inj`, `fat` | Injuries, fatalities | `fc` | True if the magnitude was estimated/modified |
# | `loss` | Property loss (USD, missing = not reported) | | |

# ## 2. Libraries and global settings

# In[1]:


# ---- Data manipulation ----
import os                                   # file paths
import numpy as np                          # numerical computations
import pandas as pd                         # dataframes (main data structure of the project)

# ---- Visualisation ----
import plotly.express as px                 # high-level interactive charts
import plotly.graph_objects as go           # low-level interactive charts (forecast bands, maps)
import plotly.io as pio                     # renderer configuration
from IPython.display import display, Markdown   # pretty display of dataframes / text in the notebook

# ---- Data mining ----
from mlxtend.preprocessing import TransactionEncoder        # one-hot encoding of transactions
from mlxtend.frequent_patterns import apriori, association_rules   # frequent pattern mining
from statsmodels.tsa.statespace.sarimax import SARIMAX       # seasonal ARIMA forecasting
from statsmodels.tsa.holtwinters import ExponentialSmoothing # Holt-Winters forecasting
from statsmodels.tsa.seasonal import seasonal_decompose      # trend / seasonality decomposition
from sklearn.cluster import DBSCAN                           # density-based spatial clustering
from sklearn.neighbors import NearestNeighbors               # k-distance graph to choose eps
from sklearn.metrics import silhouette_score                 # cluster quality

# ---- Dashboard ----
from dash import Dash, dcc, html, dash_table, Input, Output  # Plotly Dash web dashboard

import warnings
warnings.filterwarnings("ignore")          # hide convergence warnings of statsmodels for readability

# ---- Global constants (paths, team, display) ----
DATA_DIR = "data"                                  # folder containing the CSV files
RESULTS_DIR = "results"                            # folder where figures / dashboard export are saved
TORNADO_FILE = os.path.join(DATA_DIR, "tornados.csv.gz")   # gzip-compressed CSV (read directly by pandas)
TEAM = ["Vianney ROBERT", "Lavinia ZOLZETTICH", "Simon LECLERCQ", "Yohann BADUY"]
DATASET_NAME = "U.S. Tornadoes 1950-2022 — NOAA Storm Prediction Center"
EARTH_RADIUS_KM = 6371.0                           # used to convert haversine distances (radians -> km)
pio.renderers.default = os.environ.get("PLOTLY_RENDERER", "notebook_connected")  # interactive charts in Jupyter
pio.templates.default = "plotly_white"             # clean chart style
pd.set_option("display.max_columns", 40)           # show all columns when displaying dataframes


# ## 3. Function definitions
# 
# All the methods are implemented as **documented functions** (name, input, output). They are **all called from the `main()` function at the end of the notebook** (section 5), which also launches the dashboard.
# 
# ### 3.1 Step 1 — Data selection and loading

# In[2]:


# Function for reading the tornado CSV file
# Input:  file_path (str) - path to the NOAA SPC tornado CSV file (plain or .gz)
# Output: a pandas DataFrame with one row per tornado (or per state segment)
def load_data(file_path):
    df = pd.read_csv(file_path)                     # read the CSV into a DataFrame (column types inferred)
    df["date"] = pd.to_datetime(df["date"])         # local date as a real datetime (needed for time series)
    df["datetime_utc"] = pd.to_datetime(df["datetime_utc"], utc=True)  # UTC timestamp as datetime
    return df


# Function for loading and merging the external Census dataset (bonus dataset)
# Input:  data_dir (str) - folder containing state-areas.csv, state-abbrevs.csv, state-population.csv
#         pop_year (int) - year of the population figures to keep (latest available = 2013)
# Output: DataFrame indexed by state abbreviation with columns state_name, area_km2, population
def load_external_data(data_dir, pop_year=2013):
    areas = pd.read_csv(os.path.join(data_dir, "state-areas.csv"))        # state name -> area in sq. miles
    abbrevs = pd.read_csv(os.path.join(data_dir, "state-abbrevs.csv"))    # state name -> abbreviation
    pop = pd.read_csv(os.path.join(data_dir, "state-population.csv"))     # abbreviation -> population per year/age
    areas.columns = ["state_name", "area_sq_mi"]                          # simpler column names
    abbrevs.columns = ["state_name", "st"]
    ext = abbrevs.merge(areas, on="state_name", how="left")               # join names, abbreviations and areas
    ext["area_km2"] = ext["area_sq_mi"] * 2.58999                         # convert square miles to km²
    pop = pop[(pop["ages"] == "total") & (pop["year"] == pop_year)]       # keep total population of one year
    pop = pop.rename(columns={"state/region": "st"})[["st", "population"]]
    ext = ext.merge(pop, on="st", how="left")                             # add population
    return ext.set_index("st")[["state_name", "area_km2", "population"]]


# ### 3.2 Step 1 bis — Data exploration (summarisation)
# 
# `explore_data` produces the summary required by the instructions: **number of rows and columns, data type of each column, number (and %) of missing values per column, and the range of values of each variable** (min/max for numeric and date columns, number of distinct values and examples for text columns).
# 
# > ⚠️ In this dataset some missing values are **hidden as zeros**: `elat`/`elon = 0` means *end point unknown* (a tornado cannot end at latitude 0). `explore_data` therefore also counts these *placeholder zeros*.

# In[3]:


# Function that summarises the dataset (shape, dtypes, missing values, ranges)
# Input:  df (DataFrame) - raw tornado data
# Output: tuple (shape, summary) where shape = (n_rows, n_cols) and summary is a DataFrame
#         with one row per column: dtype, n_missing, pct_missing, n_unique, min, max / examples
def explore_data(df):
    rows = []
    for col in df.columns:                                   # loop over every column
        s = df[col]
        info = {"column": col,
                "dtype": str(s.dtype),                       # data type
                "n_missing": int(s.isna().sum()),            # number of missing values
                "pct_missing": round(100 * s.isna().mean(), 2),
                "n_unique": int(s.nunique())}                # number of distinct values
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            info["min"], info["max"] = s.min(), s.max()      # numeric range
        elif pd.api.types.is_datetime64_any_dtype(s):
            info["min"], info["max"] = s.min(), s.max()      # date range
        else:                                                # text / boolean: show a few example values
            info["min"] = info["max"] = None
            info["examples"] = ", ".join(map(str, s.dropna().unique()[:5]))
        rows.append(info)
    summary = pd.DataFrame(rows).set_index("column")
    # hidden missing values: coordinates equal to 0 mean "unknown end point"
    summary["placeholder_zeros"] = [int((df[c] == 0).sum()) if c in ("elat", "elon") else 0 for c in df.columns]
    return df.shape, summary


# Function that plots the percentage of missing values per column
# Input:  summary (DataFrame) - output of explore_data
# Output: plotly Figure (bar chart)
def plot_missing_values(summary):
    miss = summary[(summary["n_missing"] > 0) | (summary["placeholder_zeros"] > 0)].copy()
    miss["missing (NaN)"] = miss["n_missing"]                 # true NaN values
    miss["placeholder 0"] = miss["placeholder_zeros"]         # zeros meaning "unknown"
    fig = px.bar(miss.reset_index(), x="column", y=["missing (NaN)", "placeholder 0"],
                 title="Missing values per column (NaN and placeholder zeros)",
                 labels={"value": "number of rows", "variable": "type"})
    return fig


# ### 3.3 Step 2 — Pre-processing and transformation
# 
# **Decisions (documented as required):**
# 
# | Decision | Reason |
# |---|---|
# | Keep only rows with `sn == 1` | Tornadoes crossing several states appear **once as a full track (`sn=1`) and once per state segment (`sn=0`)**. Keeping `sn=0` would count the same tornado twice. |
# | `elat`/`elon == 0` → `NaN` | 0 is a placeholder for an unknown end point, not a real coordinate. |
# | `mag` missing → class **"Unknown"** (kept) | Since 2016 some tornadoes are rated *EF-Unknown* (no damage to rate). They are real tornadoes, so we keep them for counts and exclude them only from intensity statistics. |
# | `loss` missing → kept as `NaN` | Missing loss means *not reported*, not zero. Sums ignore NaN, and we never present the loss as exhaustive. |
# | Drop `stf`, `f1`-`f4`, `ns`, `sn`, `tz`, `fc`, `om` | `stf` duplicates `st`; county FIPS codes are too fine-grained for our questions; `ns`/`sn` were only needed for de-duplication; `tz` is almost constant (99.96 % CST); `fc` is a data-quality flag; `om` is only an identifier. |
# 
# **New features (transformation):** `hour`, `season`, `time_of_day`, `decade`, `region`, `ef_class` (Weak EF0-1 / Strong EF2-3 / Violent EF4-5), `casualties = inj + fat`, `is_fatal`, `long_track` (≥ 10 miles), `wide` (≥ 400 yards).

# In[4]:


# Mapping of U.S. states to climatological regions (used for frequent patterns and the dashboard)
REGIONS = {
    "Great Plains": ["TX", "OK", "KS", "NE", "SD", "ND", "CO", "WY", "MT", "NM"],
    "Southeast":    ["AL", "MS", "LA", "AR", "TN", "GA", "SC", "NC", "FL", "KY", "VA"],
    "Midwest":      ["IA", "MO", "IL", "IN", "OH", "MN", "WI", "MI"],
    "Northeast":    ["PA", "NY", "NJ", "CT", "MA", "VT", "NH", "ME", "RI", "DE", "MD", "WV", "DC"],
    "West":         ["CA", "OR", "WA", "ID", "NV", "UT", "AZ", "AK", "HI"],
}
STATE_TO_REGION = {st: reg for reg, sts in REGIONS.items() for st in sts}   # reverse dictionary


# Function that cleans the raw data (de-duplication, placeholders, dropped columns)
# Input:  df (DataFrame) - raw data from load_data
# Output: cleaned DataFrame (one row per tornado)
def clean_data(df):
    df = df[df["sn"] == 1].copy()                               # one row per tornado (remove state segments)
    df[["elat", "elon"]] = df[["elat", "elon"]].replace(0, np.nan)   # 0 = unknown end point
    df = df.drop(columns=["stf", "f1", "f2", "f3", "f4", "ns", "sn", "tz", "fc", "om"])  # see decisions table
    return df.reset_index(drop=True)


# Function that derives new features used by the queries
# Input:  df (DataFrame) - cleaned data
# Output: DataFrame with additional columns (hour, season, time_of_day, decade, region, ef_class, ...)
def add_features(df):
    df = df.copy()
    df["hour"] = df["time"].str[:2].astype(int)                          # local hour of touchdown
    season_of_month = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                       6: "Summer", 7: "Summer", 8: "Summer", 9: "Fall", 10: "Fall", 11: "Fall"}
    df["season"] = df["mo"].map(season_of_month)                          # meteorological season
    df["time_of_day"] = pd.cut(df["hour"], bins=[-1, 5, 11, 17, 23],      # 4 periods of 6 hours
                               labels=["Night", "Morning", "Afternoon", "Evening"]).astype(str)
    df["decade"] = (df["yr"] // 10 * 10).astype(int)                      # 1950, 1960, ...
    df["region"] = df["st"].map(STATE_TO_REGION).fillna("Other")          # climatological region
    df["ef_class"] = pd.cut(df["mag"], bins=[-1, 1, 3, 5],                # intensity classes
                            labels=["Weak (EF0-1)", "Strong (EF2-3)", "Violent (EF4-5)"]).astype(str)
    df.loc[df["mag"].isna(), "ef_class"] = "Unknown"                      # EF-U tornadoes
    df["casualties"] = df["inj"] + df["fat"]                              # injuries + fatalities
    df["is_fatal"] = df["fat"] > 0                                        # at least one death
    df["long_track"] = df["len"] >= 10                                    # track of 10 miles or more
    df["wide"] = df["wid"] >= 400                                         # width of 400 yards or more
    return df


# ### 3.4 Query 1 — Grouping queries: *Which states are hit the hardest, and how has intensity evolved?* (1 pt + external dataset bonus)
# 
# **Indicators computed by `query_state_statistics` (one row per state):**
# 
# | Indicator | How it is calculated | Interpretation |
# |---|---|---|
# | `n_tornadoes` | `count` of tornadoes per state | Raw exposure. Favours big states (Texas). |
# | `density_per_10k_km2` | `n_tornadoes / area_km2 × 10,000` (**area from the external Census dataset**) | Number of tornadoes per 10,000 km² over 73 years. It **removes the size effect** and shows where a given square kilometre is most exposed. ⚠️ It is unstable for very small areas (DC: 3 tornadoes give a high density). |
# | `fatalities`, `injuries` | `sum` of `fat` and `inj` | Total human toll. |
# | `fatalities_per_million` | `fatalities / population × 1,000,000` (**2013 population from the Census dataset**) | Human toll relative to the population. A high value means a **deadly risk** that is high relative to the number of residents. |
# | `max_ef` | `max` of `mag` | Strongest tornado ever recorded in the state. |
# | `n_violent` | `count` of EF4-EF5 tornadoes | Frequency of the most destructive events. |
# | `total_loss_musd` | `sum` of reported `loss` / 10⁶ | Reported property damage in million USD (a **lower bound**: many losses are not reported). |
# 
# `query_decade_intensity` counts tornadoes **per decade and per EF class** (`groupby(decade, ef_class).size()`). Interpretation: if *Weak* tornadoes increase while *Strong/Violent* stay stable, the increase reflects **better detection** (Doppler radar from the 1990s, storm chasers, smartphones) rather than more tornadoes.
# 
# `query_deadliest` returns the **top-N tornadoes ranked by fatalities** (`nlargest`), i.e. the *maximum* query.

# In[5]:


# Function that aggregates tornado statistics per state and normalises them with the Census dataset
# Input:  df (DataFrame) - feature-engineered tornado data; ext (DataFrame) - output of load_external_data
# Output: DataFrame indexed by state with counts, sums, max and normalised indicators
def query_state_statistics(df, ext):
    stats = df.groupby("st").agg(n_tornadoes=("yr", "size"),                       # count
                                 fatalities=("fat", "sum"),                         # sum
                                 injuries=("inj", "sum"),                           # sum
                                 max_ef=("mag", "max"),                             # maximum
                                 n_violent=("ef_class", lambda s: (s == "Violent (EF4-5)").sum()),
                                 total_loss_musd=("loss", lambda s: s.sum() / 1e6)) # reported loss in M$
    stats = stats.join(ext, how="inner")                     # keep the 50 states + DC present in the Census file
    stats["density_per_10k_km2"] = stats["n_tornadoes"] / stats["area_km2"] * 1e4
    stats["fatalities_per_million"] = stats["fatalities"] / stats["population"] * 1e6
    return stats.sort_values("n_tornadoes", ascending=False).round(2)


# Function that draws a U.S. choropleth map of one state-level indicator
# Input:  stats (DataFrame) - output of query_state_statistics; metric (str) - column to map
# Output: plotly Figure
def plot_state_choropleth(stats, metric="density_per_10k_km2"):
    labels = {"n_tornadoes": "Tornadoes", "density_per_10k_km2": "Tornadoes / 10,000 km²",
              "fatalities": "Fatalities", "fatalities_per_million": "Fatalities / million inhabitants",
              "n_violent": "Violent tornadoes (EF4-5)", "total_loss_musd": "Reported loss (M USD)"}
    fig = px.choropleth(stats.reset_index(), locations="st", locationmode="USA-states", color=metric,
                        scope="usa", color_continuous_scale="YlOrRd", hover_name="state_name",
                        hover_data=["n_tornadoes", "fatalities", "max_ef"],
                        labels={metric: labels.get(metric, metric)},
                        title=f"{labels.get(metric, metric)} by state (1950-2022)")
    return fig


# Function that counts tornadoes per decade and EF class
# Input:  df (DataFrame) - feature-engineered tornado data
# Output: DataFrame (rows = decade, columns = EF class) of counts
def query_decade_intensity(df):
    table = df.groupby(["decade", "ef_class"]).size().unstack(fill_value=0)   # group by 2 keys and count
    order = [c for c in ["Weak (EF0-1)", "Strong (EF2-3)", "Violent (EF4-5)", "Unknown"] if c in table]
    return table[order]


# Function that plots the decade x EF class table as a grouped bar chart
# Input:  table (DataFrame) - output of query_decade_intensity
# Output: plotly Figure
def plot_decade_intensity(table):
    long = table.reset_index().melt(id_vars="decade", var_name="EF class", value_name="tornadoes")
    long["decade"] = long["decade"].astype(str) + "s"
    fig = px.bar(long, x="decade", y="tornadoes", color="EF class", barmode="group",
                 color_discrete_sequence=["#9ecae1", "#fd8d3c", "#a50f15", "#bdbdbd"],
                 title="Tornadoes per decade and intensity class (2020s = 2020-2022 only)")
    return fig


# Function that returns the N deadliest tornadoes (maximum query)
# Input:  df (DataFrame) - feature-engineered data; n (int) - number of rows to return
# Output: DataFrame of the n tornadoes with the most fatalities
def query_deadliest(df, n=10):
    cols = ["date", "st", "mag", "fat", "inj", "len", "wid"]
    return df.nlargest(n, "fat")[cols].reset_index(drop=True)


# ### 3.5 Query 2 — Frequent pattern mining: *Which combinations of conditions co-occur with deadly or violent tornadoes?* (2 pts)
# 
# Each tornado is turned into a **transaction** (a *basket* of items) describing its context:
# `Season=…`, `Time=…` (Night / Morning / Afternoon / Evening), `Region=…`, `EF=…` (Weak / Strong / Violent), `Track=Long` (≥ 10 mi), `Width=Wide` (≥ 400 yd), `Casualties=Yes/No`, `Fatal=Yes`.
# 
# We apply the **Apriori** algorithm (*mlxtend*) to find frequent itemsets, then generate **association rules** `A ⇒ B`. We keep only the rules whose consequent is a **target outcome** (`Fatal=Yes`, `Casualties=Yes` or `EF=Violent`) and whose antecedent contains **only conditions**, never another outcome. For `EF=Violent`, the antecedent may not contain an EF item either.
# 
# **Indicators:**
# 
# | Indicator | Formula | Interpretation |
# |---|---|---|
# | **Support** of A ⇒ B | P(A ∧ B) = share of tornadoes containing all items of A and B | How **frequent** the pattern is. A support of 0.01 means about 680 tornadoes. We use **min_support = 0.002** (about 136 tornadoes), because violent tornadoes represent only 1 % of the data, and **min_confidence = 0.05**. |
# | **Confidence** | P(B \| A) = support(A ∧ B) / support(A) | **Probability of the outcome** given the conditions. Example: confidence 0.40 for `{Track=Long, EF=Strong} ⇒ {Casualties=Yes}` means that 40 % of long-track strong tornadoes hurt or killed someone. |
# | **Lift** | confidence / P(B) | **How much the conditions multiply the risk** compared with an average tornado. Lift = 1 means independence; lift = 5 means five times more likely than average. |
# 
# We rank the rules by **lift**, because the outcomes are rare and lift measures the increase in risk.

# In[6]:


# Function that converts each tornado into a transaction (list of items)
# Input:  df (DataFrame) - feature-engineered data
# Output: list of lists of strings (one list of items per tornado)
def build_transactions(df):
    ef_short = {"Weak (EF0-1)": "Weak", "Strong (EF2-3)": "Strong", "Violent (EF4-5)": "Violent"}
    transactions = []
    for row in df.itertuples(index=False):                         # iterate over tornadoes
        items = [f"Season={row.season}", f"Time={row.time_of_day}", f"Region={row.region}"]
        if row.ef_class in ef_short:                                # skip unknown intensity
            items.append(f"EF={ef_short[row.ef_class]}")
        if row.long_track:
            items.append("Track=Long")
        if row.wide:
            items.append("Width=Wide")
        items.append("Casualties=Yes" if row.casualties > 0 else "Casualties=No")
        if row.is_fatal:
            items.append("Fatal=Yes")
        transactions.append(items)
    return transactions


# Function that mines frequent itemsets with Apriori and derives association rules
# Input:  transactions (list of lists); min_support (float) - minimal support of itemsets;
#         min_confidence (float) - minimal confidence of rules; targets (list) - allowed consequents
# Output: tuple (itemsets DataFrame, rules DataFrame sorted by lift)
def mine_frequent_patterns(transactions, min_support=0.005, min_confidence=0.1,
                           targets=("Fatal=Yes", "Casualties=Yes", "EF=Violent")):
    te = TransactionEncoder()                                           # one-hot encoder for baskets
    onehot = pd.DataFrame(te.fit(transactions).transform(transactions), columns=te.columns_)
    itemsets = apriori(onehot, min_support=min_support, use_colnames=True, max_len=4)  # frequent itemsets
    rules = association_rules(itemsets, metric="confidence", min_threshold=min_confidence)
    # keep rules with exactly one target item as consequent (A => outcome)
    rules = rules[rules["consequents"].apply(lambda c: len(c) == 1 and next(iter(c)) in targets)]
    outcomes = {"Fatal=Yes", "Casualties=Yes", "Casualties=No"}                # outcomes are never conditions
    ef_items = {"EF=Weak", "EF=Strong", "EF=Violent"}
    rules = rules[rules.apply(lambda r: not (r["antecedents"] & outcomes)
                              and not (next(iter(r["consequents"])) == "EF=Violent" and r["antecedents"] & ef_items),
                              axis=1)]
    rules = rules.assign(antecedent=rules["antecedents"].apply(lambda s: " ∧ ".join(sorted(s))),
                         consequent=rules["consequents"].apply(lambda s: next(iter(s))))
    rules = rules[["antecedent", "consequent", "support", "confidence", "lift"]]
    return itemsets, rules.sort_values("lift", ascending=False).reset_index(drop=True).round(4)


# Function that plots the association rules (support vs confidence, colour = lift)
# Input:  rules (DataFrame) - output of mine_frequent_patterns
# Output: plotly Figure
def plot_rules(rules):
    fig = px.scatter(rules, x="support", y="confidence", color="lift", symbol="consequent",
                     hover_data=["antecedent", "lift"], color_continuous_scale="Viridis", log_x=True,
                     title="Association rules leading to casualties / deaths / violent tornadoes")
    fig.update_layout(legend=dict(orientation="h", y=-0.2))
    return fig


# ### 3.6 Query 3 — Temporal feature: *How many tornadoes should we expect each month in 2023-2024?* (forecasting, 2 pts)
# 
# 1. `build_monthly_series` counts tornadoes **per calendar month** from **1995** onwards. We start in 1995 because the **NEXRAD Doppler radar network** was completed around then. Before that, weak tornadoes were under-detected (see Query 1), which would bias the trend.
# 2. `seasonal_decompose` splits the series into **trend + seasonality + residual**.
# 3. Two forecasting models are trained on **1995-2019** and tested on **2020-2022** (36 months):
#    - **SARIMA(1,0,1)(1,1,1)₁₂** on `log(1 + count)`: the log stabilises the variance of outbreak months, and the seasonal difference (lag 12) captures the yearly cycle that peaks in spring.
#    - **Holt-Winters** (additive seasonality, period 12) on `log(1 + count)`.
#    - **Baseline**: *seasonal naïve* forecast, which repeats the last observed year (2019).
# 4. **SARIMA** is refitted on 1995-2022 and forecasts **24 months (2023-2024)** with a **95 % confidence interval**. `forecast_by_region` repeats the same forecast for the Great Plains, the Southeast and the Midwest, so the dashboard can compare their seasonal profiles. It is kept because its test error is almost the same as Holt-Winters', and its statistical model gives proper prediction intervals.
# 
# **Indicators:**
# 
# | Indicator | Formula | Interpretation |
# |---|---|---|
# | Monthly count | number of tornadoes with touchdown in the month | Activity level; peaks in April-June. |
# | **MAE** | mean \|y − ŷ\| | Average error in **number of tornadoes per month**. |
# | **RMSE** | √ mean (y − ŷ)² | Like MAE but penalises big misses (outbreak months) more. |
# | **Skill score** | 1 − RMSE_model / RMSE_baseline | **Share of the error removed compared with the naïve baseline**. > 0 means the model is useful; 0.3 means 30 % less error. |
# | 95 % interval | SARIMA prediction interval | Range that should contain the true monthly count 95 % of the time; its width shows the uncertainty. |

# In[7]:


# Function that builds the monthly tornado count time series
# Input:  df (DataFrame) - feature-engineered data; start_year (int) - first year kept
# Output: pandas Series indexed by month start (freq 'MS') with the number of tornadoes
def build_monthly_series(df, start_year=1995):
    series = df.set_index("date").resample("MS").size()          # count tornadoes per month
    return series[series.index.year >= start_year].asfreq("MS", fill_value=0)


# Function that decomposes the series into trend / seasonality / residual
# Input:  series (Series) - monthly counts
# Output: plotly Figure with the 3 components
def plot_decomposition(series):
    dec = seasonal_decompose(np.log1p(series), model="additive", period=12)   # additive on log scale
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=np.expm1(dec.trend), name="Trend (back-transformed)"))
    fig.add_trace(go.Bar(x=series.index[:12], y=dec.seasonal[:12].values, name="Seasonal effect (log)", yaxis="y2"))
    fig.update_layout(title="Long-term trend of monthly tornado counts and seasonal profile",
                      yaxis=dict(title="tornadoes / month"),
                      yaxis2=dict(title="seasonal effect (log)", overlaying="y", side="right"),
                      legend=dict(orientation="h", y=-0.2))
    return fig


# Function that trains the forecasting models and evaluates them on a hold-out test period
# Input:  series (Series) - monthly counts; test_start (str) - first month of the test set
# Output: dict with test predictions of each model and a metrics DataFrame (MAE, RMSE, skill)
def evaluate_forecasts(series, test_start="2020-01-01"):
    train, test = series[series.index < test_start], series[series.index >= test_start]
    h = len(test)                                                            # forecast horizon (36 months)
    y_log = np.log1p(train)                                                  # variance-stabilising transform
    sarima = SARIMAX(y_log, order=(1, 0, 1), seasonal_order=(1, 1, 1, 12)).fit(disp=False)
    hw = ExponentialSmoothing(y_log, trend=None, seasonal="add", seasonal_periods=12).fit()
    preds = {"SARIMA": np.expm1(sarima.forecast(h)).values,                  # back to counts
             "Holt-Winters": np.expm1(hw.forecast(h)).values,
             "Seasonal naive": np.tile(train[-12:].values, int(np.ceil(h / 12)))[:h]}
    rmse_base = np.sqrt(np.mean((test.values - preds["Seasonal naive"]) ** 2))
    rows = []
    for name, p in preds.items():                                            # metrics per model
        err = test.values - p
        rmse = np.sqrt(np.mean(err ** 2))
        rows.append({"model": name, "MAE": np.mean(np.abs(err)), "RMSE": rmse, "skill_vs_naive": 1 - rmse / rmse_base})
    metrics = pd.DataFrame(rows).set_index("model").round(3)
    return {"train": train, "test": test, "preds": pd.DataFrame(preds, index=test.index), "metrics": metrics}


# Function that refits SARIMA on the whole series and forecasts the future with a 95 % interval
# Input:  series (Series) - monthly counts; horizon (int) - number of months to forecast
# Output: DataFrame indexed by month with forecast, lower_95, upper_95
def forecast_future(series, horizon=24):
    model = SARIMAX(np.log1p(series), order=(1, 0, 1), seasonal_order=(1, 1, 1, 12)).fit(disp=False)
    fc = model.get_forecast(horizon)                                         # forecast object
    ci = fc.conf_int(alpha=0.05)                                             # 95 % confidence interval
    out = pd.DataFrame({"forecast": np.expm1(fc.predicted_mean),
                        "lower_95": np.expm1(ci.iloc[:, 0]).clip(lower=0),
                        "upper_95": np.expm1(ci.iloc[:, 1])})
    return out.round(1)


# Function that plots history, test predictions and future forecast
# Input:  series (Series); evaluation (dict from evaluate_forecasts); future (DataFrame from forecast_future)
# Output: plotly Figure
def plot_forecast(series, evaluation, future):
    recent = series[series.index >= "2012-01-01"]                            # zoom on the last decade
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recent.index, y=recent.values, name="Observed", line=dict(color="black")))
    for name, color in [("SARIMA", "#d62728"), ("Holt-Winters", "#1f77b4"), ("Seasonal naive", "#aaaaaa")]:
        fig.add_trace(go.Scatter(x=evaluation["preds"].index, y=evaluation["preds"][name],
                                 name=f"{name} (test 2020-22)", line=dict(color=color, dash="dot")))
    fig.add_trace(go.Scatter(x=list(future.index) + list(future.index[::-1]),
                             y=list(future["upper_95"]) + list(future["lower_95"][::-1]),
                             fill="toself", fillcolor="rgba(214,39,40,0.15)", line=dict(width=0),
                             name="95 % interval 2023-24"))
    fig.add_trace(go.Scatter(x=future.index, y=future["forecast"], name="SARIMA forecast 2023-24",
                             line=dict(color="#d62728", width=3)))
    fig.update_layout(title="Monthly tornado counts: test-period predictions and 2023-2024 forecast",
                      yaxis_title="tornadoes / month", legend=dict(orientation="h", y=-0.25))
    return fig


# Function that builds a month x hour heat map (when do tornadoes happen?)
# Input:  df (DataFrame) - feature-engineered data
# Output: plotly Figure
def plot_month_hour_heatmap(df):
    table = df.groupby(["mo", "hour"]).size().unstack(fill_value=0)          # counts per (month, hour)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig = px.imshow(table.values, x=table.columns, y=months, color_continuous_scale="Inferno_r",
                    labels=dict(x="local hour (CST)", y="month", color="tornadoes"),
                    title="When do tornadoes touch down? (month × hour, 1950-2022)", aspect="auto")
    return fig


# Function that forecasts the monthly counts of each region (used by the region dropdown of the dashboard)
# Input:  df (DataFrame) - feature-engineered data; regions (list of str) - "All U.S." or names of REGIONS
#         horizon (int) - number of months to forecast
# Output: dict {region: (observed monthly Series since 1995, future DataFrame from forecast_future)}
def forecast_by_region(df, regions=("All U.S.", "Great Plains", "Southeast", "Midwest"), horizon=24):
    out = {}
    for reg in regions:
        sub = df if reg == "All U.S." else df[df["region"] == reg]       # filter the tornadoes of the region
        months = pd.date_range("1995-01-01", df["date"].max().to_period("M").to_timestamp(), freq="MS")
        series = build_monthly_series(sub, start_year=1995).reindex(months, fill_value=0)  # same months for every region
        out[reg] = (series, forecast_future(series, horizon=horizon))   # same SARIMA as for the whole country
    return out


# Function that plots the observed series and the SARIMA forecast of one region
# Input:  series (Series) - observed monthly counts; future (DataFrame) - forecast; region (str) - label
# Output: plotly Figure
def plot_region_forecast(series, future, region):
    recent = series[series.index >= "2012-01-01"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recent.index, y=recent.values, name="Observed", line=dict(color="black")))
    fig.add_trace(go.Scatter(x=list(future.index) + list(future.index[::-1]),
                             y=list(future["upper_95"]) + list(future["lower_95"][::-1]),
                             fill="toself", fillcolor="rgba(214,39,40,0.15)", line=dict(width=0), name="95 % interval"))
    fig.add_trace(go.Scatter(x=future.index, y=future["forecast"], name="SARIMA forecast 2023-24",
                             line=dict(color="#d62728", width=3)))
    totals = " · ".join(f"{y}: {int(round(v))}" for y, v in future["forecast"].groupby(future.index.year).sum().items())
    top = 1.3 * max(recent.max(), future["forecast"].max())                # keep the seasonal shape readable
    fig.update_layout(title=f"{region}: monthly tornadoes since 2012 and SARIMA forecast (expected per year → {totals})",
                      yaxis=dict(title="tornadoes / month", range=[0, top]),  # the 95 % band is clipped above the axis
                      legend=dict(orientation="h", y=-0.25))
    return fig


# ### 3.7 Query 4 — Spatial feature: *Where are the hotspots of significant tornadoes, and is Tornado Alley moving east?* (spatial clustering, 2 pts)
# 
# **Method:** **DBSCAN** (density-based clustering) on the touchdown coordinates of **significant tornadoes (EF2+)** in the contiguous U.S., using the **haversine distance** (great-circle distance on the Earth's sphere, coordinates converted to radians).
# 
# Why DBSCAN rather than K-means? Hotspots have **irregular shapes** (they follow the Mississippi valley or the Plains), we do not know their number in advance, and isolated tornadoes should be labelled **noise** rather than forced into a cluster.
# 
# **Choice of parameters:** `min_samples = 30` tornadoes, and `eps = 45 km` chosen from the **k-distance graph** (distance to the 30th neighbour). `eps` is set in the elbow region, where the density starts to drop. We checked several (eps, min_samples) pairs: with eps ≥ 50 km the Plains and the Southeast merge into one giant cluster, and with eps ≤ 40 km more than 60 % of the points become noise.
# 
# **Indicators (per cluster, in `profile_clusters`):**
# 
# | Indicator | Formula | Interpretation |
# |---|---|---|
# | `n_tornadoes` / `share_pct` | cluster size / share of all EF2+ tornadoes | Weight of the hotspot. |
# | `mean_ef` | mean of `mag` | Average intensity in the hotspot. |
# | `fatalities_per_100` | `sum(fat) / n × 100` | **Lethality**: deaths per 100 significant tornadoes. |
# | `after_dark_pct` | % of tornadoes touching down between 18:00 and 06:00 (local time) | Tornadoes after dark are harder to see and to warn about. We test whether this explains the difference in lethality between hotspots. |
# | `top_states` | 3 most frequent states | Geographic label of the hotspot. |
# | Silhouette (global) | mean of (b − a) / max(a, b) on clustered points (haversine) | Cluster separation, from −1 to 1; > 0 means points are closer to their own cluster. ⚠️ Silhouette favours round, well-separated clusters, so it is **naturally low for DBSCAN**, whose hotspots are elongated and touch each other. We report it for transparency, but we judge the clusters mainly on their geographic meaning and the noise rate. |
# | Noise rate | % of points labelled −1 | Share of isolated tornadoes outside any hotspot. |
# 
# `decade_centroids` computes the **mean touchdown location of EF1+ tornadoes per decade**. We use EF1+ because EF0 detection changed over time. The **eastward drift of the centroid** is the spatial-temporal indicator of a possible *shift from Tornado Alley to Dixie Alley*.

# In[8]:


# Function that selects the points used for spatial clustering
# Input:  df (DataFrame) - feature-engineered data; min_mag (int) - minimal EF rating kept
# Output: DataFrame of tornadoes in the contiguous U.S. with mag >= min_mag
def prepare_spatial_points(df, min_mag=2):
    mask = (df["mag"] >= min_mag) & df["slon"].between(-125, -66) & df["slat"].between(24, 50)
    return df[mask].copy().reset_index(drop=True)          # contiguous U.S. only (excludes AK, HI, PR)


# Function that computes the k-distance graph used to choose DBSCAN's eps
# Input:  points (DataFrame) with slat/slon; k (int) - number of neighbours (= min_samples)
# Output: plotly Figure (sorted distance to the k-th neighbour, in km)
def plot_k_distance(points, k=30):
    X = np.radians(points[["slat", "slon"]].values)                          # haversine needs radians
    dist, _ = NearestNeighbors(n_neighbors=k, metric="haversine").fit(X).kneighbors(X)
    kdist = np.sort(dist[:, -1]) * EARTH_RADIUS_KM                           # radians -> km, sorted
    fig = px.line(x=np.arange(len(kdist)), y=kdist, labels={"x": "points sorted by distance", "y": f"distance to {k}th neighbour (km)"},
                  title=f"k-distance graph (k = {k}) used to choose eps")
    fig.add_hline(y=45, line_dash="dash", line_color="red", annotation_text="eps = 45 km")
    return fig


# Function that runs DBSCAN with the haversine metric
# Input:  points (DataFrame); eps_km (float) - neighbourhood radius in km; min_samples (int)
# Output: tuple (points with a 'cluster' column, silhouette score, noise rate)
def spatial_clustering_dbscan(points, eps_km=45, min_samples=30):
    X = np.radians(points[["slat", "slon"]].values)
    labels = DBSCAN(eps=eps_km / EARTH_RADIUS_KM, min_samples=min_samples, metric="haversine",
                    algorithm="ball_tree").fit_predict(X)                    # -1 = noise
    points = points.assign(cluster=labels)
    clustered = labels >= 0
    rng = np.random.RandomState(0)                                           # silhouette on a sample (speed)
    idx = rng.choice(np.where(clustered)[0], size=min(4000, clustered.sum()), replace=False)
    sil = silhouette_score(X[idx], labels[idx], metric="haversine")
    return points, round(sil, 3), round(100 * (~clustered).mean(), 1)


# Function that describes each cluster with interpretable indicators
# Input:  points (DataFrame with 'cluster'); top (int) - number of clusters to describe
# Output: DataFrame (one row per cluster) sorted by size, with a readable name for the hotspot
def profile_clusters(points, top=8):
    c = points[points["cluster"] >= 0]
    prof = c.groupby("cluster").agg(n_tornadoes=("mag", "size"), lat=("slat", "mean"), lon=("slon", "mean"),
                                    mean_ef=("mag", "mean"), fatalities=("fat", "sum"),
                                    after_dark_pct=("hour", lambda h: 100 * ((h >= 18) | (h < 6)).mean()),
                                    top_states=("st", lambda s: ", ".join(s.value_counts().index[:3])))
    prof["share_pct"] = 100 * prof["n_tornadoes"] / len(points)
    prof["fatalities_per_100"] = 100 * prof["fatalities"] / prof["n_tornadoes"]
    prof = prof.sort_values("n_tornadoes", ascending=False).head(top).round(2)
    prof.insert(0, "hotspot", [f"H{i+1} ({s.split(', ')[0]}-{s.split(', ')[1] if ', ' in s else ''})".replace("-)", ")")
                               for i, s in enumerate(prof["top_states"])])
    return prof


# Function that maps the DBSCAN clusters
# Input:  points (DataFrame with 'cluster'); profile (DataFrame from profile_clusters)
# Output: plotly Figure (scatter map, noise in grey)
def plot_cluster_map(points, profile):
    names = profile["hotspot"].to_dict()                                     # cluster id -> hotspot name
    p = points.assign(hotspot=points["cluster"].map(names).fillna("other small cluster"))
    p.loc[p["cluster"] == -1, "hotspot"] = "noise (isolated)"
    order = list(profile["hotspot"]) + ["other small cluster", "noise (isolated)"]
    colors = px.colors.qualitative.Bold[:len(profile)] + ["#c7c7c7", "#e6e6e6"]
    fig = px.scatter_geo(p, lat="slat", lon="slon", color="hotspot", scope="usa", opacity=0.6,
                         category_orders={"hotspot": order}, color_discrete_sequence=colors,
                         hover_data=["date", "st", "mag", "fat"],
                         title="DBSCAN hotspots of significant (EF2+) tornadoes — eps 45 km, min_samples 30")
    fig.update_traces(marker=dict(size=3))
    fig.update_layout(legend=dict(itemsizing="constant"))           # readable legend markers
    return fig


# Function that computes the mean touchdown location per decade (spatio-temporal indicator)
# Input:  df (DataFrame) - feature-engineered data; min_mag (int) - minimal EF rating kept
# Output: DataFrame indexed by decade with centroid lat/lon and number of tornadoes
def decade_centroids(df, min_mag=1):
    pts = prepare_spatial_points(df, min_mag=min_mag)
    cent = pts.groupby("decade").agg(lat=("slat", "mean"), lon=("slon", "mean"), n=("mag", "size"))
    cent["lon_shift_km"] = (cent["lon"] - cent["lon"].iloc[0]) * 111.32 * np.cos(np.radians(cent["lat"]))  # eastward drift
    return cent.round(3)


# Function that plots the eastward drift of the decade centroids
# Input:  cent (DataFrame from decade_centroids)
# Output: plotly Figure (bar chart of the east-west shift in km relative to the 1950s, centroid coordinates in hover)
def plot_centroid_shift(cent):
    c = cent.reset_index()
    c["label"] = c["decade"].astype(str) + "s"
    c.loc[c["decade"] == 2020, "label"] = "2020-22"
    fig = px.bar(c, x="label", y="lon_shift_km", text=c["lon_shift_km"].round(0).astype(int).astype(str) + " km",
                 hover_data={"lat": True, "lon": True, "n": True},
                 labels={"label": "decade", "lon_shift_km": "eastward shift vs 1950s (km)"},
                 color="lon_shift_km", color_continuous_scale="Reds",
                 title="Eastward drift of the mean touchdown location of EF1+ tornadoes (Tornado Alley → Dixie Alley)")
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False)
    return fig


# ### 3.8 Step 4 — Visualisation dashboard (Plotly Dash)
# 
# `build_dashboard` organises the results of the **four queries** in a Dash web app with tabs. The header shows the **team members and the dataset name**. Interactive controls:
# - **Q1**: a dropdown to choose the indicator shown on the map, plus a decade slider.
# - **Q2**: a dropdown for the outcome (fatal, casualties, violent) and a slider for the minimum confidence of the rules.
# - **Q3**: the forecast, the metrics table and a region dropdown (All U.S., Great Plains, Southeast, Midwest).
# - **Q4**: a hotspot map with an EF filter and the decade-centroid trajectory.
# 
# `export_dashboard_html` writes a **static, self-contained HTML version** (`ROBERT_dashboard.html`, at the project root) that serves as evidence that the dashboard works, as required by the instructions.

# In[9]:


# Function that computes the headline KPIs shown at the top of the dashboard
# Input:  df (DataFrame) - feature-engineered data
# Output: dict {label: formatted value}
def compute_kpis(df):
    return {"Tornadoes recorded": f"{len(df):,}",
            "Years covered": f"{df['yr'].min()}-{df['yr'].max()}",
            "Fatalities": f"{int(df['fat'].sum()):,}",
            "Injuries": f"{int(df['inj'].sum()):,}",
            "Violent (EF4-5)": f"{(df['ef_class'] == 'Violent (EF4-5)').sum():,}"}


# Function that converts a DataFrame into a Dash DataTable
# Input:  table (DataFrame); page_size (int)
# Output: dash_table.DataTable component
def to_datatable(table, page_size=10):
    t = table.reset_index() if table.index.name else table
    return dash_table.DataTable(data=t.to_dict("records"), columns=[{"name": str(c), "id": str(c)} for c in t.columns],
                                page_size=page_size, style_table={"overflowX": "auto"},
                                style_cell={"fontFamily": "Arial", "fontSize": 13, "padding": "4px"},
                                style_header={"fontWeight": "bold", "backgroundColor": "#f2f2f2"})


# Function that builds the Dash application from the results of the four queries
# Input:  results (dict) - all tables and figures produced by main()
# Output: dash.Dash application (not started)
def build_dashboard(results):
    df, stats, rules = results["df"], results["state_stats"], results["rules"]
    app = Dash(__name__, title="Tornado KDD dashboard")
    card = lambda k, v: html.Div([html.Div(v, style={"fontSize": 24, "fontWeight": "bold", "color": "#a50f15"}),
                                  html.Div(k, style={"fontSize": 13, "color": "#555"})],
                                 style={"padding": "10px 18px", "background": "#fff5f0", "borderRadius": 8})
    metric_options = [{"label": l, "value": v} for v, l in [("density_per_10k_km2", "Tornadoes per 10,000 km² (Census area)"),
                      ("n_tornadoes", "Number of tornadoes"), ("fatalities", "Fatalities"),
                      ("fatalities_per_million", "Fatalities per million inhabitants (Census pop.)"),
                      ("n_violent", "Violent tornadoes EF4-5"), ("total_loss_musd", "Reported loss (M USD)")]]
    app.layout = html.Div(style={"fontFamily": "Arial", "maxWidth": 1250, "margin": "auto", "padding": 16}, children=[
        html.H1("🌪️ Tornado Alley in motion — U.S. tornadoes 1950-2022"),
        html.Div([html.B("Dataset: "), DATASET_NAME, " + U.S. Census state areas & populations (external dataset)"]),
        html.Div([html.B("Team: "), ", ".join(TEAM)], style={"marginBottom": 12}),
        html.Div([card(k, v) for k, v in results["kpis"].items()], style={"display": "flex", "gap": 12, "flexWrap": "wrap"}),
        dcc.Tabs(style={"marginTop": 16}, children=[
            dcc.Tab(label="Q1 · Grouping by state & decade", children=[
                html.Label("Indicator shown on the map:"),
                dcc.Dropdown(id="q1-metric", options=metric_options, value="density_per_10k_km2", clearable=False),
                html.Label("Decades included:"),
                dcc.RangeSlider(id="q1-decades", min=1950, max=2020, step=10, value=[1950, 2020],
                                marks={d: f"{d}s" for d in range(1950, 2030, 10)}),
                dcc.Graph(id="q1-map"),
                dcc.Graph(figure=results["fig_decade"]),
                html.H4("Top 10 deadliest tornadoes (maximum query)"), to_datatable(results["deadliest"])]),
            dcc.Tab(label="Q2 · Frequent patterns", children=[
                html.Label("Outcome (consequent of the rules):"),
                dcc.Dropdown(id="q2-outcome", clearable=False, value="All",
                             options=[{"label": "All outcomes", "value": "All"},
                                      {"label": "Fatal (at least one death)", "value": "Fatal=Yes"},
                                      {"label": "Casualties (injuries or deaths)", "value": "Casualties=Yes"},
                                      {"label": "Violent tornado (EF4-5)", "value": "EF=Violent"}]),
                html.Label("Minimum confidence of the rules:"),
                dcc.Slider(id="q2-conf", min=0.05, max=0.9, step=0.05, value=0.1),
                dcc.Graph(id="q2-scatter"), html.Div(id="q2-table")]),
            dcc.Tab(label="Q3 · Forecasting (temporal)", children=[
                html.Label("Region forecast:"),
                dcc.Dropdown(id="q3-region", clearable=False, value="All U.S.",
                             options=[{"label": r, "value": r} for r in results["region_forecasts"]]),
                dcc.Graph(id="q3-region-graph"),
                html.H4("Model evaluation on the test period (2020-2022)"), to_datatable(results["forecast_metrics"]),
                dcc.Graph(figure=results["fig_forecast"]),
                dcc.Graph(figure=results["fig_heatmap"]), dcc.Graph(figure=results["fig_decomposition"])]),
            dcc.Tab(label="Q4 · Spatial clustering", children=[
                html.Label("EF ratings shown:"),
                dcc.Checklist(id="q4-ef", options=[{"label": f" EF{i}", "value": i} for i in range(2, 6)],
                              value=[2, 3, 4, 5], inline=True),
                dcc.Graph(id="q4-map"),
                html.H4(f"Hotspot profiles (silhouette = {results['silhouette']}, noise = {results['noise_pct']} %)"),
                to_datatable(results["cluster_profile"].drop(columns=["lat", "lon"])),
                dcc.Graph(figure=results["fig_centroids"])]),
        ]),
        html.Footer("Source: NOAA/NWS Storm Prediction Center, via TidyTuesday 2023-05-16 · ESILV Programming for Data Science",
                    style={"marginTop": 20, "color": "#777", "fontSize": 12}),
    ])

    @app.callback(Output("q1-map", "figure"), Input("q1-metric", "value"), Input("q1-decades", "value"))
    def update_q1(metric, decades):                          # recompute state stats on the selected decades
        sub = df[df["decade"].between(decades[0], decades[1])]
        return plot_state_choropleth(query_state_statistics(sub, results["external"]), metric)

    @app.callback(Output("q2-scatter", "figure"), Output("q2-table", "children"),
                  Input("q2-outcome", "value"), Input("q2-conf", "value"))
    def update_q2(outcome, min_conf):                        # filter rules by outcome and confidence
        r = rules[rules["confidence"] >= min_conf]
        if outcome != "All":
            r = r[r["consequent"] == outcome]
        return plot_rules(r), to_datatable(r.head(15), page_size=15)

    @app.callback(Output("q3-region-graph", "figure"), Input("q3-region", "value"))
    def update_q3(region):                                   # show the precomputed forecast of one region
        series, future = results["region_forecasts"][region]
        return plot_region_forecast(series, future, region)

    @app.callback(Output("q4-map", "figure"), Input("q4-ef", "value"))
    def update_q4(efs):                                      # filter hotspot map by EF rating
        pts = results["cluster_points"]
        return plot_cluster_map(pts[pts["mag"].isin(efs)], results["cluster_profile"])

    return app


# Function that exports a static, self-contained HTML version of the dashboard (evidence it works)
# Input:  results (dict); path (str) - output HTML file
# Output: path of the written file
def export_dashboard_html(results, path):
    figs = [("Q1 · Tornado density by state (external Census area)", results["fig_map"]),
            ("Q1 · Fatalities per million inhabitants", results["fig_map_fat"]),
            ("Q1 · Decades × intensity", results["fig_decade"]),
            ("Q2 · Association rules", results["fig_rules"]),
            ("Q3 · Forecast 2023-2024", results["fig_forecast"]),
            ("Q3 · Month × hour", results["fig_heatmap"]),
            ("Q4 · DBSCAN hotspots", results["fig_clusters"]),
            ("Q4 · Centroid shift per decade", results["fig_centroids"])]
    kpis = "".join(f"<div class='k'><b>{v}</b><br>{k}</div>" for k, v in results["kpis"].items())
    parts = [f"<html><head><meta charset='utf-8'><title>Tornado KDD dashboard</title><style>body{{font-family:Arial;max-width:1200px;margin:auto;padding:16px}}"
             f".k{{display:inline-block;background:#fff5f0;border-radius:8px;padding:10px 18px;margin:4px;color:#555}}.k b{{font-size:22px;color:#a50f15}}"
             f"table{{border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #ddd;padding:4px 8px}}</style></head><body>",
             f"<h1>🌪️ Tornado Alley in motion — U.S. tornadoes 1950-2022</h1><p><b>Dataset:</b> {DATASET_NAME} + U.S. Census state areas &amp; populations</p>",
             f"<p><b>Team:</b> {', '.join(TEAM)}</p>{kpis}"]
    for i, (title, fig) in enumerate(figs):
        parts.append(f"<h2>{title}</h2>" + fig.to_html(full_html=False, include_plotlyjs=("cdn" if i == 0 else False)))  # plotly.js loaded once from the CDN
        if title.startswith("Q2"):
            parts.append(results["rules"].head(15).to_html(index=False))
        if title.startswith("Q3 · Forecast"):
            parts.append(results["forecast_metrics"].to_html())
        if title.startswith("Q4 · DBSCAN"):
            parts.append(results["cluster_profile"].drop(columns=["lat", "lon"]).to_html())
    parts.append("<p style='color:#777;font-size:12px'>Static export of the Dash dashboard. Interactive version: <code>python app.py</code> → http://127.0.0.1:8050</p></body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    return path


# Function that tells whether the code runs inside a Jupyter notebook
# Input:  none
# Output: True in Jupyter, False in a plain Python script
def in_notebook():
    try:
        from IPython import get_ipython
        return get_ipython() is not None and "IPKernelApp" in get_ipython().config
    except Exception:
        return False


# Function that launches the Dash server (inline in Jupyter, in the browser otherwise)
# Input:  app (Dash) - output of build_dashboard; port (int)
# Output: None (starts the web server)
def run_dashboard(app, port=8050):
    if in_notebook():
        app.run(jupyter_mode="inline", port=port, debug=False)       # dashboard displayed under the cell
    else:
        print(f"Dashboard running on http://127.0.0.1:{port}")
        app.run(port=port, debug=False)                              # blocking web server


# ## 4. Main function
# 
# `main()` calls **every function defined above, in the order of the KDD process**, displays the intermediate results, saves the figures and the static dashboard in `results/`, and finally **launches the Dash dashboard**.
# 
# Set the environment variable `RUN_DASHBOARD=0` to skip the server launch, for example when running the notebook in batch mode.

# In[10]:


# Main function: runs the full KDD pipeline and launches the dashboard
# Input:  launch_dashboard (bool) - start the Dash server at the end
# Output: dict with every table and figure produced (also used by the dashboard)
def main(launch_dashboard=True):
    show = in_notebook()                                      # display outputs only in Jupyter
    out = lambda obj: display(obj) if show else None
    os.makedirs(RESULTS_DIR, exist_ok=True)
    R = {}

    # ---------- Step 1: data selection and exploration ----------
    raw = load_data(TORNADO_FILE)
    R["external"] = load_external_data(DATA_DIR)
    shape, summary = explore_data(raw)
    print(f"STEP 1 — raw dataset: {shape[0]:,} rows × {shape[1]} columns")
    out(summary)
    out(plot_missing_values(summary))
    print(f"External Census dataset: {R['external'].shape[0]} states × {R['external'].shape[1]} columns")
    out(R["external"].head())

    # ---------- Step 2: pre-processing and transformation ----------
    df = add_features(clean_data(raw))
    R["df"] = df
    print(f"STEP 2 — after cleaning: {len(df):,} tornadoes ({shape[0] - len(df)} state segments removed), {df.shape[1]} columns")
    out(df.head())
    R["kpis"] = compute_kpis(df)

    # ---------- Step 3 / Query 1: grouping ----------
    R["state_stats"] = query_state_statistics(df, R["external"])
    R["decade_table"] = query_decade_intensity(df)
    R["deadliest"] = query_deadliest(df, n=10)
    R["fig_map"] = plot_state_choropleth(R["state_stats"], "density_per_10k_km2")
    R["fig_map_fat"] = plot_state_choropleth(R["state_stats"], "fatalities_per_million")
    R["fig_decade"] = plot_decade_intensity(R["decade_table"])
    print("QUERY 1 — top 10 states by number of tornadoes, with Census-normalised indicators")
    out(R["state_stats"].head(10))
    print("Top 10 states by density (tornadoes / 10,000 km²)")
    out(R["state_stats"].sort_values("density_per_10k_km2", ascending=False).head(10)[["state_name", "n_tornadoes", "density_per_10k_km2"]])
    out(R["fig_map"]); out(R["fig_map_fat"]); out(R["decade_table"]); out(R["fig_decade"]); out(R["deadliest"])

    # ---------- Step 3 / Query 2: frequent pattern mining ----------
    transactions = build_transactions(df)
    R["itemsets"], R["rules"] = mine_frequent_patterns(transactions, min_support=0.002, min_confidence=0.05)
    R["fig_rules"] = plot_rules(R["rules"])
    print(f"QUERY 2 — {len(R['itemsets'])} frequent itemsets, {len(R['rules'])} target rules. Example transaction: {transactions[0]}")
    for target in ["Fatal=Yes", "Casualties=Yes", "EF=Violent"]:
        print(f"Top rules ⇒ {target}")
        out(R["rules"][R["rules"]["consequent"] == target].head(5))
    print("Context-only rules (no EF item in the antecedent) ⇒ Fatal=Yes: what an observer can see before the damage survey")
    ctx = R["rules"][(R["rules"]["consequent"] == "Fatal=Yes") & ~R["rules"]["antecedent"].str.contains("EF=")]
    out(ctx.head(5))
    out(R["fig_rules"])

    # ---------- Step 3 / Query 3: temporal forecasting ----------
    series = build_monthly_series(df, start_year=1995)
    R["fig_decomposition"] = plot_decomposition(series)
    evaluation = evaluate_forecasts(series, test_start="2020-01-01")
    R["forecast_metrics"] = evaluation["metrics"]
    R["future"] = forecast_future(series, horizon=24)
    R["region_forecasts"] = forecast_by_region(df, horizon=24)
    R["fig_forecast"] = plot_forecast(series, evaluation, R["future"])
    R["fig_heatmap"] = plot_month_hour_heatmap(df)
    print("QUERY 3 — test metrics (2020-2022)")
    out(R["forecast_metrics"])
    print("Forecast for 2023-2024 (SARIMA, 95 % interval) — yearly totals:",
          R["future"]["forecast"].groupby(R["future"].index.year).sum().round(0).to_dict())
    out(R["future"].head(12))
    out(R["fig_forecast"]); out(R["fig_heatmap"]); out(R["fig_decomposition"])

    # ---------- Step 3 / Query 4: spatial clustering ----------
    points = prepare_spatial_points(df, min_mag=2)
    R["fig_kdist"] = plot_k_distance(points, k=30)
    R["cluster_points"], R["silhouette"], R["noise_pct"] = spatial_clustering_dbscan(points, eps_km=45, min_samples=30)
    R["cluster_profile"] = profile_clusters(R["cluster_points"], top=8)
    R["fig_clusters"] = plot_cluster_map(R["cluster_points"], R["cluster_profile"])
    R["centroids"] = decade_centroids(df, min_mag=1)
    R["fig_centroids"] = plot_centroid_shift(R["centroids"])
    n_clusters = R["cluster_points"]["cluster"].max() + 1
    print(f"QUERY 4 — {len(points):,} EF2+ tornadoes, {n_clusters} DBSCAN clusters, silhouette = {R['silhouette']}, noise = {R['noise_pct']} %")
    out(R["fig_kdist"]); out(R["cluster_profile"]); out(R["fig_clusters"]); out(R["centroids"]); out(R["fig_centroids"])

    # ---------- Step 4: save results and dashboard ----------
    R["state_stats"].to_csv(os.path.join(RESULTS_DIR, "q1_state_statistics.csv"))
    R["rules"].to_csv(os.path.join(RESULTS_DIR, "q2_association_rules.csv"), index=False)
    R["future"].to_csv(os.path.join(RESULTS_DIR, "q3_forecast_2023_2024.csv"))
    R["cluster_profile"].to_csv(os.path.join(RESULTS_DIR, "q4_hotspots.csv"))
    html_path = export_dashboard_html(R, "ROBERT_dashboard.html")   # deliverable at the project root
    print(f"STEP 4 — static dashboard exported to {html_path}")
    R["app"] = build_dashboard(R)
    if launch_dashboard:
        run_dashboard(R["app"], port=8050)
    return R


# In[11]:


# Main block: entry point of the project (runs the pipeline and launches the dashboard)
if __name__ == "__main__":
    results = main(launch_dashboard=os.environ.get("RUN_DASHBOARD", "1") == "1")


# ## 5. Results and interpretation (key findings)
# 
# **Data quality.** The raw file has 68,693 rows. Removing the 590 state segments leaves **68,103 distinct tornadoes**. Property loss is missing for 40 % of the rows, so all loss figures are **lower bounds**.
# 
# **Q1 · Grouping (with the external Census dataset).**
# - **Texas** has the most tornadoes (9,212), but once the count is divided by the state's area, **Oklahoma is the most exposed state** (225.8 tornadoes per 10,000 km²), ahead of Florida (208.9), Kansas (206.1) and Mississippi (204.1).
# - In fatalities **per million inhabitants**, the ranking changes: **Arkansas (129.1), Alabama (99.7) and Mississippi (96.6)** lead, ahead of Oklahoma (79.7), while Texas falls to 19.7. The Mid-South / Southeast is where tornadoes are **deadliest for the population**.
# - **Weak tornadoes (EF0-1) increased almost fourfold** between the 1950s (2,899) and the 2000s (11,423), while **strong ones (EF2-3) decreased** (1,746 → 1,143). This matches better **detection** (Doppler radar, storm spotters) and stricter rating practices, not a real increase in dangerous tornadoes. This is why Q3 starts in 1995 and Q4 excludes EF0.
# - The deadliest tornado is the **Joplin (MO) EF5 of 22 May 2011: 158 deaths, 1,150 injuries**.
# 
# **Q2 · Frequent patterns (Apriori).**
# - A violent tornado (EF4-5) kills someone in **61 % of cases (lift ≈ 29)**, compared with about 2 % for an average tornado.
# - Without knowing the EF rating, **`Southeast ∧ long track ∧ wide` ⇒ fatal** has a confidence of **27 % (lift 12.5)**. This is the most dangerous context that can be observed directly.
# - Being in the **Southeast multiplies the risk of casualties by 1.5 (lift 1.52)**, while being in the **Great Plains lowers it (lift 0.60)**. At **night in the Southeast**, the lift rises to **1.87**.
# 
# **Q3 · Forecasting (temporal).**
# - On the 2020-2022 test period, **SARIMA and Holt-Winters reduce the RMSE by about 35 %** compared with the seasonal naïve baseline (RMSE ≈ 70 vs 107 tornadoes/month).
# - The SARIMA forecast is **about 1,040 tornadoes per year for 2023 and 2024**, with a **peak in May (about 250)**. The 95 % intervals are wide because single outbreak days, such as 27 April 2011, cannot be predicted at a monthly scale.
# 
# **Q4 · Spatial clustering (DBSCAN) and spatio-temporal shift.**
# - Two main hotspots of significant tornadoes stand out: **H1 Tornado Alley (OK-TX-AR, 2,113 EF2+, 17 %)** and **H2 Dixie Alley (MS-AL-LA, 1,335 EF2+, 11 %)**, followed by the Upper Midwest (IA-SD-MN) and the Ohio Valley (IN-KY-IL).
# - **Dixie Alley is the deadliest hotspot: 60.8 deaths per 100 significant tornadoes, against 52.7 in Tornado Alley.** Its share of tornadoes after dark is *not* higher (46 % vs 50 %), so darkness alone does not explain this gap. Other hypotheses to explore with additional data include housing type (mobile homes), forest cover that reduces visibility, and population density.
# - The **mean location of EF1+ tornadoes moved about 200 km east between the 1950s and the 2010s** (about 270 km if we include 2020-2022). This supports the hypothesis that tornado activity is **shifting from Tornado Alley towards Dixie Alley**.
# 
# **Limits.** Reporting bias changes over time, 2020-2022 is a partial decade, the population figures come from 2013 for every year, and silhouette is a weak criterion for density-based clusters.
# 
# **Possible extensions.** Compare the 2023-2024 forecast with the official SPC counts. Add county-level housing data, such as the share of mobile homes, to test the Dixie Alley lethality hypothesis.
