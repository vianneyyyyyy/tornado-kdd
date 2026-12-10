# 🌪️ Tornado Alley in motion — KDD analysis of U.S. tornadoes (1950-2022)

**Repository:** https://github.com/vianneyyyyyy/tornado-kdd

Final project for **Programming for Data Science** (ESILV, Hugo ALATRISTA-SALAS).

**Team:** Vianney ROBERT (team head) · Lavinia ZOLZETTICH · Simon LECLERCQ · Yohann BADUY

![Dashboard](results/screenshots/dash_q1.png)

## Question
Where, when and under which conditions do tornadoes hit the United States, and is tornado activity shifting from **Tornado Alley** (Plains) towards **Dixie Alley** (Southeast)?

## Datasets
| Dataset | Source | Role |
|---|---|---|
| `data/tornados.csv.gz`: 68,693 tornado records, 1950-2022 | NOAA / NWS **Storm Prediction Center** Severe Weather Database, CSV from [TidyTuesday 2023-05-16](https://github.com/rfordatascience/tidytuesday/tree/master/data/2023/2023-05-16) | Main multidimensional dataset: **temporal** (date, time), **spatial** (state, start/end lat-lon), **analytical** (EF rating, injuries, fatalities, loss, length, width) |
| `data/state-areas.csv`, `state-population.csv`, `state-abbrevs.csv` | U.S. Census Bureau figures, from [jakevdp/data-USstates](https://github.com/jakevdp/data-USstates) | **External dataset (bonus)**: normalises results by area (tornadoes / 10,000 km²) and population (fatalities / million inhabitants) |

## KDD pipeline and queries
| # | Query | Technique | Main result |
|---|---|---|---|
| Q1 | Most exposed states, decade × intensity, deadliest tornadoes | `groupby` count / sum / max + Census normalisation | Oklahoma has the highest density (226 tornadoes per 10,000 km²); Arkansas, Alabama and Mississippi have the highest death rates per million inhabitants |
| Q2 | Conditions that lead to casualties, deaths or violent tornadoes | **Apriori + association rules** (mlxtend) | `Southeast ∧ long track ∧ wide ⇒ fatal`: confidence 27 %, lift 12.5 |
| Q3 | Monthly tornado count, forecast for 2023-2024 | **SARIMA** and **Holt-Winters** vs seasonal naïve baseline | 35 % lower RMSE than the baseline; about 1,040 tornadoes per year forecast |
| Q4 | Hotspots of EF2+ tornadoes, decade centroid drift | **DBSCAN** (haversine, eps = 45 km) | Tornado Alley and Dixie Alley hotspots; the centroid moved about 200 km east since the 1950s |

## Repository structure
```
├── ROBERT_notebook.ipynb     # main deliverable: documented functions + main()
├── ROBERT_dashboard.html     # static, self-contained export of the dashboard (evidence)
├── ROBERT_slides.pdf         # presentation slides
├── app.py                    # same code exported as a script → launches the Dash dashboard
├── data/                     # raw datasets (NOAA + Census)
├── results/
│   ├── screenshots/          # screenshots of the running Dash app (4 tabs)
│   └── q1…q4_*.csv           # result tables of the 4 queries
├── requirements.txt
└── README.md
```

## How to run
```bash
pip install -r requirements.txt
jupyter notebook ROBERT_notebook.ipynb   # Run All: the dashboard opens inline under the last cell
# or
python app.py                            # then open http://127.0.0.1:8050
```
Set `RUN_DASHBOARD=0` to run the pipeline without starting the web server.

## Code conventions
Each step is a function with a header comment giving its **name, input and output**. All functions are called from `main()` at the end of the notebook, and `main()` also launches the dashboard. Every indicator is explained in a Markdown cell: how it is calculated, what it represents, and how to interpret it.
