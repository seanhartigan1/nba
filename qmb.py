# nba_shot_analysis.py

import pandas as pd
import numpy as np
import statsmodels.api as sm

# -----------------------------
# 1. LOAD DATA
# -----------------------------
file_path = "C:/Users/seanh/Downloads/nbaShots04_05.csv"  # CHANGE THIS

df = pd.read_csv(file_path)

print("\n--- DATA LOADED ---\n")


# -----------------------------
# 2. COLUMN DESCRIPTIONS
# -----------------------------
print("\n--- COLUMN DESCRIPTIONS ---\n")

column_descriptions = {
    "GRID_TYPE": "Type of data grid (usually Shot Chart Detail)",
    "GAME_ID": "Unique identifier for each game",
    "GAME_EVENT_ID": "Unique identifier for each play/event",
    "PLAYER_ID": "Unique player ID",
    "PLAYER_NAME": "Player name",
    "TEAM_ID": "Team ID",
    "TEAM_NAME": "Team name",
    "PERIOD": "Quarter of the game (1–4, OT)",
    "MINUTES_REMAINING": "Minutes remaining in the quarter",
    "SECONDS_REMAINING": "Seconds remaining in the minute",
    "EVENT_TYPE": "Outcome of shot (Made Shot or Missed Shot)",
    "ACTION_TYPE": "Specific shot type (e.g., Jump Shot, Layup)",
    "SHOT_TYPE": "2PT Field Goal or 3PT Field Goal",
    "SHOT_ZONE_BASIC": "Basic court area (Paint, Mid-Range, etc.)",
    "SHOT_ZONE_AREA": "Left/Right/Center side of court",
    "SHOT_ZONE_RANGE": "Distance category of shot",
    "SHOT_DISTANCE": "Exact distance in feet",
    "LOC_X": "Horizontal court coordinate",
    "LOC_Y": "Vertical court coordinate",
    "SHOT_ATTEMPTED_FLAG": "1 = shot attempted",
    "SHOT_MADE_FLAG": "1 = shot made, 0 = missed",
    "GAME_DATE": "Date of the game",
    "HTM": "Home team abbreviation",
    "VTM": "Visitor team abbreviation"
}

for col in df.columns:
    print(f"{col}: {column_descriptions.get(col, 'No description available')}")


# -----------------------------
# 3. SUMMARY STATISTICS + INSIGHTS
# -----------------------------
print("\n--- SUMMARY STATISTICS ---\n")

print(df.describe())

print("\n--- SUMMARY INSIGHTS ---\n")

# Overall FG%
fg_pct = df["SHOT_MADE_FLAG"].mean()
print(f"Overall FG%: {fg_pct:.2%}")

# FG% by shot type
fg_by_type = df.groupby("SHOT_TYPE")["SHOT_MADE_FLAG"].mean()
print("\nFG% by Shot Type:")
print(fg_by_type)

# FG% by zone
fg_by_zone = df.groupby("SHOT_ZONE_BASIC")["SHOT_MADE_FLAG"].mean().sort_values(ascending=False)
print("\nFG% by Shot Zone:")
print(fg_by_zone)

# Time pressure insight
df["TIME_REMAINING"] = df["MINUTES_REMAINING"] * 60 + df["SECONDS_REMAINING"]

clutch = df[df["TIME_REMAINING"] <= 30]
non_clutch = df[df["TIME_REMAINING"] > 30]

if not clutch.empty:
    clutch_pct = clutch["SHOT_MADE_FLAG"].mean()
    non_clutch_pct = non_clutch["SHOT_MADE_FLAG"].mean()

    print("\nClutch FG% (last 30 sec): {:.2%}".format(clutch_pct))
    print("Non-Clutch FG%: {:.2%}".format(non_clutch_pct))


# -----------------------------
# 4. LOGISTIC REGRESSION
# -----------------------------
print("\n--- LOGISTIC REGRESSION ---\n")

# Prepare regression dataset
reg_df = df[[
    "SHOT_MADE_FLAG",
    "SHOT_DISTANCE",
    "PERIOD"
]].dropna()

X = reg_df[["SHOT_DISTANCE", "PERIOD"]]
y = reg_df["SHOT_MADE_FLAG"]

# Add constant
X = sm.add_constant(X)

model = sm.Logit(y, X).fit()

print(model.summary())


# -----------------------------
# 5. REGRESSION INSIGHT
# -----------------------------
print("\n--- REGRESSION INSIGHT ---\n")

distance_coef = model.params["SHOT_DISTANCE"]
period_coef = model.params["PERIOD"]

if distance_coef < 0:
    print("Shot distance has a negative effect on shot success (farther shots are harder).")
else:
    print("Shot distance unexpectedly increases success rate.")

if period_coef < 0:
    print("Players tend to shoot worse in later periods (fatigue/defense pressure).")
else:
    print("Players perform better in later periods.")


# -----------------------------
# 6. SAVE OUTPUTS
# -----------------------------
df.describe().to_csv("summary_stats.csv")
fg_by_zone.to_csv("fg_by_zone.csv")

print("\n--- FILES SAVED ---")
print("summary_stats.csv")
print("fg_by_zone.csv")

# -------------------------

import pandas as pd
import glob
import os

