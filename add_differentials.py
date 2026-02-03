#!/usr/bin/env python3
import pandas as pd

df = pd.read_excel("nba_predictor_output/merged_with_ewma.xlsx")

# Mapping pairs for easy calculation
pairs = [
    ("ORtg_EWMA7_HOME", "ORtg_EWMA7_AWAY", "ORtg7_DIFF"),
    ("DRtg_EWMA7_HOME", "DRtg_EWMA7_AWAY", "DRtg7_DIFF"),
    ("eFG%_EWMA7_HOME", "eFG%_EWMA7_AWAY", "eFG7_DIFF"),
    ("TOV%_EWMA7_HOME", "TOV%_EWMA7_AWAY", "TOV7_DIFF"),
    ("ORB%_EWMA7_HOME", "ORB%_EWMA7_AWAY", "ORB7_DIFF"),
    ("FT/FGA_EWMA7_HOME", "FT/FGA_EWMA7_AWAY", "FTFGA7_DIFF"),
    ("Pace_EWMA7_HOME", "Pace_EWMA7_AWAY", "Pace7_DIFF"),
    ("b2b_indc_EWMA7_HOME", "b2b_indc_EWMA7_AWAY", "b2b7_DIFF")
]

for home_col, away_col, diff_col in pairs:
    if home_col in df.columns and away_col in df.columns:
        df[diff_col] = df[home_col] - df[away_col]
    else:
        print(f"⚠️ Missing: {home_col} or {away_col}")

df.to_excel("nba_predictor_output/merged_with_ewma.xlsx", index=False)

print("\n✅ Differential columns added successfully.\n")
