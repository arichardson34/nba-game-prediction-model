#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
import joblib
import math

HOME_COURT_SPREAD = 2.3   # *Controlled* constant home advantage

def spread_to_prob(spread):
    return 0.5 * (1 + math.erf(spread / (7.0 * math.sqrt(2))))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir","-o", required=True)
    parser.add_argument("--history", required=True)
    parser.add_argument("--home", required=True)
    parser.add_argument("--away", required=True)
    parser.add_argument("--home_b2b", type=int, choices=[0,1], default=0)
    parser.add_argument("--away_b2b", type=int, choices=[0,1], default=0)
    args = parser.parse_args()

    outdir = Path(args.outdir)

    clf = joblib.load(outdir / "clf_homewin.joblib")
    reg_diff = joblib.load(outdir / "reg_pointdiff.joblib")
    reg_total = joblib.load(outdir / "reg_gametotal.joblib")

    with open(outdir / "feature_list.txt","r") as f:
        features = [x.strip() for x in f if x.strip()]

    df = pd.read_excel(args.history)

    # Get the *latest row* for both teams
    home_row = df[df["team_nm_HOME"] == args.home].iloc[-1]
    away_row = df[df["team_nm_AWAY"] == args.away].iloc[-1]

    vals = {}

    # Build differential vector
    vals["ORtg7_DIFF"] = home_row["ORtg_EWMA7_HOME"] - away_row["ORtg_EWMA7_AWAY"]
    vals["DRtg7_DIFF"] = home_row["DRtg_EWMA7_HOME"] - away_row["DRtg_EWMA7_AWAY"]
    vals["eFG7_DIFF"]  = home_row["eFG%_EWMA7_HOME"] - away_row["eFG%_EWMA7_AWAY"]
    vals["TOV7_DIFF"]  = home_row["TOV%_EWMA7_HOME"] - away_row["TOV%_EWMA7_AWAY"]
    vals["ORB7_DIFF"]  = home_row["ORB%_EWMA7_HOME"] - away_row["ORB%_EWMA7_AWAY"]
    vals["FTFGA7_DIFF"] = home_row["FT/FGA_EWMA7_HOME"] - away_row["FT/FGA_EWMA7_AWAY"]
    vals["Pace7_DIFF"] = home_row["Pace_EWMA7_HOME"] - away_row["Pace_EWMA7_AWAY"]

    # Back-to-back differential
    vals["b2b7_DIFF"] = (home_row["b2b_indc_EWMA7_HOME"] - away_row["b2b_indc_EWMA7_AWAY"])
    vals["b2b7_DIFF"] += (args.home_b2b - args.away_b2b)

    X = pd.DataFrame([vals])[features]

    spread = float(reg_diff.predict(X)[0])
    spread += HOME_COURT_SPREAD  # Apply *controlled* home advantage

    total = float(reg_total.predict(X)[0])

    p_home = spread_to_prob(spread)

    print("\n---------------- GAME PREDICTION ----------------")
    print(f"{args.away} @ {args.home}\n")

    if args.home_b2b: print(f"⚠️ {args.home} is on a BACK-TO-BACK")
    if args.away_b2b: print(f"⚠️ {args.away} is on a BACK-TO-BACK")
    if not(args.home_b2b or args.away_b2b): print("No back-to-back flags indicated.\n")

    print(f"Home Win Probability: {p_home*100:.1f}%")
    print(f"Away Win Probability: {(1-p_home)*100:.1f}%")
    print(f"\nProjected Spread (Home - Away): {spread:.2f}")
    print(f"Projected Total Points: {total:.2f}")
    print(f"\nPredicted Winner: {args.home if p_home > 0.5 else args.away}")
    print("--------------------------------------------------\n")

if __name__ == "__main__":
    main()
