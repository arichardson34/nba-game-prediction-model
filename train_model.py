#!/usr/bin/env python3
import argparse
from pathlib import Path
import pandas as pd
import joblib

from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", "-i", required=True)
    parser.add_argument("--outdir", "-o", required=True)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    df = pd.read_excel(args.history).copy()

    # ---- Feature Selection (DIFFERENTIAL MODEL) ----
    diff_features = [
        "ORtg7_DIFF", "DRtg7_DIFF",
        "eFG7_DIFF", "TOV7_DIFF", "ORB7_DIFF", "FTFGA7_DIFF",
        "Pace7_DIFF",
        "b2b7_DIFF"
    ]

    # Ensure all required columns exist
    for col in diff_features:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    X = df[diff_features].astype(float)

    # Targets
    y_win = (df["POINT_DIFF"] > 0).astype(int)
    y_diff = df["POINT_DIFF"].astype(float)
    y_total = df["GAME_TOTAL"].astype(float)

    # Train models
    base_clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.12)
    clf = CalibratedClassifierCV(estimator=base_clf, method="sigmoid", cv=3)
    clf.fit(X, y_win)

    reg_diff = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.12)
    reg_diff.fit(X, y_diff)

    reg_total = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.12)
    reg_total.fit(X, y_total)

    # Save outputs
    joblib.dump(clf, outdir / "clf_homewin.joblib")
    joblib.dump(reg_diff, outdir / "reg_pointdiff.joblib")
    joblib.dump(reg_total, outdir / "reg_gametotal.joblib")

    # Save feature list
    with open(outdir / "feature_list.txt", "w") as f:
        for col in diff_features:
            f.write(col + "\n")

    print("\n✅ Training Complete")
    print(f"Saved to: {outdir}")
    print(f"Features Used: {len(diff_features)} → {diff_features}\n")

if __name__ == "__main__":
    main()
