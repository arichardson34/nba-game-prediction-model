#!/usr/bin/env python3
"""
nba_pipeline.py
Train/update NBA matchup models from a full-game-history Excel file.
Usage:
    python nba_pipeline.py --input 2025_TEAM_STATS.xlsx --outdir nba_predictor_output

This script always retrains when run. For "automatic" retraining we include watcher.py which will call this script when the input file changes.
Requirements:
    pip install pandas numpy scikit-learn joblib openpyxl
"""

import argparse
from pathlib import Path
import pandas as pd, numpy as np, joblib, warnings, time
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score, accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

def build_and_train(input_xlsx: Path, out_dir: Path, ewma_spans=(3,7), gb_iter=80, test_frac=0.2):
    input_xlsx = Path(input_xlsx)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(input_xlsx)
    df.columns = [c.strip() for c in df.columns]

    # Basic validation
    if 'GAME_ID' not in df.columns or 'home_away' not in df.columns or 'team_nm' not in df.columns:
        raise RuntimeError("Dataset must contain columns: GAME_ID, home_away (1=home,0=away), team_nm")

    # find date column if present
    date_col = None
    for c in df.columns:
        if 'date' in c.lower():
            date_col = c
            break
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col])

    # choose team numeric stat columns excluding obvious outcome columns
    exclude_terms = ['win','loss','points','point','score','game_id','home_away','team','date']
    team_stat_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not any(term in c.lower() for term in exclude_terms)]
    if not team_stat_cols:
        raise RuntimeError("No usable numeric team stat columns found. Data needs numeric features.")

    # compute lagged EWMA per team
    sort_by = ['team_nm', date_col] if date_col else ['team_nm']
    df = df.sort_values(by=sort_by).reset_index(drop=True)
    for span in ewma_spans:
        for stat in team_stat_cols:
            ewma_col = f"{stat}_EWMA{span}"
            df[ewma_col] = df.groupby('team_nm')[stat].shift(1).ewm(span=span, adjust=False).mean()

    ewma_cols = [c for c in df.columns if '_EWMA' in c]
    for c in ewma_cols:
        df[c] = df[c].fillna(df[c].mean())

    # pivot to one-row-per-game
    home = df[df['home_away']==1].copy().add_suffix('_HOME')
    away = df[df['home_away']==0].copy().add_suffix('_AWAY')
    home = home.rename(columns={'GAME_ID_HOME':'GAME_ID'})
    away = away.rename(columns={'GAME_ID_AWAY':'GAME_ID'})
    merged = pd.merge(home, away, on='GAME_ID')

    # targets
    if 'POINTS_HOME' in merged.columns and 'POINTS_AWAY' in merged.columns:
        merged['POINTS_HOME'] = merged['POINTS_HOME'].astype(float)
        merged['POINTS_AWAY'] = merged['POINTS_AWAY'].astype(float)
        merged['HOME_WIN'] = (merged['POINTS_HOME'] > merged['POINTS_AWAY']).astype(int)
        merged['POINT_DIFF'] = merged['POINTS_HOME'] - merged['POINTS_AWAY']
        merged['GAME_TOTAL'] = merged['POINTS_HOME'] + merged['POINTS_AWAY']
    else:
        win_home_cols = [c for c in merged.columns if 'win' in c.lower() and c.endswith('_HOME')]
        if win_home_cols:
            merged['HOME_WIN'] = merged[win_home_cols[0]]
            merged['POINT_DIFF'] = np.nan
            merged['GAME_TOTAL'] = np.nan
        else:
            raise RuntimeError("Could not derive targets: need POINTS or WIN columns after merging.")

    # feature engineering (EWMA home/away + diffs)
    home_ewma = [c for c in merged.columns if c.endswith('_HOME') and '_EWMA' in c]
    away_ewma = [c for c in merged.columns if c.endswith('_AWAY') and '_EWMA' in c]
    for h in home_ewma:
        base = h.replace('_HOME','')
        a = base + '_AWAY'
        if a in merged.columns:
            short_base = base.replace('_EWMA','')
            merged[f"{short_base}_DIFF"] = merged[h] - merged[a]

    diff_cols = [c for c in merged.columns if c.endswith('_DIFF')]
    feature_cols = home_ewma + away_ewma + diff_cols
    feature_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(merged[c])]

    if not feature_cols:
        raise RuntimeError("No feature columns found after EWMA creation. Check data/column names.")

    X = merged[feature_cols].fillna(0).astype(float)
    y_win = merged['HOME_WIN'].astype(int)
    y_diff = merged['POINT_DIFF'].astype(float)
    y_total = merged['GAME_TOTAL'].astype(float)

    # train/test split chronologically if possible
    if date_col and ('date_HOME' in merged.columns):
        merged_sorted = merged.sort_values(by='date_HOME')
        split_idx = int(len(merged_sorted)*0.8)
        train_idx = merged_sorted.index[:split_idx]
        test_idx = merged_sorted.index[split_idx:]
    else:
        train_idx, test_idx = train_test_split(merged.index, test_size=test_frac, random_state=42, shuffle=True)

    X_train = X.loc[train_idx]; X_test = X.loc[test_idx]
    y_win_train = y_win.loc[train_idx]; y_win_test = y_win.loc[test_idx]
    y_diff_train = y_diff.loc[train_idx]; y_diff_test = y_diff.loc[test_idx]
    y_total_train = y_total.loc[train_idx]; y_total_test = y_total.loc[test_idx]

    # train models (lightweight defaults)
    clf = HistGradientBoostingClassifier(random_state=42, max_iter=gb_iter)
    reg_diff = HistGradientBoostingRegressor(random_state=42, max_iter=gb_iter)
    reg_total = HistGradientBoostingRegressor(random_state=42, max_iter=gb_iter)

    clf.fit(X_train, y_win_train)
    reg_diff.fit(X_train, y_diff_train.fillna(y_diff_train.mean()))
    reg_total.fit(X_train, y_total_train.fillna(y_total_train.mean()))

    # evaluation
    y_prob = clf.predict_proba(X_test)[:,1]
    evald = {
        'AUC': float(roc_auc_score(y_win_test, y_prob)),
        'Accuracy': float(accuracy_score(y_win_test, clf.predict(X_test))),
        'MAE_PointDiff': float(mean_absolute_error(y_diff_test, reg_diff.predict(X_test))),
        'R2_PointDiff': float(r2_score(y_diff_test, reg_diff.predict(X_test))),
        'MAE_GameTotal': float(mean_absolute_error(y_total_test, reg_total.predict(X_test))),
        'R2_GameTotal': float(r2_score(y_total_test, reg_total.predict(X_test))),
        'n_train': int(len(X_train)), 'n_test': int(len(X_test))
    }

    # save outputs
    joblib.dump(clf, out_dir / "clf_homewin_hgb.joblib")
    joblib.dump(reg_diff, out_dir / "reg_pointdiff_hgb.joblib")
    joblib.dump(reg_total, out_dir / "reg_gametotal_hgb.joblib")
    merged.to_excel(out_dir / "merged_with_ewma.xlsx", index=False)
    with open(out_dir / "feature_list.txt", "w") as fo:
        for c in feature_cols:
            fo.write(c + "\n")
    pd.DataFrame([evald]).to_csv(out_dir / "evaluation_summary.csv", index=False)
    print("Training complete. Outputs written to:", out_dir)
    print("Evaluation:", evald)
    return evald, out_dir

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', '-i', required=True, help='Input Excel file with raw per-team per-game rows')
    parser.add_argument('--outdir', '-o', default='nba_predictor_output', help='Output folder for models and files')
    parser.add_argument('--ewma', nargs='+', type=int, default=[3,7], help='EWMA spans')
    parser.add_argument('--iter', type=int, default=80, help='GB iterations (increase for accuracy)')
    args = parser.parse_args()

    build_and_train(Path(args.input), Path(args.outdir), ewma_spans=tuple(args.ewma), gb_iter=args.iter)

if __name__ == '__main__':
    main()
