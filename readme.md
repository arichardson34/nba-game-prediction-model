# NBA Game Prediction Model

An end-to-end NBA game prediction pipeline built in Python.

## Features
- EWMA-based team performance metrics
- Home / away adjustment
- Back-to-back game handling
- Calibrated win probability predictions
- Point spread and total projections

## Project Structure
- `nba_pipeline.py` – builds merged dataset & EWMA features
- `train_model.py` – trains calibrated models
- `predict.py` – predicts individual matchups
- `data/` – raw input data (not tracked in git)

## Usage
```bash
python nba_pipeline.py --input 2025_TEAM_STATS.xlsx --outdir nba_predictor_output
python train_model.py --history nba_predictor_output/merged_with_ewma.xlsx --outdir nba_predictor_output
python predict.py --outdir nba_predictor_output --history nba_predictor_output/merged_with_ewma.xlsx --home LAL --away GSW
