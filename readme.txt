# NBA Game Prediction Model

End-to-end pipeline to:
1) build EWMA features from team stats
2) train models (win probability, spread, total)
3) run single-matchup predictions via CLI

## Quickstart

```bash
python nba_pipeline.py --input 2025_TEAM_STATS.xlsx --outdir nba_predictor_output
python train_model.py --history nba_predictor_output/merged_with_ewma.xlsx --outdir nba_predictor_output
python predict.py --outdir nba_predictor_output --history nba_predictor_output/merged_with_ewma.xlsx --home DEN --away PHX --home_b2b 1
