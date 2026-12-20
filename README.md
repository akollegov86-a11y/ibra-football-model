# Ibra football model

Research pipeline for an independent football forecasting model.

## Data source
Global Football (Soccer) Data Lake: https://huggingface.co/datasets/eatpizzanot/soccer-dataset
The dataset card reports 673,966 fixtures, with uneven league history. Its xG is a coarse provider estimate, not shot-level xG. Missing xG must remain missing, never be converted to zero.

## First stage
The GitHub Actions workflow downloads the public `fixtures` and `match_stats` configurations and produces a schema/coverage diagnostic artifact. No betting recommendations or model claims are produced at this stage.

Run manually from **Actions → Data audit → Run workflow**. It also runs weekly.
