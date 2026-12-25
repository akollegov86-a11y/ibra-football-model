# Ibra football model

Research pipeline for an independent football forecasting model.

## Data source
Global Football (Soccer) Data Lake: https://huggingface.co/datasets/eatpizzanot/soccer-dataset
The dataset card reports 673,966 fixtures, with uneven league history. Its xG is a coarse provider estimate, not shot-level xG. Missing xG must remain missing, never be converted to zero.

## First stage
The GitHub Actions workflow downloads the public `fixtures` and `match_stats` configurations and produces a schema/coverage diagnostic artifact. No betting recommendations or model claims are produced at this stage.

Run manually from **Actions → Data audit → Run workflow**. It also runs weekly.

## IbraTIP calculator

Data audit runs on pushes to main, manual dispatch and Mondays. The audit
artifact is preserved before model training. Download ibra-forecast and open
IbraTIP.html locally. The ibra-historical artifact only includes the archive
through 2025/26. Check the last match date of the selected league.
The calculator prices hypothetical matchups. It has no upcoming fixture feed,
lineup checks, live odds or bet execution.

To reproduce with an extracted audit artifact, use Python 3.11+ and run:

    python -m pip install "pandas>=2.1" numpy scipy
    python scripts/forecast.py
    python scripts/test_forecast.py
    python scripts/forecast.py --refresh

The refresh reads final scores from https://football-data.co.uk/data.php
(E0, SP1, I1, D1, F1) for seasons starting in 2026 or later, excluding today.
No bookmaker fields are used. Do not treat an unsuccessful refresh as current.
The historical input covers 2018/19 through 2025/26. Use canonical IDs from
coverage_report.json. Check round-robin schedules, remove duplicate scores,
playouts, relegation play-offs and administrative results. The model uses
regularized attack and defensive weakness, league home and away intercepts,
365-day half-life and a bounded Dixon-Coles adjustment. A previously unseen
club starts at league average. These are score-based rates, not shot xG.

predictions.csv contains monthly rolling out-of-time forecasts from August
2023 using only scores before each month. Reported Brier scores (lower is
better) compare with expanding league frequencies. No historical returns or
advantage over bookmaker odds have been established.
