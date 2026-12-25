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

    python -m pip install "pandas>=2.1" numpy scipy scikit-learn "xgboost>=3,<4"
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

## IbraTIP 2 — дополнительные модели
- XGBoost is trained without bookmaker prices, using rolling score/form, venue and rest features. Every same-day fixture uses only earlier dates. The holdout begins in August 2023, with quarterly refits and fixed hyperparameters. Dixon–Coles remains the score-grid model; XGBoost independently estimates 1X2, over/under 2.5 and BTTS. Disagreement is visible rather than hidden in an unvalidated blend.
- For historical diagnostics, Football-Data average closing odds are matched on league, exact date, teams and outcome. Missing matches/odds are excluded and coverage is reported. The fixed, simulated threshold of 5% estimated edge is evaluated on out-of-time predictions, with one hypothetical unit per match/market. Results do not establish future profitability.
- The refreshed calculator includes the Football-Data upcoming schedule. If the feed fails or a club cannot be mapped, the interface reports that. Confirmed lineups and player absences have a separate evidence panel; notes do not change model outputs. This is a research calculator, not a live odds feed or a bet execution tool.

The Data audit workflow now refreshes daily. Open the latest successful run, download the **ibra-forecast** artifact, and extract **IbraTIP.html**. `validation.json` contains the historical comparison. The HTML is portable and works offline; it does not independently fetch new data.

## IbraTIP 2.1 — lineups and injuries
The separate **Lineups and availability** workflow polls every 30 minutes for fixtures in the next three calendar days. It reads FotMob public match pages and ESPN match summaries; for player absences, it cross-checks FotMob with FPL (Premier League) and SamSports (SportMonks, five leagues). The program compares named players, not just counts. Only a complete published XI agreeing across both lineup sources counts as two-source confirmation. A predicted XI never counts as confirmed. For losses, agreement of two sources is shown, conflicts and one-source reports remain explicit. An empty injury list is not proof of full fitness. Player role is an estimate based on season starts or minutes relative to team games (≥60%, ≥25%, or less); missing inputs remain unknown. The sources can be stale or incomplete; no claims about unlisted players are inferred.

The published JSON snapshot is refreshed automatically; the standalone HTML checks it on open, manually and every five minutes while open. The embedded snapshot works offline and is labeled stale after two hours. Match and team identities must match exactly after explicit aliases. No arbitrary adjustment to model probabilities is made from injuries.
