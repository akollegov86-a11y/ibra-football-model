from datasets import load_dataset
import json
from pathlib import Path
import pandas as pd

OUT = Path("coverage")
OUT.mkdir(exist_ok=True)
DATASET = "eatpizzanot/soccer-dataset"

def frame(config):
    return load_dataset(DATASET, config, split="train").to_pandas()

fixtures = frame("fixtures")
leagues = frame("leagues")

fixtures["date"] = pd.to_datetime(fixtures["date_utc"], errors="coerce", utc=True)
played = fixtures[fixtures["is_played"].fillna(False)].copy()
played["year"] = played["date"].dt.year
played["season_start"] = played["date"].dt.year - (played["date"].dt.month < 7).astype(int)

league_cols = list(leagues.columns)
league_key = next((c for c in ["id", "league_id"] if c in leagues.columns), None)
name_key = next((c for c in ["name", "league_name"] if c in leagues.columns), None)
country_key = next((c for c in ["country", "country_name"] if c in leagues.columns), None)
if league_key:
    rename = {league_key: "league_id"}
    if name_key: rename[name_key] = "league_name"
    if country_key: rename[country_key] = "country"
    league_map = leagues.rename(columns=rename)
    keep = [c for c in ["league_id", "league_name", "country"] if c in league_map.columns]
    played = played.merge(league_map[keep].drop_duplicates("league_id"), on="league_id", how="left")

by_year = played.groupby("year").size().to_dict()
by_league = played.groupby("league_id").size().sort_values(ascending=False).head(100)
league_summary = []
for lid, count in by_league.items():
    rows = played[played["league_id"] == lid]
    item = {"league_id": int(lid), "played_matches": int(count),
            "first_date": str(rows["date"].min()), "last_date": str(rows["date"].max())}
    for col in ["league_name", "country"]:
        if col in rows.columns:
            vals = rows[col].dropna()
            item[col] = str(vals.iloc[0]) if len(vals) else None
    league_summary.append(item)

report = {
    "fixtures_total": int(len(fixtures)),
    "played_total": int(len(played)),
    "date_min": str(fixtures["date"].min()),
    "date_max": str(fixtures["date"].max()),
    "played_by_calendar_year": {str(k): int(v) for k,v in by_year.items()},
    "fixture_id_duplicates": int(fixtures["id"].duplicated().sum()) if "id" in fixtures else None,
    "duplicate_date_home_away": int(fixtures.duplicated(["date_utc","home_team_id","away_team_id"]).sum()),
    "played_missing_scores": int(played[["goals_home","goals_away"]].isna().any(axis=1).sum()),
    "league_columns": league_cols,
    "top_100_leagues": league_summary,
}
(OUT / "coverage_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print(json.dumps({k:v for k,v in report.items() if k != "top_100_leagues"}, ensure_ascii=False, indent=2))
print("Top league rows:", json.dumps(league_summary[:20], ensure_ascii=False))
