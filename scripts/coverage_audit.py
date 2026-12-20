from datasets import load_dataset
import json
from pathlib import Path
import pandas as pd

OUT = Path("coverage")
OUT.mkdir(exist_ok=True)
DATASET = "eatpizzanot/soccer-dataset"
TARGET_LEAGUES = {
    1: "Premier League (England)",
    5: "La Liga (Spain)",
    7: "Serie A (Italy)",
    11: "Bundesliga (Germany)",
    9: "Ligue 1 (France)",
}

def frame(config):
    return load_dataset(DATASET, config, split="train").to_pandas()

fixtures = frame("fixtures")
leagues = frame("leagues")
stats = frame("match_stats")

fixtures["date"] = pd.to_datetime(fixtures["date_utc"], errors="coerce", utc=True)
played = fixtures[fixtures["is_played"].fillna(False)].copy()
played["year"] = played["date"].dt.year
played["season_start"] = played["date"].dt.year - (played["date"].dt.month < 7).astype(int)
played["season"] = played["season_start"].astype("Int64").astype(str) + "/" + (played["season_start"] + 1).astype("Int64").astype(str)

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

# Duplicate candidates: same exact UTC date/time and same home/away IDs.
dup_keys = ["date_utc", "home_team_id", "away_team_id"]
dup_mask = fixtures.duplicated(dup_keys, keep=False)
dup_rows = fixtures.loc[dup_mask].copy()
dup_groups = []
if len(dup_rows):
    for key, group in dup_rows.groupby(dup_keys, dropna=False):
        scores = group[["goals_home", "goals_away"]].drop_duplicates()
        dup_groups.append({
            "date_utc": str(key[0]),
            "home_team_id": int(key[1]),
            "away_team_id": int(key[2]),
            "rows": int(len(group)),
            "fixture_ids": [int(x) for x in group["id"].tolist()],
            "league_ids": sorted([int(x) for x in group["league_id"].dropna().unique()]),
            "score_variants": scores.fillna("NA").astype(str).values.tolist(),
            "score_conflict": len(scores) > 1,
        })

# Join match statistics without allowing them into the target definition.
stats_cols = [c for c in [
    "fixture_id", "home_shots_total", "away_shots_total",
    "home_shots_on_goal", "away_shots_on_goal",
    "home_xg", "away_xg", "xg_covered", "known_at"
] if c in stats.columns]
stats_small = stats[stats_cols].drop_duplicates("fixture_id")
played_stats = played.merge(stats_small, left_on="id", right_on="fixture_id", how="left", indicator=True)

season_rows = []
for league_id, league_label in TARGET_LEAGUES.items():
    subset = played_stats[played_stats["league_id"] == league_id]
    for season, group in subset.groupby("season", dropna=False):
        n = len(group)
        season_rows.append({
            "league_id": league_id,
            "league": league_label,
            "season": str(season),
            "played_matches": int(n),
            "missing_final_score": int(group[["goals_home", "goals_away"]].isna().any(axis=1).sum()),
            "with_match_stats": int((group["_merge"] == "both").sum()),
            "shots_coverage_pct": round(100 * group["home_shots_total"].notna().mean(), 1) if "home_shots_total" in group else None,
            "shots_on_target_coverage_pct": round(100 * group["home_shots_on_goal"].notna().mean(), 1) if "home_shots_on_goal" in group else None,
            "xg_coverage_pct": round(100 * (group["home_xg"].notna() & group["away_xg"].notna()).mean(), 1) if "home_xg" in group else None,
            "known_at_coverage_pct": round(100 * group["known_at"].notna().mean(), 1) if "known_at" in group else None,
        })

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

now = pd.Timestamp.now(tz="UTC")
report = {
    "fixtures_total": int(len(fixtures)),
    "played_total": int(len(played)),
    "date_min_all_fixtures": str(fixtures["date"].min()),
    "date_max_all_fixtures": str(fixtures["date"].max()),
    "played_date_min": str(played["date"].min()),
    "played_date_max": str(played["date"].max()),
    "played_rows_with_future_date_vs_audit_time": int((played["date"] > now).sum()),
    "audit_time_utc": str(now),
    "played_by_calendar_year": {str(k): int(v) for k,v in by_year.items()},
    "fixture_id_duplicates": int(fixtures["id"].duplicated().sum()) if "id" in fixtures else None,
    "duplicate_key_rows": int(dup_mask.sum()),
    "duplicate_key_groups": int(len(dup_groups)),
    "duplicate_groups_cross_league": int(sum(len(x["league_ids"]) > 1 for x in dup_groups)),
    "duplicate_groups_with_score_conflict": int(sum(x["score_conflict"] for x in dup_groups)),
    "duplicate_groups_sample": dup_groups[:100],
    "played_missing_scores": int(played[["goals_home","goals_away"]].isna().any(axis=1).sum()),
    "season_coverage_top5_european_leagues": season_rows,
    "top_100_leagues": league_summary,
    "match_stats_rows": int(len(stats)),
    "match_stats_duplicate_fixture_ids": int(stats["fixture_id"].duplicated().sum()),
}
(OUT / "coverage_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print(json.dumps({k:v for k,v in report.items() if k not in ["top_100_leagues","duplicate_groups_sample","season_coverage_top5_european_leagues"]}, ensure_ascii=False, indent=2))
print("Top 5 league-season rows:", json.dumps(season_rows[-25:], ensure_ascii=False))
