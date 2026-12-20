from datasets import load_dataset
import json
from pathlib import Path
import pandas as pd

OUT = Path("coverage")
OUT.mkdir(exist_ok=True)
DATASET = "eatpizzanot/soccer-dataset"
TARGET_LEAGUES = {1:"Premier League (England)",5:"La Liga (Spain)",7:"Serie A (Italy)",11:"Bundesliga (Germany)",9:"Ligue 1 (France)"}

def frame(config):
    return load_dataset(DATASET, config, split="train").to_pandas()

fixtures = frame("fixtures")
leagues = frame("leagues")
teams = frame("teams")
stats = frame("match_stats")

fixtures["date"] = pd.to_datetime(fixtures["date_utc"], errors="coerce", utc=True)
played = fixtures[fixtures["is_played"].fillna(False)].copy()
played["year"] = played["date"].dt.year
played["season_start"] = played["date"].dt.year - (played["date"].dt.month < 7).astype(int)
played["season"] = played["season_start"].astype("Int64").astype(str) + "/" + (played["season_start"] + 1).astype("Int64").astype(str)

league_key = next((c for c in ["id","league_id"] if c in leagues.columns), None)
name_key = next((c for c in ["name","league_name"] if c in leagues.columns), None)
country_key = next((c for c in ["country","country_name"] if c in leagues.columns), None)
league_map = pd.DataFrame()
if league_key:
    rename={league_key:"league_id"}
    if name_key: rename[name_key]="league_name"
    if country_key: rename[country_key]="country"
    league_map=leagues.rename(columns=rename)
    keep=[c for c in ["league_id","league_name","country"] if c in league_map.columns]
    played=played.merge(league_map[keep].drop_duplicates("league_id"),on="league_id",how="left")

team_key=next((c for c in ["id","team_id"] if c in teams.columns),None)
team_name_key=next((c for c in ["name","team_name"] if c in teams.columns),None)
team_map={}
if team_key and team_name_key:
    team_map=dict(zip(teams[team_key],teams[team_name_key]))

dup_keys=["date_utc","home_team_id","away_team_id"]
dup_mask=fixtures.duplicated(dup_keys,keep=False)
dup_rows=fixtures.loc[dup_mask].copy()
dup_groups=[]
for key,g in dup_rows.groupby(dup_keys,dropna=False):
    score_variants=g[["goals_home","goals_away"]].drop_duplicates()
    dup_groups.append({
        "date_utc":str(key[0]),"home_team_id":int(key[1]),"away_team_id":int(key[2]),
        "home_team":str(team_map.get(key[1],key[1])),"away_team":str(team_map.get(key[2],key[2])),
        "rows":int(len(g)),"fixture_ids":[int(x) for x in g["id"].tolist()],
        "league_ids":sorted([int(x) for x in g["league_id"].dropna().unique()]),
        "score_variants":score_variants.fillna("NA").astype(str).values.tolist(),
        "score_conflict":len(score_variants)>1,
        "source_flags":{c:[str(x) for x in g[c].drop_duplicates().tolist()] for c in ["in_csv","in_pq","merged_rows","merged_football_data"] if c in g.columns}
    })

stats_cols=[c for c in ["fixture_id","home_shots_total","away_shots_total","home_shots_on_goal","away_shots_on_goal","home_xg","away_xg","xg_covered","known_at"] if c in stats.columns]
stats_small=stats[stats_cols].drop_duplicates("fixture_id")
played_stats=played.merge(stats_small,left_on="id",right_on="fixture_id",how="left",indicator=True)

season_rows=[]
for lid,label in TARGET_LEAGUES.items():
    sub=played_stats[played_stats.league_id==lid].copy()
    for season,g in sub.groupby("season",dropna=False):
        unique_n=g[dup_keys].drop_duplicates().shape[0]
        season_rows.append({
            "league_id":lid,"league":label,"season":str(season),"rows":int(len(g)),
            "unique_date_home_away_keys":int(unique_n),"extra_rows_vs_unique_key":int(len(g)-unique_n),
            "missing_final_score":int(g[["goals_home","goals_away"]].isna().any(axis=1).sum()),
            "with_match_stats":int((g["_merge"]=="both").sum()),
            "shots_coverage_pct":round(100*g["home_shots_total"].notna().mean(),1) if "home_shots_total" in g else None,
            "xg_coverage_pct":round(100*(g["home_xg"].notna()&g["away_xg"].notna()).mean(),1) if "home_xg" in g else None,
            "source_counts":{c:{str(k):int(v) for k,v in g[c].fillna("NA").value_counts().items()} for c in ["in_csv","in_pq","merged_rows","merged_football_data"] if c in g.columns}
        })

# Identify what is being assigned to each target league in inflated seasons.
target_samples={}
for lid,label in TARGET_LEAGUES.items():
    g=played[(played.league_id==lid)&(played.season.isin(["2016/2017","2017/2018","2018/2019","2020/2021"]))]
    target_samples[str(lid)]={
        "league_metadata":league_map[league_map.league_id==lid].head(5).where(pd.notna(league_map[league_map.league_id==lid].head(5)),None).to_dict("records") if len(league_map) else [],
        "sample_matches":g.head(15)[[c for c in ["id","date_utc","league_id","home_team_id","away_team_id","goals_home","goals_away","in_csv","in_pq","merged_rows","merged_football_data"] if c in g.columns]].to_dict("records")
    }

# For each duplicated cross-league key, count the league pairings.
pair_counts={}
for x in dup_groups:
    ids=x["league_ids"]
    if len(ids)>1:
        for i in range(len(ids)):
            for j in range(i+1,len(ids)):
                key=f"{ids[i]}|{ids[j]}"
                pair_counts[key]=pair_counts.get(key,0)+1

by_year=played.groupby("year").size().to_dict()
by_league=played.groupby("league_id").size().sort_values(ascending=False).head(100)
league_summary=[]
for lid,count in by_league.items():
    rows=played[played.league_id==lid]
    item={"league_id":int(lid),"played_matches":int(count),"first_date":str(rows.date.min()),"last_date":str(rows.date.max())}
    for col in ["league_name","country"]:
        if col in rows.columns:
            vals=rows[col].dropna()
            item[col]=str(vals.iloc[0]) if len(vals) else None
    league_summary.append(item)

now=pd.Timestamp.now(tz="UTC")
report={
 "fixtures_total":int(len(fixtures)),"played_total":int(len(played)),
 "played_date_min":str(played.date.min()),"played_date_max":str(played.date.max()),
 "fixture_columns":list(fixtures.columns),"league_columns":list(leagues.columns),"team_columns":list(teams.columns),
 "league_table_sample":leagues.head(20).where(pd.notna(leagues.head(20)),None).to_dict("records"),
 "fixture_id_duplicates":int(fixtures.id.duplicated().sum()),
 "duplicate_key_rows":int(dup_mask.sum()),"duplicate_key_groups":int(len(dup_groups)),
 "duplicate_groups_cross_league":int(sum(len(x["league_ids"])>1 for x in dup_groups)),
 "duplicate_groups_with_score_conflict":int(sum(x["score_conflict"] for x in dup_groups)),
 "cross_league_pair_counts":dict(sorted(pair_counts.items(),key=lambda kv:-kv[1])[:100]),
 "duplicate_groups_sample":dup_groups[:200],
 "played_missing_scores":int(played[["goals_home","goals_away"]].isna().any(axis=1).sum()),
 "season_coverage_top5_european_leagues":season_rows,
 "target_league_diagnostic_samples":target_samples,
 "top_100_leagues":league_summary,
 "match_stats_rows":int(len(stats)),"match_stats_duplicate_fixture_ids":int(stats.fixture_id.duplicated().sum())
}
(OUT/"coverage_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
print(json.dumps({k:v for k,v in report.items() if k not in ["top_100_leagues","duplicate_groups_sample","season_coverage_top5_european_leagues","target_league_diagnostic_samples"]},ensure_ascii=False,indent=2))
print("TOP5 SEASON ROWS",json.dumps(season_rows,ensure_ascii=False))
