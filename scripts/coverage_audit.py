from datasets import load_dataset
import json
from pathlib import Path
from itertools import combinations
import ast
import pandas as pd

OUT=Path("coverage"); OUT.mkdir(exist_ok=True)
DATASET="eatpizzanot/soccer-dataset"
TARGET={1:"Premier League (England)",5:"La Liga (Spain)",7:"Serie A (Italy)",11:"Bundesliga (Germany)",9:"Ligue 1 (France)"}

def frame(config): return load_dataset(DATASET,config,split="train").to_pandas()
fixtures=frame("fixtures"); leagues=frame("leagues"); teams=frame("teams"); stats=frame("match_stats")
fixtures["date"]=pd.to_datetime(fixtures["date_utc"],errors="coerce",utc=True)
fixtures["match_day"]=fixtures.date.dt.strftime("%Y-%m-%d")
played=fixtures[fixtures["is_played"].fillna(False)].copy()
# European top-five leagues use an August-to-July season boundary.
# July fixtures (notably COVID-delayed 2019/20 matches) belong to the season
# that started the previous August, not to the following season.
season_start_month=played.league_id.map({1:8,5:8,7:8,9:8,11:8}).fillna(7)
played["season_start"]=played.date.dt.year-(played.date.dt.month<season_start_month).astype(int)
# Serie A's COVID-delayed 2019/20 season finished on 2 August 2020.
# Its final ten fixtures must not be moved into 2020/21 by a simple August boundary.
serie_a_covid_final=played.league_id.eq(7) & played.date.dt.strftime("%Y-%m-%d").isin(["2020-08-01","2020-08-02"])
played.loc[serie_a_covid_final,"season_start"]=2019
played["season"]=played.season_start.astype("Int64").astype(str)+"/"+(played.season_start+1).astype("Int64").astype(str)
team_key=next((c for c in ["id","team_id"] if c in teams),None)
team_name_key=next((c for c in ["name","team_name"] if c in teams),None)
team_map=dict(zip(teams[team_key],teams[team_name_key])) if team_key and team_name_key else {}
league_key=next((c for c in ["id","league_id"] if c in leagues),None)
name_key=next((c for c in ["name","league_name"] if c in leagues),None)
country_key=next((c for c in ["country","country_name"] if c in leagues),None)
league_lookup={}
if league_key:
 for _,x in leagues.iterrows():
  league_lookup[int(x[league_key])]={"name":x[name_key] if name_key else None,"country":x[country_key] if country_key else None}

dup_keys=["date_utc","home_team_id","away_team_id"]
dup_mask=fixtures.duplicated(dup_keys,keep=False)
dup_groups=[]
for key,g in fixtures.loc[dup_mask].groupby(dup_keys,dropna=False):
 ids=sorted(int(x) for x in g.league_id.dropna().unique())
 dup_groups.append({"date_utc":str(key[0]),"home":team_map.get(key[1],str(key[1])),"away":team_map.get(key[2],str(key[2])),
 "league_ids":ids,"league_names":[league_lookup.get(i,{}) for i in ids],"fixture_ids":[int(x) for x in g.id],
 "scores":g[["goals_home","goals_away"]].fillna("NA").astype(str).values.tolist(),
 "source_flags":{c:[str(x) for x in g[c].drop_duplicates().tolist()] for c in ["in_csv","in_pq","merged_rows","merged_football_data"] if c in g}})
stats_cols=[c for c in ["fixture_id","home_shots_total","home_xg","away_xg","known_at"] if c in stats]
stats_small=stats[stats_cols].drop_duplicates("fixture_id")
ps=played.merge(stats_small,left_on="id",right_on="fixture_id",how="left",indicator=True)
season_diag=[]; anomaly_fixtures=[]
for lid,label in TARGET.items():
 g=ps[ps.league_id==lid].copy()
 for season,s in g.groupby("season"):
  teams_in=sorted(set(s.home_team_id.dropna().astype(int))|set(s.away_team_id.dropna().astype(int)))
  appearances=pd.concat([s.home_team_id,s.away_team_id]).value_counts()
  team_counts=[{"team_id":int(t),"team":team_map.get(t,str(t)),"matches":int(n)} for t,n in appearances.items()]
  season_diag.append({"league_id":lid,"league":label,"season":str(season),"matches":int(len(s)),
   "unique_date_home_away":int(s[dup_keys].drop_duplicates().shape[0]),"unique_teams":len(teams_in),
   "team_match_count_min":int(appearances.min()) if len(appearances) else None,
   "team_match_count_max":int(appearances.max()) if len(appearances) else None,"team_match_counts":team_counts,
   "months":{str(k):int(v) for k,v in s.date.dt.month.value_counts().sort_index().items()},
   "status_norm":{str(k):int(v) for k,v in s.status_norm.fillna("NA").value_counts().items()} if "status_norm" in s else {},
   "in_csv":{str(k):int(v) for k,v in s.in_csv.fillna("NA").value_counts().items()} if "in_csv" in s else {},
   "in_pq":{str(k):int(v) for k,v in s.in_pq.fillna("NA").value_counts().items()} if "in_pq" in s else {},
   "merged_rows":{str(k):int(v) for k,v in s.merged_rows.fillna("NA").value_counts().items()} if "merged_rows" in s else {},
   "stats_rows":int((s._merge=="both").sum()),
   "shots_home_pct":round(100*s.home_shots_total.notna().mean(),1) if "home_shots_total" in s else None,
   "xg_both_pct":round(100*(s.home_xg.notna()&s.away_xg.notna()).mean(),1) if "home_xg" in s else None})
  if str(season)>="2018/2019" and (len(s) not in (306,308,342,344,380) or len(teams_in) not in (18,20)):
   cols=[c for c in ["id","date_utc","league_id","home_team_id","away_team_id","goals_home","goals_away","status_norm","in_csv","in_pq","merged_rows","merged_football_data"] if c in s]
   for _,row in s[cols].iterrows():
    rec=row.where(pd.notna(row),None).to_dict(); rec["league"]=label
    rec["home_team"]=team_map.get(rec.get("home_team_id"),str(rec.get("home_team_id")))
    rec["away_team"]=team_map.get(rec.get("away_team_id"),str(rec.get("away_team_id")))
    rec["season"]=str(season); anomaly_fixtures.append(rec)

name_groups={}
for tid,name in team_map.items():
 norm=" ".join(str(name).lower().replace(".","").split())
 name_groups.setdefault(norm,[]).append({"team_id":int(tid),"name":str(name)})
team_name_collisions=[v for v in name_groups.values() if len(v)>1]

# Schedule signatures use calendar day, not timestamp: the CSV source often stores 00:00
# while the API source stores kickoff time. This preserves exact match identity across sources.
alias_candidates=[]
for lid,label in TARGET.items():
 lg=played[played.league_id==lid]
 for season,s in lg.groupby("season"):
  ids=sorted(set(s.home_team_id.dropna().astype(int))|set(s.away_team_id.dropna().astype(int)))
  sigs={}
  for tid in ids:
   sig=set()
   for r in s[s.home_team_id.eq(tid)|s.away_team_id.eq(tid)].itertuples():
    home=int(r.home_team_id); away=int(r.away_team_id); is_home=home==tid
    opponent=away if is_home else home
    gf=r.goals_home if is_home else r.goals_away
    ga=r.goals_away if is_home else r.goals_home
    sig.add((str(r.match_day),opponent,is_home,str(gf),str(ga)))
   sigs[tid]=sig
  for a,b in combinations(ids,2):
   A=sigs[a]; B=sigs[b]; overlap=len(A&B); union=len(A|B)
   jaccard=overlap/union if union else 0
   if overlap>=3:
    alias_candidates.append({"league_id":lid,"league":label,"season":str(season),
     "team_a_id":a,"team_a":str(team_map.get(a,a)),"team_a_matches":len(A),
     "team_b_id":b,"team_b":str(team_map.get(b,b)),"team_b_matches":len(B),
     "exact_shared_match_signatures":overlap,"signature_jaccard":round(jaccard,4)})


# Aggregate season-level schedule matches into club-pair evidence.
alias_pair_groups={}
for x in alias_candidates:
 key=(x["league_id"],x["team_a_id"],x["team_b_id"])
 alias_pair_groups.setdefault(key,[]).append(x)
team_alias_pair_summary=[]
for (lid,a,b),items in alias_pair_groups.items():
 exact=sum(x["signature_jaccard"]==1.0 for x in items)
 team_alias_pair_summary.append({
  "league_id":lid,"league":items[0]["league"],
  "team_a_id":a,"team_a":items[0]["team_a"],
  "team_b_id":b,"team_b":items[0]["team_b"],
  "seasons":[x["season"] for x in items],
  "season_count":len(items),"exact_seasons":exact,
  "total_shared_signatures":sum(x["exact_shared_match_signatures"] for x in items),
  "mean_jaccard":round(sum(x["signature_jaccard"] for x in items)/len(items),4),
  "min_jaccard":min(x["signature_jaccard"] for x in items),
  "max_jaccard":max(x["signature_jaccard"] for x in items),
  "review_priority":"high" if exact>=2 else ("medium" if exact==1 else "manual_review")
 })

team_alias_pair_summary.sort(key=lambda x:(x["review_priority"]!="high",-x["exact_seasons"],-x["total_shared_signatures"]))

# Build a conservative canonical team map from repeated schedule evidence.
# Automatic candidates require at least one fully identical season schedule,
# at least 30 shared signatures, and mean Jaccard >= 0.99.
canonical_team_id={}
for x in team_alias_pair_summary:
 if x["exact_seasons"]>=1 and x["total_shared_signatures"]>=30 and x["mean_jaccard"]>=0.99:
  canonical_team_id[int(x["team_b_id"])]=int(x["team_a_id"])

# Explicitly reviewed aliases. Inter/Inter Milan and Ath Bilbao/Athletic Club
# have identical full season schedules across multiple recent seasons; their
# split IDs create 38 phantom extra fixtures in La Liga and Serie A.
# Keep Deportivo La Coruna/La Coruna excluded pending separate review.
reviewed_aliases={6349:159,4643:107}
canonical_team_id.update(reviewed_aliases)

canonical_season_diagnostics=[]
canonical_rows=[]
for lid,label in TARGET.items():
 lg=played[played.league_id==lid].copy()
 lg["canonical_home_id"]=lg.home_team_id.map(lambda z:canonical_team_id.get(int(z),int(z)) if pd.notna(z) else z)
 lg["canonical_away_id"]=lg.away_team_id.map(lambda z:canonical_team_id.get(int(z),int(z)) if pd.notna(z) else z)
 for season,s in lg.groupby("season"):
  key=["match_day","canonical_home_id","canonical_away_id"]
  duplicate_mask=s.duplicated(key,keep=False)
  unique=s.drop_duplicates(key,keep="first")
  appearances=pd.concat([unique.canonical_home_id,unique.canonical_away_id]).value_counts()
  candidate_extra=[{"team_id":int(t),"team":team_map.get(int(t),str(t)),"matches":int(n)}
                   for t,n in appearances.items() if n<=2]
  canonical_season_diagnostics.append({
   "league_id":lid,"league":label,"season":str(season),
   "raw_fixture_rows":int(len(s)),"canonical_unique_fixtures":int(len(unique)),
   "alias_duplicate_rows":int(duplicate_mask.sum()),
   "alias_duplicate_groups":int(s.loc[duplicate_mask].groupby(key,dropna=False).ngroups),
   "canonical_team_count":int(len(appearances)),
   "min_team_appearances":int(appearances.min()) if len(appearances) else None,
   "max_team_appearances":int(appearances.max()) if len(appearances) else None,
   "teams_with_1_or_2_appearances":candidate_extra
  })
  if duplicate_mask.any():
   dup=s.loc[duplicate_mask].copy()
   dup["league"]=label; dup["season"]=str(season)
   canonical_rows.append(dup)


counts=played.groupby("league_id").size().sort_values(ascending=False).head(120)
top=[{"league_id":int(lid),"matches":int(n),**league_lookup.get(int(lid),{})} for lid,n in counts.items()]
pairs={}
for x in dup_groups:
 ids=x["league_ids"]
 for i in range(len(ids)):
  for j in range(i+1,len(ids)):
   k=f"{ids[i]}|{ids[j]}"; pairs[k]=pairs.get(k,0)+1

# Export complete review tables instead of relying on a small JSON sample.
# These files are diagnostic only: no fixtures or teams are deleted or merged.
# Profile every league ID involved in cross-league collisions, not only duplicated rows.
# This establishes whether an ID contains a coherent independent competition or a copied schedule.
suspect_ids=sorted({int(z) for x in dup_groups if len(x["league_ids"])>1 for z in x["league_ids"]})
suspect=fixtures[fixtures.league_id.isin(suspect_ids)].copy()
suspect["home_team_name"]=suspect.home_team_id.map(team_map)
suspect["away_team_name"]=suspect.away_team_id.map(team_map)
league_profiles=[]
for lid, lg in suspect.groupby("league_id"):
    tids=sorted(set(lg.home_team_id.dropna().astype(int))|set(lg.away_team_id.dropna().astype(int)))
    league_profiles.append({
        "league_id":int(lid),
        "league_name":league_lookup.get(int(lid),{}).get("name"),
        "league_country":league_lookup.get(int(lid),{}).get("country"),
        "fixture_rows":int(len(lg)),
        "played_rows":int(lg.is_played.fillna(False).sum()) if "is_played" in lg else None,
        "date_min":str(lg.date.min()) if "date" in lg else str(pd.to_datetime(lg.date_utc,errors="coerce",utc=True).min()),
        "date_max":str(lg.date.max()) if "date" in lg else str(pd.to_datetime(lg.date_utc,errors="coerce",utc=True).max()),
        "unique_teams":int(len(tids)),
        "team_names":sorted(set(lg.home_team_name.dropna().astype(str))|set(lg.away_team_name.dropna().astype(str))),
        "in_csv_true":int(lg.in_csv.fillna(False).astype(bool).sum()) if "in_csv" in lg else None,
        "in_pq_true":int(lg.in_pq.fillna(False).astype(bool).sum()) if "in_pq" in lg else None,
        "merged_rows_zero":int((pd.to_numeric(lg.merged_rows,errors="coerce")==0).sum()) if "merged_rows" in lg else None,
        "merged_football_data_true":int(lg.merged_football_data.fillna(False).astype(bool).sum()) if "merged_football_data" in lg else None
    })
pd.DataFrame(league_profiles).sort_values("league_id").to_csv(OUT/"suspect_league_profiles.csv",index=False)
suspect_cols=[c for c in ["id","date_utc","league_id","home_team_id","away_team_id","home_team_name","away_team_name",
    "goals_home","goals_away","status","status_norm","is_played","in_csv","in_pq","merged_rows","merged_football_data"] if c in suspect]
suspect[suspect_cols].to_csv(OUT/"suspect_league_all_fixtures.csv",index=False)

# Expand suspicious league profiles to the team and season level.
# This helps separate legitimate league membership from cross-league contamination.
team_rows = []
for side, id_col, name_col in [
    ("home", "home_team_id", "home_team_name"),
    ("away", "away_team_id", "away_team_name")
]:
    part = suspect[["league_id", "date_utc", id_col, name_col, "in_csv", "in_pq",
                    "merged_rows", "merged_football_data"]].copy()
    part = part.rename(columns={id_col: "team_id", name_col: "team_name"})
    part["side"] = side
    team_rows.append(part)
suspect_team_rows = pd.concat(team_rows, ignore_index=True)
suspect_team_rows["date"] = pd.to_datetime(suspect_team_rows["date_utc"], errors="coerce", utc=True)
team_profiles = []
for (lid, tid), g in suspect_team_rows.groupby(["league_id", "team_id"], dropna=False):
    team_profiles.append({
        "league_id": int(lid),
        "league_name": league_lookup.get(int(lid), {}).get("name"),
        "league_country": league_lookup.get(int(lid), {}).get("country"),
        "team_id": int(tid) if pd.notna(tid) else None,
        "team_name": str(g.team_name.dropna().iloc[0]) if g.team_name.notna().any() else None,
        "appearances": int(len(g)),
        "home_appearances": int((g.side == "home").sum()),
        "away_appearances": int((g.side == "away").sum()),
        "date_min": str(g.date.min()),
        "date_max": str(g.date.max()),
        "in_csv_true": int(g.in_csv.fillna(False).astype(bool).sum()),
        "in_pq_true": int(g.in_pq.fillna(False).astype(bool).sum()),
        "merged_rows_zero": int((pd.to_numeric(g.merged_rows, errors="coerce") == 0).sum()),
        "merged_football_data_true": int(g.merged_football_data.fillna(False).astype(bool).sum())
    })
pd.DataFrame(team_profiles).sort_values(["league_id", "appearances"], ascending=[True, False]).to_csv(
    OUT/"suspect_league_team_profiles.csv", index=False
)

suspect["season_year"] = pd.to_datetime(suspect.date_utc, errors="coerce", utc=True).dt.year
season_profiles = []
for (lid, year), g in suspect.groupby(["league_id", "season_year"], dropna=False):
    season_profiles.append({
        "league_id": int(lid),
        "league_name": league_lookup.get(int(lid), {}).get("name"),
        "league_country": league_lookup.get(int(lid), {}).get("country"),
        "calendar_year": int(year) if pd.notna(year) else None,
        "fixture_rows": int(len(g)),
        "played_rows": int(g.is_played.fillna(False).sum()) if "is_played" in g else None,
        "unique_teams": int(pd.concat([g.home_team_id, g.away_team_id]).nunique()),
        "in_csv_true": int(g.in_csv.fillna(False).astype(bool).sum()),
        "in_pq_true": int(g.in_pq.fillna(False).astype(bool).sum()),
        "merged_rows_zero": int((pd.to_numeric(g.merged_rows, errors="coerce") == 0).sum()),
        "merged_football_data_true": int(g.merged_football_data.fillna(False).astype(bool).sum())
    })
pd.DataFrame(season_profiles).sort_values(["league_id", "calendar_year"]).to_csv(
    OUT/"suspect_league_season_profiles.csv", index=False
)

dup_df=fixtures.loc[dup_mask].copy()
dup_df["home_team"]=dup_df.home_team_id.map(team_map)
dup_df["away_team"]=dup_df.away_team_id.map(team_map)
dup_df["league_name"]=dup_df.league_id.map(lambda x: league_lookup.get(int(x),{}).get("name") if pd.notna(x) else None)
dup_df["league_country"]=dup_df.league_id.map(lambda x: league_lookup.get(int(x),{}).get("country") if pd.notna(x) else None)
dup_df.to_csv(OUT/"duplicate_fixture_rows.csv",index=False)

dup_groups_df=pd.DataFrame(dup_groups)
dup_groups_df.to_csv(OUT/"duplicate_fixture_groups.csv",index=False)
cross_df=pd.DataFrame([x for x in dup_groups if len(x["league_ids"])>1])
cross_df.to_csv(OUT/"cross_league_duplicate_groups.csv",index=False)

cross_pair_rows=[]
for x in dup_groups:
 if len(x["league_ids"])>1:
  ids=x["league_ids"]
  pair="|".join(map(str,ids))
  cross_pair_rows.append({"league_pair":pair,"date_utc":x["date_utc"],"home":x["home"],"away":x["away"],
   "fixture_ids":"|".join(map(str,x["fixture_ids"])),"scores":str(x["scores"]),
   "source_flags":json.dumps(x["source_flags"],ensure_ascii=False)})
cross_pairs_df=pd.DataFrame(cross_pair_rows)
if not cross_pairs_df.empty:
 pair_summary=cross_pairs_df.groupby("league_pair").agg(
  duplicate_groups=("league_pair","size"),
  distinct_dates=("date_utc","nunique"),
  distinct_home_away=("home","nunique")
 ).reset_index().sort_values("duplicate_groups",ascending=False)
 pair_summary["league_names"]=pair_summary.league_pair.map(
  lambda z:" / ".join(str(league_lookup.get(int(i),{}).get("country"))+" "+str(league_lookup.get(int(i),{}).get("name")) for i in z.split("|")))
 # Preserve row-level provenance. The previous version aggregated unique flag values
 # and then tested for both True and False inside each column, which could not
 # distinguish the actual source pattern and labelled nearly everything manual_review.
 source_audit=[]
 provenance_rows=[]
 for pair, group in cross_pairs_df.groupby("league_pair"):
  fixture_ids=set()
  score_conflicts=0
  for _, row in group.iterrows():
   ids=[int(z) for z in str(row["fixture_ids"]).split("|") if z]
   fixture_ids.update(ids)
   scores=ast.literal_eval(row["scores"]) if isinstance(row["scores"],str) else []
   if len({tuple(x) for x in scores})>1: score_conflicts+=1
  rows=dup_df[dup_df.id.isin(fixture_ids)].copy()
  per_league=[]
  for lid, lg in rows.groupby("league_id"):
   per_league.append({
    "league_id":int(lid),
    "league":str(league_lookup.get(int(lid),{}).get("name")),
    "country":str(league_lookup.get(int(lid),{}).get("country")),
    "fixture_rows":int(len(lg)),
    "in_csv_true":int(lg.in_csv.fillna(False).astype(bool).sum()) if "in_csv" in lg else None,
    "in_pq_true":int(lg.in_pq.fillna(False).astype(bool).sum()) if "in_pq" in lg else None,
    "merged_rows_zero":int((pd.to_numeric(lg.merged_rows,errors="coerce")==0).sum()) if "merged_rows" in lg else None,
    "merged_football_data_true":int(lg.merged_football_data.fillna(False).astype(bool).sum()) if "merged_football_data" in lg else None,
    "unique_teams":int(pd.concat([lg.home_team_id,lg.away_team_id]).nunique()),
    "team_samples":sorted(set(lg.home_team.dropna().astype(str))|set(lg.away_team.dropna().astype(str)))[:12]
   })
  source_audit.append({
   "league_pair":pair,
   "league_names":" / ".join(str(league_lookup.get(int(i),{}).get("country"))+" "+str(league_lookup.get(int(i),{}).get("name")) for i in pair.split("|")),
   "duplicate_groups":int(len(group)),
   "score_conflict_groups":int(score_conflicts),
   "date_min":str(group.date_utc.min()),
   "date_max":str(group.date_utc.max()),
   "source_provenance_by_league":json.dumps(per_league,ensure_ascii=False),
   "assessment":"critical_cross_league_identity_collision"
  })
  for _, rr in rows.iterrows():
   provenance_rows.append({
    "league_pair":pair,"fixture_id":int(rr.id),"date_utc":rr.date_utc,
    "league_id":int(rr.league_id),"league_name":rr.get("league_name"),
    "league_country":rr.get("league_country"),"home_team":rr.get("home_team"),
    "away_team":rr.get("away_team"),"home_team_id":int(rr.home_team_id),
    "away_team_id":int(rr.away_team_id),"goals_home":rr.goals_home,
    "goals_away":rr.goals_away,"in_csv":rr.get("in_csv"),"in_pq":rr.get("in_pq"),
    "merged_rows":rr.get("merged_rows"),"merged_football_data":rr.get("merged_football_data")
   })
 pd.DataFrame(source_audit).sort_values("duplicate_groups",ascending=False).to_csv(OUT/"cross_league_mapping_audit.csv",index=False)
 pd.DataFrame(provenance_rows).to_csv(OUT/"cross_league_fixture_provenance.csv",index=False)
 pair_summary.to_csv(OUT/"cross_league_pair_summary.csv",index=False)
 cross_pairs_df.to_csv(OUT/"cross_league_pair_examples.csv",index=False)

pd.DataFrame(alias_candidates).to_csv(OUT/"team_alias_season_evidence.csv",index=False)
pd.DataFrame(team_alias_pair_summary).to_csv(OUT/"team_alias_pair_summary.csv",index=False)
pd.DataFrame(canonical_season_diagnostics).to_csv(OUT/"canonical_season_diagnostics.csv",index=False)
if canonical_rows:
 pd.concat(canonical_rows,ignore_index=True).to_csv(OUT/"team_alias_duplicate_fixtures.csv",index=False)
pd.DataFrame(anomaly_fixtures).to_csv(OUT/"top5_anomaly_fixtures.csv",index=False)

# Match-level detail for all recent top-five seasons allows schedule-level review
# of over-counts, repeated pairings and source provenance.
detail_cols=[c for c in ["id","date_utc","match_day","league_id","home_team_id","away_team_id",
 "goals_home","goals_away","status_norm","in_csv","in_pq","merged_rows",
 "merged_football_data","_merge"] if c in ps]
top5_details=ps[(ps.league_id.isin(TARGET)) & (ps.season>="2018/2019")][detail_cols].copy()
top5_details["league"]=top5_details.league_id.map(TARGET)
top5_details["home_team"]=top5_details.home_team_id.map(team_map)
top5_details["away_team"]=top5_details.away_team_id.map(team_map)
top5_details.to_csv(OUT/"top5_season_match_details.csv",index=False)

report={"fixtures_total":int(len(fixtures)),"played_total":int(len(played)),
 "played_date_min":str(played.date.min()),"played_date_max":str(played.date.max()),
 "fixture_id_duplicates":int(fixtures.id.duplicated().sum()),
 "duplicate_key_rows":int(dup_mask.sum()),"duplicate_key_groups":len(dup_groups),
 "duplicate_groups_cross_league":sum(len(x["league_ids"])>1 for x in dup_groups),
 "duplicate_groups_score_conflicts":sum(len(set(map(tuple,x["scores"])))>1 for x in dup_groups),
 "cross_league_pair_counts":dict(sorted(pairs.items(),key=lambda x:-x[1])[:150]),
 "duplicate_samples":dup_groups[:250],"league_metadata":leagues.where(pd.notna(leagues),None).to_dict("records"),
 "top_120_played_leagues":top,"top5_season_diagnostics":season_diag,
 "anomaly_season_fixtures":anomaly_fixtures,"team_name_collisions":team_name_collisions,
 "team_alias_candidates":alias_candidates,"team_alias_pair_summary":team_alias_pair_summary,
 "canonical_team_id_map":{str(k):int(v) for k,v in canonical_team_id.items()},
 "canonical_season_diagnostics":canonical_season_diagnostics,"match_stats_rows":int(len(stats)),
 "match_stats_duplicate_fixture_ids":int(stats.fixture_id.duplicated().sum()),
 "played_missing_scores":int(played[["goals_home","goals_away"]].isna().any(axis=1).sum())}
(OUT/"coverage_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
print(json.dumps({k:v for k,v in report.items() if k not in ["duplicate_samples","league_metadata","top_120_played_leagues","top5_season_diagnostics","anomaly_season_fixtures","team_name_collisions","team_alias_candidates"]},ensure_ascii=False,indent=2))
print("ANOMALY FIXTURES",len(anomaly_fixtures),"TEAM NAME COLLISIONS",len(team_name_collisions),"EXACT SCHEDULE ALIASES",len(alias_candidates))
