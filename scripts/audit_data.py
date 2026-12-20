from datasets import load_dataset
import json
from pathlib import Path

OUT = Path("audit")
OUT.mkdir(exist_ok=True)
DATASET = "eatpizzanot/soccer-dataset"
CONFIGS = ["fixtures", "match_stats"]

def inspect_config(config):
    ds = load_dataset(DATASET, config, split="train")
    df = ds.to_pandas()
    report = {
        "config": config,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "null_pct": {c: round(float(df[c].isna().mean() * 100), 2) for c in df.columns},
        "sample": df.head(5).where(df.head(5).notna(), None).to_dict(orient="records"),
    }
    # Preserve the full downloaded table for the next modelling stage.
    df.to_parquet(OUT / f"{config}.parquet", index=False)
    return report

reports = []
for config in CONFIGS:
    reports.append(inspect_config(config))

(OUT / "audit_report.json").write_text(
    json.dumps(reports, ensure_ascii=False, indent=2, default=str),
    encoding="utf-8"
)
print(json.dumps(
    [{"config": x["config"], "rows": x["rows"], "columns": x["columns"]} for x in reports],
    ensure_ascii=False,
    indent=2
))
