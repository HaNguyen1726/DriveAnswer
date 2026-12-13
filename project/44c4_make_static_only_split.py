#!/usr/bin/env python3
import json
from pathlib import Path

root = Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion"
src = root / "driveanswer_mini_reconciled_v4"
dst = root / "driveanswer_mini_static_only"
dst.mkdir(parents=True, exist_ok=True)

ready_in = src / "mini_benchmark_ready.jsonl"
fewshot_in = src / "fewshot_frozen.jsonl"

rows = [
    json.loads(line)
    for line in ready_in.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

keep_fams = {"QF_MAP_RELATION", "QF_SPATIAL_RELATION"}
rows = [r for r in rows if r.get("question_family") in keep_fams]

with (dst / "mini_benchmark_ready.jsonl").open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

if fewshot_in.exists():
    (dst / "fewshot_frozen.jsonl").write_text(
        fewshot_in.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

print(f"Wrote {len(rows)} static cases to {dst}")
