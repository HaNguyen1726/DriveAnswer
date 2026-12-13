#!/usr/bin/env python3
"""
44c5_make_provisional_usable_split.py

Build a provisional benchmark split containing:
  1. every original V4 READY case outside QF_MAP_RELATION/QF_SPATIAL_RELATION;
  2. only the static MAP/SPATIAL cases that are currently model-input-groundable
     under the repaired 44c4 evaluator.

The frozen few-shot file is copied unchanged. The benchmark runner will continue
to remove frozen few-shot cases from evaluation in the normal way.
"""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

root = Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion"
nus_root = Path.home() / "Desktop/nuscenes"

wrapper = root / "44c4_benchmark_qwen_static_image_path_recovery.py"
src_dir = root / "driveanswer_mini_reconciled_v4"
dst_dir = root / "driveanswer_mini_provisional_usable"
dst_dir.mkdir(parents=True, exist_ok=True)

if not wrapper.exists():
    raise SystemExit(f"Missing {wrapper}")

spec = importlib.util.spec_from_file_location("driveanswer44c4", wrapper)
x = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(x)

ready_path = src_dir / "mini_benchmark_ready.jsonl"
rows = [
    json.loads(line)
    for line in ready_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

answer_choices = x.m.family_answer_choices(rows)
static_fams = {"QF_MAP_RELATION", "QF_SPATIAL_RELATION"}

kept = []
excluded = []

for rec in rows:
    fam = rec.get("question_family")

    # Keep all non-static READY records exactly as before.
    if fam not in static_fams:
        kept.append(rec)
        continue

    choices = answer_choices.get(
        fam,
        [str(rec.get("reference_answer") or "").upper(), "ABSTAIN"],
    )

    _, ims, _, missing = x.m.build_messages(
        rec,
        choices,
        root,
        nus_root,
        fewshot_examples=None,
    )

    gg = x.m.grounding_gold(rec, ims) if ims else []

    if not missing and gg:
        kept.append(rec)
    else:
        excluded.append({
            "case_id": rec.get("case_id"),
            "question_family": fam,
            "missing": missing,
            "grounding_gold_count": len(gg),
        })

with (dst_dir / "mini_benchmark_ready.jsonl").open("w", encoding="utf-8") as f:
    for rec in kept:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

fewshot = src_dir / "fewshot_frozen.jsonl"
if fewshot.exists():
    (dst_dir / "fewshot_frozen.jsonl").write_text(
        fewshot.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

with (dst_dir / "excluded_static_cases.jsonl").open("w", encoding="utf-8") as f:
    for rec in excluded:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

print("=== PROVISIONAL USABLE SPLIT ===")
print("original READY:", len(rows))
print("kept:", len(kept))
print("excluded static:", len(excluded))
print("kept by family:", dict(Counter(r.get("question_family") for r in kept)))
print("excluded by family:", dict(Counter(r.get("question_family") for r in excluded)))
print("Wrote:", dst_dir)
