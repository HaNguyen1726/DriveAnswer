#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

root = Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion"
nus_root = Path.home() / "Desktop/nuscenes"

wrapper = root / "44c4_benchmark_qwen_static_image_path_recovery.py"
src_dir = root / "driveanswer_mini_static_only"
dst_dir = root / "driveanswer_mini_static_groundable"
dst_dir.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("driveanswer44c4", wrapper)
x = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(x)

rows = [
    json.loads(line)
    for line in (src_dir / "mini_benchmark_ready.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

answer_choices = x.m.family_answer_choices(rows)

kept = []
rejected = []

for rec in rows:
    fam = rec.get("question_family")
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
        rejected.append({
            "case_id": rec.get("case_id"),
            "family": fam,
            "missing": missing,
            "grounding_gold_count": len(gg),
        })

with (dst_dir / "mini_benchmark_ready.jsonl").open(
    "w", encoding="utf-8"
) as f:
    for rec in kept:
        f.write(json.dumps(rec) + "\n")

fewshot = src_dir / "fewshot_frozen.jsonl"
if fewshot.exists():
    (dst_dir / "fewshot_frozen.jsonl").write_text(
        fewshot.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

with (dst_dir / "excluded_static_cases.jsonl").open(
    "w", encoding="utf-8"
) as f:
    for rec in rejected:
        f.write(json.dumps(rec) + "\n")

print("=== GROUNDABLE STATIC SPLIT ===")
print("input:", len(rows))
print("groundable:", len(kept))
print("excluded:", len(rejected))

for rec in kept:
    print("KEEP", rec.get("case_id"))

print("Wrote:", dst_dir)
