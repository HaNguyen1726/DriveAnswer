#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WRAPPER = HERE / "44c4_benchmark_qwen_static_image_path_recovery.py"

if not WRAPPER.exists():
    raise SystemExit(f"Missing {WRAPPER}")

spec = importlib.util.spec_from_file_location("driveanswer44c4", WRAPPER)
x = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(x)

root = Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion"
nus_root = Path.home() / "Desktop/nuscenes"

ready = (
    root
    / "driveanswer_mini_static_only"
    / "mini_benchmark_ready.jsonl"
)

rows = [
    json.loads(line)
    for line in ready.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

answer_choices = x.m.family_answer_choices(rows)

for i, rec in enumerate(rows, 1):
    fam = rec.get("question_family")

    choices = answer_choices.get(
        fam,
        [
            str(rec.get("reference_answer") or "").upper(),
            "ABSTAIN",
        ],
    )

    messages, ims, sizes, missing = x.m.build_messages(
        rec,
        choices,
        root,
        nus_root,
        fewshot_examples=None,
    )

    grounding = x.m.grounding_gold(rec, ims) if ims else []

    print(f"[{i:02d}/{len(rows)}] {rec.get('case_id')}")
    print(f"  family={fam}")
    print(f"  image_records={len(ims)}")
    print(f"  missing={missing}")
    print(f"  grounding_gold={len(grounding)}")

    if ims:
        print(
            "  filenames="
            + str([im.get("filename") for im in ims])
        )

    print()

