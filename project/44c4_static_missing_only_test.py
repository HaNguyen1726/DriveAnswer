#!/usr/bin/env python3
"""
44c4_static_missing_only_test.py

Fast diagnostic for exactly the cases that were previously skipped:
QF_MAP_RELATION and QF_SPATIAL_RELATION.

No Qwen inference. It exercises the same 44c4 graph recovery,
observation recovery, and filesystem image resolution used by the benchmark.
"""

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
ready = root / "driveanswer_mini_reconciled_v4" / "mini_benchmark_ready.jsonl"

rows = [
    json.loads(line)
    for line in ready.read_text(encoding="utf-8").splitlines()
    if line.strip()
]

static = [
    r for r in rows
    if r.get("question_family") in {"QF_MAP_RELATION", "QF_SPATIAL_RELATION"}
]

ok = 0
fail = 0

for i, rec in enumerate(static, 1):
    image_records = x.b._static_graph_image_records(rec)

    paths = []
    for im in image_records:
        p = x._resolve_image_path_robust(
            im.get("filename"),
            root,
            nus_root,
        )
        paths.append(p)

    good = bool(image_records) and all(p is not None and p.exists() for p in paths)

    if good:
        ok += 1
        print(
            f"[{i:02d}/{len(static)}] OK   "
            f"{rec.get('case_id')} "
            f"images={len(paths)} "
            f"{' | '.join(str(p) for p in paths)}"
        )
    else:
        fail += 1
        print(
            f"[{i:02d}/{len(static)}] FAIL "
            f"{rec.get('case_id')} "
            f"records={len(image_records)} "
            f"filenames={[im.get('filename') for im in image_records]} "
            f"resolved={[str(p) if p else None for p in paths]}"
        )

print("\n=== STATIC MISSING-IMAGE DIAGNOSTIC ===")
print(f"static cases: {len(static)}")
print(f"resolved:     {ok}")
print(f"unresolved:   {fail}")

if fail:
    raise SystemExit(2)
