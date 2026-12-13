#!/usr/bin/env python3
"""
52e_inspect_remaining_19_unresolved.py

Inspect ONLY the 19 records that remained UNRESOLVED after Stage 52D.

Reads:
  driveanswer_stage52d_resolved_scene_provenance.json
  driveanswer_mini_reconciled_v4/fewshot_frozen.jsonl
  driveanswer_mini_reconciled_v4/gold_frozen_candidates.jsonl

What it does:
- Filters status == UNRESOLVED from Stage 52D.
- Finds the corresponding original V4 record by case_id.
- Prints only provenance-relevant nested fields.
- Separates MAP and SPATIAL unresolved cases.
- Shows source filenames, timestamps, graph IDs, node IDs, instance/track IDs,
  raw_record keys, candidate IDs, and any scene/sample fields that exist.
- Writes a compact JSON containing only these 19 original records + diagnostics.

No split changes. No model calls.

Run:
  python 52e_inspect_remaining_19_unresolved.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


INTEREST_WORDS = (
    "scene",
    "sample",
    "frame",
    "timestamp",
    "filename",
    "graph",
    "node",
    "agent",
    "ego",
    "instance",
    "track",
    "candidate",
    "source",
    "token",
    "record_index",
    "leakage",
)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def walk(obj: Any, path: str = ""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else k
            yield p, v
            yield from walk(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            p = f"{path}[{i}]"
            yield p, v
            yield from walk(v, p)


def compact(v: Any):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, list):
        if len(v) <= 10 and all(isinstance(x, (str, int, float, bool, type(None))) for x in v):
            return v
        return f"<list len={len(v)}>"
    if isinstance(v, dict):
        return f"<dict keys={list(v.keys())[:20]}>"
    return f"<{type(v).__name__}>"


def interesting_fields(r: dict) -> list[dict]:
    out = []
    for p, v in walk(r):
        key = p.split(".")[-1].lower()
        if any(w in key for w in INTEREST_WORDS):
            out.append({"path": p, "value": compact(v)})
    return out


def case_id(r: dict) -> str:
    return str(r.get("case_id") or r.get("question_id") or r.get("id") or "").strip()


def family(r: dict) -> str:
    for p, v in walk(r):
        if p.endswith("question_family") or p.endswith(".family") or p == "family":
            if isinstance(v, str) and v.startswith("QF_"):
                return v
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    ap.add_argument(
        "--family",
        choices=["QF_MAP_RELATION", "QF_SPATIAL_RELATION"],
        default=None,
        help="Optional: inspect only one unresolved family.",
    )
    args = ap.parse_args()

    root = args.root.expanduser().resolve()

    p52d = root / "driveanswer_stage52d_resolved_scene_provenance.json"
    p_few = root / "driveanswer_mini_reconciled_v4" / "fewshot_frozen.jsonl"
    p_gold = root / "driveanswer_mini_reconciled_v4" / "gold_frozen_candidates.jsonl"

    for p in (p52d, p_few, p_gold):
        if not p.exists():
            raise SystemExit(f"Missing required file: {p}")

    stage52d = json.loads(p52d.read_text(encoding="utf-8"))
    unresolved = [
        r for r in stage52d.get("records", [])
        if r.get("status") == "UNRESOLVED"
    ]

    if args.family:
        unresolved = [r for r in unresolved if r.get("question_family") == args.family]

    # Index original V4 records.
    originals = {}
    split_by_case = {}

    for split_name, p in (("V4_FEWSHOT", p_few), ("V4_GOLD", p_gold)):
        for r in read_jsonl(p):
            cid = case_id(r)
            if cid:
                originals[cid] = r
                split_by_case[cid] = split_name

    print("=== STAGE 52E: REMAINING UNRESOLVED ONLY ===")
    print("records selected:", len(unresolved))
    print("family counts:", dict(Counter(r.get("question_family") for r in unresolved)))

    missing_original = []
    output = {
        "selected_count": len(unresolved),
        "family_counts": dict(Counter(r.get("question_family") for r in unresolved)),
        "records": [],
    }

    grouped = defaultdict(list)
    for r in unresolved:
        grouped[r.get("question_family")].append(r)

    for fam in sorted(grouped):
        print(f"\n\n######## {fam} ({len(grouped[fam])}) ########")

        for idx, unresolved_rec in enumerate(grouped[fam], 1):
            cid = unresolved_rec.get("case_id")
            original = originals.get(cid)

            print(f"\n--- {idx}/{len(grouped[fam])} ---")
            print("CASE:", cid)
            print("SPLIT:", unresolved_rec.get("split"))
            print("EXISTING leakage_group:", unresolved_rec.get("existing_leakage_group"))

            print("STAGE52D evidence sources:")
            for src in unresolved_rec.get("evidence_sources", []):
                print(" ", json.dumps(src, ensure_ascii=False))

            if original is None:
                print("ORIGINAL RECORD: NOT FOUND")
                missing_original.append(cid)
                continue

            fields = interesting_fields(original)

            print("ORIGINAL provenance-related nested fields:")
            for item in fields:
                print(f"  {item['path']} = {item['value']}")

            output["records"].append({
                "case_id": cid,
                "question_family": fam,
                "split": split_by_case.get(cid),
                "existing_leakage_group": original.get("leakage_group"),
                "stage52d_evidence_sources": unresolved_rec.get("evidence_sources", []),
                "interesting_fields": fields,
                "original_record": original,
            })

    if missing_original:
        raise SystemExit(f"Could not find {len(missing_original)} original V4 records: {missing_original[:10]}")

    suffix = "all" if not args.family else args.family.lower()
    out = root / f"driveanswer_stage52e_remaining_unresolved_{suffix}.json"
    out.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== SUMMARY ===")
    print("selected:", len(unresolved))
    print("original records found:", len(output["records"]))
    print("written:", out)
    print("No split changes were made.")


if __name__ == "__main__":
    main()
