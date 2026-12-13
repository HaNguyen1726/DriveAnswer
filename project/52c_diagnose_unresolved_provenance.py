#!/usr/bin/env python3
"""
52c_diagnose_unresolved_provenance.py

Purpose:
Find where scene/sample/track provenance actually lives inside the 97 unresolved
V4 records, without changing any split.

What it does:
- Loads existing V4 few-shot and gold.
- Reproduces the same "no recoverable sample token" check.
- Keeps ONLY the unresolved records.
- Groups them by family.
- Prints nested key paths/values related to provenance:
    scene, sample, track, instance, token, frame, timestamp, source, leakage
- Shows the existing leakage_group next to those fields.
- Writes a compact JSON diagnostic.

No Qwen. No split changes. No labels changed.

Examples:
  python 52c_diagnose_unresolved_provenance.py
  python 52c_diagnose_unresolved_provenance.py --per-family 3
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


DECISION = "QF_EVIDENCE_CONDITIONED_DECISION"
INTEREST_WORDS = (
    "scene",
    "sample",
    "track",
    "instance",
    "token",
    "frame",
    "timestamp",
    "source",
    "leakage",
)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def norm(v: Any) -> str:
    return "" if v is None else str(v).strip()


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


def family(r: dict) -> str:
    for p, v in walk(r):
        if p.endswith("question_family") or p.endswith("normalized_family") or p.endswith(".family"):
            s = norm(v)
            if s.startswith("QF_"):
                return s
    return ""


def case_id(r: dict) -> str:
    return norm(r.get("case_id") or r.get("question_id") or r.get("id"))


def direct_sample_tokens(r: dict) -> list[str]:
    """
    Same conservative token recovery logic as Stage 52B.
    """
    out = []
    preferred = {
        "sample_token",
        "sample_t0",
        "sample_t1",
        "anchor_sample_token",
        "support_sample_token",
    }
    list_keys = {
        "selected_sample_tokens",
        "sample_tokens",
        "temporal_sample_tokens",
    }

    for p, v in walk(r):
        key = p.split(".")[-1]
        if key in preferred and isinstance(v, str) and v.strip():
            out.append(v.strip())
        if key in list_keys and isinstance(v, list):
            for x in v:
                if isinstance(x, str) and x.strip():
                    out.append(x.strip())

    seen = set()
    uniq = []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


def interesting_fields(r: dict) -> list[dict]:
    rows = []
    for p, v in walk(r):
        key = p.split(".")[-1].lower()
        if not any(word in key for word in INTEREST_WORDS):
            continue

        # Keep scalars and short lists/dicts only.
        if isinstance(v, (str, int, float, bool)) or v is None:
            display = v
        elif isinstance(v, list):
            if len(v) <= 8 and all(isinstance(x, (str, int, float, bool, type(None))) for x in v):
                display = v
            else:
                display = f"<list len={len(v)}>"
        elif isinstance(v, dict):
            display = f"<dict keys={list(v.keys())[:12]}>"
        else:
            display = f"<{type(v).__name__}>"

        rows.append({"path": p, "value": display})

    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    ap.add_argument("--per-family", type=int, default=3)
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    v4 = root / "driveanswer_mini_reconciled_v4"

    p_few = v4 / "fewshot_frozen.jsonl"
    p_gold = v4 / "gold_frozen_candidates.jsonl"

    for p in (p_few, p_gold):
        if not p.exists():
            raise SystemExit(f"Missing required file: {p}")

    records = []
    for split_name, path in (("V4_FEWSHOT", p_few), ("V4_GOLD", p_gold)):
        for r in read_jsonl(path):
            if family(r) == DECISION:
                continue
            if direct_sample_tokens(r):
                continue
            records.append((split_name, r))

    print("=== STAGE 52C UNRESOLVED PROVENANCE DIAGNOSTIC ===")
    print("unresolved records:", len(records))

    by_family = defaultdict(list)
    for split_name, r in records:
        by_family[family(r) or "UNKNOWN"].append((split_name, r))

    print("families:")
    for f in sorted(by_family):
        print(f"  {f}: {len(by_family[f])}")

    diagnostic = {
        "unresolved_count": len(records),
        "by_family": {},
    }

    for f in sorted(by_family):
        items = by_family[f]
        diagnostic["by_family"][f] = {
            "count": len(items),
            "examples": [],
        }

        print(f"\n=== {f} ===")

        for split_name, r in items[:args.per_family]:
            cid = case_id(r)
            leakage = r.get("leakage_group")

            fields = interesting_fields(r)

            print(f"\nCASE: {cid}")
            print(f"SPLIT: {split_name}")
            print(f"EXISTING leakage_group: {leakage}")
            print("INTERESTING NESTED FIELDS:")

            for item in fields:
                print(f"  {item['path']} = {item['value']}")

            diagnostic["by_family"][f]["examples"].append({
                "case_id": cid,
                "split": split_name,
                "existing_leakage_group": leakage,
                "interesting_fields": fields,
            })

    out = root / "driveanswer_stage52c_unresolved_provenance_diagnostic.json"
    out.write_text(
        json.dumps(diagnostic, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nWrote:", out)
    print("No split changes were made.")


if __name__ == "__main__":
    main()
