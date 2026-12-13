#!/usr/bin/env python3
"""
52f_test_graph_id_as_sample_token.py

Target ONLY the 19 records still unresolved after Stage 52D.

Observation from Stage 52E:
All 19 remaining MAP/SPATIAL records have:
    source_record.candidate.raw_record.graph_id = "graph:<32hex>"

This script tests whether that <32hex> is an actual nuScenes sample_token.

It does NOT modify any split.

Expected:
  targeted unresolved records: 19
  graph_id sample-token resolved: 19
  unresolved: 0
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from nuscenes.nuscenes import NuScenes


def read_jsonl(path: Path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def walk(obj: Any):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk(v)


def case_id(r: dict) -> str:
    return str(r.get("case_id") or "").strip()


def family(r: dict) -> str:
    for d in walk(r):
        for k in ("question_family", "family"):
            v = d.get(k)
            if isinstance(v, str) and v.startswith("QF_"):
                return v
    return ""


def detect_sdk_root(base: Path, version: str) -> Path:
    for cand in (base, base / version):
        if (cand / version / "category.json").exists():
            return cand
    raise SystemExit(f"Could not locate nuScenes metadata below {base}")


def get_graph_id(r: dict):
    try:
        return (
            r["source_record"]["candidate"]["raw_record"]["graph_id"]
        )
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    ap.add_argument(
        "--nuscenes-root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes",
    )
    ap.add_argument("--version", default="v1.0-mini")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()

    p52d = root / "driveanswer_stage52d_resolved_scene_provenance.json"
    p_few = root / "driveanswer_mini_reconciled_v4" / "fewshot_frozen.jsonl"
    p_gold = root / "driveanswer_mini_reconciled_v4" / "gold_frozen_candidates.jsonl"

    for p in (p52d, p_few, p_gold):
        if not p.exists():
            raise SystemExit(f"Missing required file: {p}")

    stage52d = json.loads(p52d.read_text(encoding="utf-8"))
    unresolved_ids = {
        r["case_id"]
        for r in stage52d.get("records", [])
        if r.get("status") == "UNRESOLVED"
    }

    originals = {}
    split_of = {}
    for split_name, p in (("V4_FEWSHOT", p_few), ("V4_GOLD", p_gold)):
        for r in read_jsonl(p):
            cid = case_id(r)
            if cid in unresolved_ids:
                originals[cid] = r
                split_of[cid] = split_name

    if len(originals) != len(unresolved_ids):
        missing = sorted(unresolved_ids - set(originals))
        raise SystemExit(f"Missing original records for: {missing}")

    sdk_root = detect_sdk_root(args.nuscenes_root.expanduser().resolve(), args.version)
    print("nuScenes SDK dataroot:", sdk_root)

    nusc = NuScenes(
        version=args.version,
        dataroot=str(sdk_root),
        verbose=False,
    )

    print("=== STAGE 52F GRAPH_ID TEST: ONLY REMAINING UNRESOLVED ===")
    print("targeted unresolved records:", len(originals))

    results = []
    for i, cid in enumerate(sorted(originals), 1):
        r = originals[cid]
        gid = get_graph_id(r)

        result = {
            "case_id": cid,
            "question_family": family(r),
            "split": split_of[cid],
            "graph_id": gid,
            "candidate_sample_token": None,
            "status": None,
            "scene_token": None,
            "sample_timestamp": None,
        }

        if not isinstance(gid, str) or not gid.startswith("graph:"):
            result["status"] = "NO_GRAPH_ID"
        else:
            token = gid.split("graph:", 1)[1]
            result["candidate_sample_token"] = token

            try:
                sample = nusc.get("sample", token)
                result["status"] = "RESOLVED"
                result["scene_token"] = sample["scene_token"]
                result["sample_timestamp"] = sample["timestamp"]
            except Exception as e:
                result["status"] = f"NOT_A_SAMPLE_TOKEN:{type(e).__name__}"

        results.append(result)

        print(
            f"[{i}/{len(originals)}] "
            f"{result['status']} "
            f"{result['question_family']} "
            f"{cid}\n"
            f"    graph_id={gid}\n"
            f"    sample_token={result['candidate_sample_token']}\n"
            f"    scene_token={result['scene_token']}"
        )

    counts = Counter(r["status"] for r in results)
    by_family = {}
    for fam in sorted(set(r["question_family"] for r in results)):
        by_family[fam] = dict(
            Counter(r["status"] for r in results if r["question_family"] == fam)
        )

    summary = {
        "targeted_unresolved_records": len(results),
        "status_counts": dict(counts),
        "by_family": by_family,
        "all_resolved": counts.get("RESOLVED", 0) == len(results),
    }

    print("\n=== STAGE 52F SUMMARY ===")
    print(json.dumps(summary, indent=2))

    out = root / "driveanswer_stage52f_graph_id_sample_test.json"
    out.write_text(
        json.dumps({"summary": summary, "records": results}, indent=2),
        encoding="utf-8",
    )
    print("Wrote:", out)
    print("No split changes were made.")

    if not summary["all_resolved"]:
        raise SystemExit("Some of the 19 still do not resolve. Do not patch the global split yet.")

    print("TARGETED TEST PASS: graph_id payload resolves all 19 records to nuScenes samples.")


if __name__ == "__main__":
    main()
