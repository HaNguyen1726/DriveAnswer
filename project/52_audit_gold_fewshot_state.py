#!/usr/bin/env python3
"""
52_audit_gold_fewshot_state.py

Read-only audit of the CURRENT DriveAnswer non-decision gold/few-shot state.

This script does not generate questions, change labels, select new examples,
or run a model. It first inspects the actual serialized files/field names and
then reports:

1. Existing V4 READY / few-shot / gold files and exact family counts.
2. Case-ID overlap between few-shot and gold.
3. Leakage-group overlap between few-shot and gold.
4. Missing question/reference/sufficiency/answerability/leakage fields.
5. Stage-48 frozen spatial and temporal candidates, including their actual keys.
6. Whether Stage-48 candidates are already represented in V4 splits.
7. A compact inventory showing which non-decision families are:
      - split-ready now,
      - gold-only / needs few-shot split,
      - missing final sufficiency/answerability,
      - observation-not-ready (map is reported, not modified).

No writes except a JSON audit report.

Run:
  cd ~/Desktop/nuscenes/driveanswer_world_truth_completion
  python 52_audit_gold_fewshot_state.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DECISION = "QF_EVIDENCE_CONDITIONED_DECISION"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def norm(v: Any) -> str:
    return "" if v is None else str(v).strip()


def upper(v: Any) -> str:
    return norm(v).upper().replace(" ", "_").replace("-", "_")


def first_present(d: dict, keys: tuple[str, ...]):
    for k in keys:
        if k in d and d[k] not in (None, "", []):
            return d[k], k
    return None, None


def recursive_first(obj: Any, keys: tuple[str, ...]):
    if isinstance(obj, dict):
        v, k = first_present(obj, keys)
        if k is not None:
            return v, k
        for vv in obj.values():
            got, kk = recursive_first(vv, keys)
            if kk is not None:
                return got, kk
    elif isinstance(obj, list):
        for vv in obj:
            got, kk = recursive_first(vv, keys)
            if kk is not None:
                return got, kk
    return None, None


def case_id(r: dict) -> str:
    v, _ = first_present(r, ("case_id", "question_id", "id"))
    return norm(v)


def family(r: dict) -> str:
    v, _ = first_present(r, ("question_family", "normalized_family", "family"))
    if v:
        return upper(v)
    v, _ = recursive_first(r, ("question_family", "normalized_family", "family"))
    return upper(v)


def question(r: dict) -> str:
    v, _ = first_present(
        r,
        ("refined_question", "question", "benchmark_question", "question_text", "generated_question"),
    )
    if v:
        return norm(v)
    v, _ = recursive_first(
        r,
        ("refined_question", "benchmark_question", "question", "question_text", "generated_question"),
    )
    return norm(v)


def reference(r: dict) -> str:
    v, _ = first_present(
        r,
        ("reference_answer", "correct_answer", "gold_answer", "automatic_answer", "automatic_reference_answer"),
    )
    if v:
        return upper(v)
    v, _ = recursive_first(
        r,
        ("reference_answer", "correct_answer", "gold_answer", "automatic_answer", "automatic_reference_answer"),
    )
    return upper(v)


def sufficiency(r: dict) -> str:
    v, _ = first_present(
        r,
        ("sufficiency", "sufficiency_label", "human_sufficiency", "automatic_sufficiency"),
    )
    if v:
        return upper(v)
    v, _ = recursive_first(
        r,
        ("sufficiency", "sufficiency_label", "human_sufficiency", "automatic_sufficiency"),
    )
    return upper(v)


def answerability(r: dict) -> str:
    v, _ = first_present(
        r,
        ("answerability", "answer_abstain_target", "human_answerability", "automatic_answerability"),
    )
    if v:
        return upper(v)
    v, _ = recursive_first(
        r,
        ("answerability", "answer_abstain_target", "human_answerability", "automatic_answerability"),
    )
    return upper(v)


def leakage_group(r: dict) -> str:
    # Prefer the explicit frozen split field. Do not silently manufacture one.
    v, _ = first_present(r, ("leakage_group",))
    return norm(v)


def top_keys(rows: list[dict]) -> dict[str, int]:
    c = Counter()
    for r in rows:
        c.update(r.keys())
    return dict(c.most_common())


def fam_counts(rows: list[dict]) -> dict[str, int]:
    return dict(Counter(family(r) or "UNKNOWN" for r in rows))


def completeness(rows: list[dict]) -> dict:
    metrics = {
        "missing_case_id": 0,
        "missing_family": 0,
        "missing_question": 0,
        "missing_reference_answer": 0,
        "missing_sufficiency": 0,
        "missing_answerability": 0,
        "missing_leakage_group": 0,
    }
    per_family = defaultdict(Counter)

    for r in rows:
        f = family(r) or "UNKNOWN"
        vals = {
            "missing_case_id": not bool(case_id(r)),
            "missing_family": not bool(family(r)),
            "missing_question": not bool(question(r)),
            "missing_reference_answer": reference(r) in {"", "UNRESOLVED", "UNKNOWN", "NOT_APPLICABLE"},
            "missing_sufficiency": not bool(sufficiency(r)),
            "missing_answerability": not bool(answerability(r)),
            "missing_leakage_group": not bool(leakage_group(r)),
        }
        for k, bad in vals.items():
            if bad:
                metrics[k] += 1
                per_family[f][k] += 1

    return {
        "overall": metrics,
        "by_family": {k: dict(v) for k, v in sorted(per_family.items())},
    }


def overlap_report(few: list[dict], gold: list[dict]) -> dict:
    few_ids = {case_id(r) for r in few if case_id(r)}
    gold_ids = {case_id(r) for r in gold if case_id(r)}

    few_groups = {leakage_group(r) for r in few if leakage_group(r)}
    gold_groups = {leakage_group(r) for r in gold if leakage_group(r)}

    return {
        "case_id_overlap_count": len(few_ids & gold_ids),
        "case_id_overlap_examples": sorted(few_ids & gold_ids)[:20],
        "leakage_group_overlap_count": len(few_groups & gold_groups),
        "leakage_group_overlap_examples": sorted(few_groups & gold_groups)[:20],
        "fewshot_unique_groups": len(few_groups),
        "gold_unique_groups": len(gold_groups),
    }


def ids(rows: list[dict]) -> set[str]:
    return {case_id(r) for r in rows if case_id(r)}


def summarize_file(path: Path, rows: list[dict]) -> dict:
    return {
        "path": str(path),
        "exists": path.exists(),
        "rows": len(rows),
        "families": fam_counts(rows),
        "top_level_keys": top_keys(rows),
        "completeness": completeness(rows),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    args = ap.parse_args()
    root = args.root.expanduser().resolve()

    v4 = root / "driveanswer_mini_reconciled_v4"
    p_ready = v4 / "mini_benchmark_ready.jsonl"
    p_few = v4 / "fewshot_frozen.jsonl"
    p_gold = v4 / "gold_frozen_candidates.jsonl"
    p_qwen = v4 / "mini_qwen_benchmark_index.jsonl"

    s48 = root / "driveanswer_stage48_question_freeze"
    p_s48_spatial = s48 / "spatial_gold_candidates.jsonl"
    p_s48_temporal = s48 / "temporal_gold_candidates.jsonl"

    ready = [r for r in read_jsonl(p_ready) if family(r) != DECISION]
    few = [r for r in read_jsonl(p_few) if family(r) != DECISION]
    gold = [r for r in read_jsonl(p_gold) if family(r) != DECISION]
    qwen = [r for r in read_jsonl(p_qwen) if family(r) != DECISION]
    s48_spatial = read_jsonl(p_s48_spatial)
    s48_temporal = read_jsonl(p_s48_temporal)

    print("=== STAGE 52: READ-ONLY GOLD / FEW-SHOT AUDIT ===")
    print("project root:", root)

    missing_files = [
        str(p) for p in (p_ready, p_few, p_gold, p_qwen, p_s48_spatial, p_s48_temporal)
        if not p.exists()
    ]
    if missing_files:
        print("\nMissing expected files:")
        for p in missing_files:
            print(" -", p)
        raise SystemExit("Audit stopped before split work because required files are missing.")

    print("\n--- Existing V4 split ---")
    print("READY:", len(ready), fam_counts(ready))
    print("FEWSHOT:", len(few), fam_counts(few))
    print("GOLD:", len(gold), fam_counts(gold))
    print("QWEN INDEX:", len(qwen), fam_counts(qwen))

    ov = overlap_report(few, gold)
    print("\n--- Leakage audit ---")
    print(json.dumps(ov, indent=2))

    print("\n--- V4 completeness ---")
    v4_comp = {
        "ready": completeness(ready),
        "fewshot": completeness(few),
        "gold": completeness(gold),
    }
    print(json.dumps(v4_comp, indent=2))

    print("\n--- Stage 48 frozen candidates ---")
    print("spatial:", len(s48_spatial), fam_counts(s48_spatial))
    print("temporal:", len(s48_temporal), fam_counts(s48_temporal))
    print("spatial top-level keys:", top_keys(s48_spatial))
    print("temporal top-level keys:", top_keys(s48_temporal))
    print("spatial completeness:", json.dumps(completeness(s48_spatial), indent=2))
    print("temporal completeness:", json.dumps(completeness(s48_temporal), indent=2))

    v4_all_ids = ids(ready) | ids(few) | ids(gold) | ids(qwen)
    stage48_overlap = {
        "spatial_cases": len(s48_spatial),
        "spatial_already_in_v4_by_case_id": len(ids(s48_spatial) & v4_all_ids),
        "temporal_cases": len(s48_temporal),
        "temporal_already_in_v4_by_case_id": len(ids(s48_temporal) & v4_all_ids),
    }
    print("\n--- Stage48 vs V4 case-ID overlap ---")
    print(json.dumps(stage48_overlap, indent=2))

    # Family readiness inventory, strictly based on fields present in serialized records.
    inventory = {}
    all_fams = sorted(
        set(fam_counts(ready)) |
        set(fam_counts(s48_spatial)) |
        set(fam_counts(s48_temporal))
    )
    for f in all_fams:
        if f == "UNKNOWN":
            continue
        vf = [r for r in ready if family(r) == f]
        ff = [r for r in few if family(r) == f]
        gf = [r for r in gold if family(r) == f]
        sf = [r for r in (s48_spatial + s48_temporal) if family(r) == f]

        inventory[f] = {
            "v4_ready": len(vf),
            "v4_fewshot": len(ff),
            "v4_gold": len(gf),
            "stage48_frozen_candidates": len(sf),
            "v4_gold_missing_sufficiency": sum(not bool(sufficiency(r)) for r in gf),
            "v4_gold_missing_answerability": sum(not bool(answerability(r)) for r in gf),
            "stage48_missing_sufficiency": sum(not bool(sufficiency(r)) for r in sf),
            "stage48_missing_answerability": sum(not bool(answerability(r)) for r in sf),
            "stage48_missing_leakage_group": sum(not bool(leakage_group(r)) for r in sf),
        }

    print("\n--- Family inventory ---")
    print(json.dumps(inventory, indent=2))

    report = {
        "files": {
            "v4_ready": summarize_file(p_ready, ready),
            "v4_fewshot": summarize_file(p_few, few),
            "v4_gold": summarize_file(p_gold, gold),
            "v4_qwen_index": summarize_file(p_qwen, qwen),
            "stage48_spatial": summarize_file(p_s48_spatial, s48_spatial),
            "stage48_temporal": summarize_file(p_s48_temporal, s48_temporal),
        },
        "fewshot_gold_overlap": ov,
        "stage48_vs_v4_case_id_overlap": stage48_overlap,
        "family_inventory": inventory,
        "policy": {
            "read_only": True,
            "decision_excluded": True,
            "no_new_split_selected": True,
            "no_missing_leakage_group_fabricated": True,
        },
    }

    out = root / "driveanswer_stage52_gold_fewshot_audit.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nWrote audit:", out)


if __name__ == "__main__":
    main()
