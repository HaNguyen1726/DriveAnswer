#!/usr/bin/env python3
"""
52d_resolve_unresolved_scene_provenance.py

Targeted provenance resolver for the 97 unresolved V4 records only.

What we learned from Stage 52C:
- QF_TEMPORAL_RECOVERY stores real nuScenes sample tokens inside
  source_record.candidate.evidence[*].observations[*].state_sample_token
  and frame_sample_token.
- QF_MAP_RELATION and QF_SPATIAL_RELATION often do not store sample_token,
  but they DO store a real nuScenes camera source_filename such as:
    samples/CAM_BACK/...__CAM_BACK__1538984240937525.jpg
  We can map that filename through the nuScenes sample_data table to its
  sample_token and then to scene_token.

This script:
1. Loads only the records that Stage 52B could not resolve.
2. Uses actual serialized provenance paths discovered in Stage 52C.
3. Resolves each record to a nuScenes scene_token.
4. Checks that all evidence/sample references within a record agree on one scene.
5. Prints per-family recovery counts.
6. Writes a diagnostic JSON only.

It does NOT change few-shot/gold assignments.

Expected goal:
  unresolved input: 97
  resolved: 97
  unresolved after targeted resolver: 0
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from nuscenes.nuscenes import NuScenes


DECISION = "QF_EVIDENCE_CONDITIONED_DECISION"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def norm(v: Any) -> str:
    return "" if v is None else str(v).strip()


def walk(obj: Any):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk(v)


def family(r: dict) -> str:
    for d in walk(r):
        for k in ("question_family", "normalized_family", "family"):
            v = norm(d.get(k))
            if v.startswith("QF_"):
                return v
    return ""


def case_id(r: dict) -> str:
    return norm(r.get("case_id") or r.get("question_id") or r.get("id"))


def detect_sdk_root(base: Path, version: str) -> Path:
    for cand in (base, base / version):
        if (cand / version / "category.json").exists():
            return cand
    raise SystemExit(f"Could not locate nuScenes metadata below {base}")


def original_stage52b_sample_tokens(r: dict) -> list[str]:
    """
    Reproduce the conservative Stage52B recovery rule so we isolate the same
    unresolved group.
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

    def recurse(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in preferred and isinstance(v, str) and v.strip():
                    out.append(v.strip())
                if k in list_keys and isinstance(v, list):
                    for x in v:
                        if isinstance(x, str) and x.strip():
                            out.append(x.strip())
                recurse(v)
        elif isinstance(obj, list):
            for v in obj:
                recurse(v)

    recurse(r)

    seen = set()
    uniq = []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


def discovered_sample_tokens(r: dict) -> list[str]:
    """
    Actual additional sample-token paths seen in Stage52C.
    """
    out = []
    for d in walk(r):
        for k in ("state_sample_token", "frame_sample_token"):
            v = d.get(k)
            if isinstance(v, str) and v.strip():
                out.append(v.strip())

    seen = set()
    uniq = []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


def discovered_source_filenames(r: dict) -> list[str]:
    """
    Actual camera filename paths seen in Stage52C.
    """
    out = []
    for d in walk(r):
        for k in ("source_filename", "filename"):
            v = d.get(k)
            if (
                isinstance(v, str)
                and v.startswith("samples/CAM_")
                and v.lower().endswith((".jpg", ".jpeg", ".png"))
            ):
                out.append(v)

    seen = set()
    uniq = []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


def build_sample_data_filename_index(nusc: NuScenes) -> dict[str, str]:
    """
    filename -> sample_token
    """
    idx = {}
    duplicates = set()

    for sd in nusc.sample_data:
        fn = norm(sd.get("filename"))
        st = norm(sd.get("sample_token"))
        if not fn or not st:
            continue
        if fn in idx and idx[fn] != st:
            duplicates.add(fn)
        else:
            idx[fn] = st

    if duplicates:
        raise RuntimeError(
            f"nuScenes sample_data contains {len(duplicates)} filename collisions; "
            "cannot safely use filename mapping."
        )

    return idx


def scene_for_sample(nusc: NuScenes, sample_token: str) -> str:
    sample = nusc.get("sample", sample_token)
    return sample["scene_token"]


def resolve_record(
    nusc: NuScenes,
    filename_index: dict[str, str],
    r: dict,
) -> dict:
    sources = []

    # A. Newly discovered actual sample-token fields.
    for tok in discovered_sample_tokens(r):
        try:
            scene = scene_for_sample(nusc, tok)
            sources.append({
                "method": "DISCOVERED_SAMPLE_TOKEN",
                "source_value": tok,
                "sample_token": tok,
                "scene_token": scene,
            })
        except Exception as e:
            sources.append({
                "method": "DISCOVERED_SAMPLE_TOKEN",
                "source_value": tok,
                "error": f"{type(e).__name__}:{e}",
            })

    # B. Actual camera source filenames.
    for fn in discovered_source_filenames(r):
        sample_token = filename_index.get(fn)
        if not sample_token:
            sources.append({
                "method": "SOURCE_FILENAME",
                "source_value": fn,
                "error": "FILENAME_NOT_IN_NUSCENES_SAMPLE_DATA",
            })
            continue

        try:
            scene = scene_for_sample(nusc, sample_token)
            sources.append({
                "method": "SOURCE_FILENAME",
                "source_value": fn,
                "sample_token": sample_token,
                "scene_token": scene,
            })
        except Exception as e:
            sources.append({
                "method": "SOURCE_FILENAME",
                "source_value": fn,
                "sample_token": sample_token,
                "error": f"{type(e).__name__}:{e}",
            })

    good = [x for x in sources if x.get("scene_token")]
    scenes = sorted({x["scene_token"] for x in good})

    if len(scenes) == 1:
        status = "RESOLVED"
        canonical_scene = scenes[0]
    elif len(scenes) == 0:
        status = "UNRESOLVED"
        canonical_scene = None
    else:
        status = "CONFLICT_MULTIPLE_SCENES"
        canonical_scene = None

    return {
        "case_id": case_id(r),
        "question_family": family(r),
        "existing_leakage_group": r.get("leakage_group"),
        "status": status,
        "canonical_scene_token": canonical_scene,
        "scene_candidates": scenes,
        "evidence_sources": sources,
    }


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
    v4 = root / "driveanswer_mini_reconciled_v4"

    p_few = v4 / "fewshot_frozen.jsonl"
    p_gold = v4 / "gold_frozen_candidates.jsonl"

    for p in (p_few, p_gold):
        if not p.exists():
            raise SystemExit(f"Missing required file: {p}")

    all_records = []
    for split_name, p in (("V4_FEWSHOT", p_few), ("V4_GOLD", p_gold)):
        for r in read_jsonl(p):
            if family(r) == DECISION:
                continue
            if original_stage52b_sample_tokens(r):
                continue
            all_records.append((split_name, r))

    print("=== STAGE 52D TARGETED UNRESOLVED RESOLVER ===")
    print("target unresolved records:", len(all_records))
    print(
        "target family counts:",
        dict(Counter(family(r) or "UNKNOWN" for _, r in all_records)),
    )

    sdk_root = detect_sdk_root(args.nuscenes_root.expanduser().resolve(), args.version)
    print("nuScenes SDK dataroot:", sdk_root)

    nusc = NuScenes(
        version=args.version,
        dataroot=str(sdk_root),
        verbose=False,
    )

    print("building exact sample_data filename index...")
    filename_index = build_sample_data_filename_index(nusc)
    print("indexed sample_data filenames:", len(filename_index))

    results = []
    for i, (split_name, r) in enumerate(all_records, 1):
        res = resolve_record(nusc, filename_index, r)
        res["split"] = split_name
        results.append(res)
        print(
            f"[{i}/{len(all_records)}] "
            f"{res['status']} {res['question_family']} {res['case_id']} "
            f"scene={res['canonical_scene_token']}"
        )

    status_counts = Counter(r["status"] for r in results)
    by_family = defaultdict(Counter)
    by_method = Counter()

    for r in results:
        by_family[r["question_family"]][r["status"]] += 1
        for src in r["evidence_sources"]:
            if src.get("scene_token"):
                by_method[src["method"]] += 1

    summary = {
        "target_unresolved_records": len(results),
        "status_counts": dict(status_counts),
        "by_family": {k: dict(v) for k, v in sorted(by_family.items())},
        "successful_evidence_source_counts": dict(by_method),
        "all_resolved": status_counts.get("RESOLVED", 0) == len(results),
    }

    print("\n=== STAGE 52D SUMMARY ===")
    print(json.dumps(summary, indent=2))

    out = root / "driveanswer_stage52d_resolved_scene_provenance.json"
    out.write_text(
        json.dumps(
            {
                "summary": summary,
                "records": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("Wrote:", out)
    print("No split changes were made.")

    if not summary["all_resolved"]:
        raise SystemExit(
            "Some targeted records remain unresolved or conflicting. "
            "Do not rerun the global split yet."
        )

    print("TARGETED PROVENANCE TEST PASS: all unresolved records now map to one scene.")


if __name__ == "__main__":
    main()
