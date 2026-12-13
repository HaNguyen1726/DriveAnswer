#!/usr/bin/env python3
"""
52h_inspect_7_scene_leaks.py

Inspect ONLY the 7 nuScenes scenes that leak between the existing V4 few-shot
and gold splits.

This is a read-only diagnostic. It does not move or delete anything.

It uses the verified provenance routes from Stage 52G:
- direct sample token fields
- state/frame sample token
- source_filename -> sample_data -> sample_token
- graph_id payload -> sample_token

For each leaking scene it prints:
- few-shot cases in that scene
- gold cases in that scene
- family distribution on each side
- exact case IDs
- existing leakage_group
- canonical scene token

It also writes one compact JSON report.

Run:
  python 52h_inspect_7_scene_leaks.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from nuscenes.nuscenes import NuScenes


DECISION = "QF_EVIDENCE_CONDITIONED_DECISION"


def read_jsonl(path: Path):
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


def direct_tokens(r: dict):
    out = []
    keys = {
        "sample_token", "sample_t0", "sample_t1",
        "anchor_sample_token", "support_sample_token",
        "state_sample_token", "frame_sample_token",
    }
    list_keys = {"selected_sample_tokens", "sample_tokens", "temporal_sample_tokens"}

    for d in walk(r):
        for k in keys:
            v = d.get(k)
            if isinstance(v, str) and v.strip():
                out.append(v.strip())
        for k in list_keys:
            v = d.get(k)
            if isinstance(v, list):
                for x in v:
                    if isinstance(x, str) and x.strip():
                        out.append(x.strip())

    return list(dict.fromkeys(out))


def source_filenames(r: dict):
    out = []
    for d in walk(r):
        for k in ("source_filename", "filename"):
            v = d.get(k)
            if isinstance(v, str) and v.startswith("samples/CAM_"):
                out.append(v)
    return list(dict.fromkeys(out))


def graph_id_token(r: dict):
    try:
        gid = r["source_record"]["candidate"]["raw_record"]["graph_id"]
    except Exception:
        gid = None
    if isinstance(gid, str) and gid.startswith("graph:"):
        return gid.split("graph:", 1)[1]
    return None


def build_filename_index(nusc):
    idx = {}
    for sd in nusc.sample_data:
        fn = norm(sd.get("filename"))
        st = norm(sd.get("sample_token"))
        if fn and st:
            if fn in idx and idx[fn] != st:
                raise RuntimeError(f"filename collision: {fn}")
            idx[fn] = st
    return idx


def scene_for_sample(nusc, token):
    return nusc.get("sample", token)["scene_token"]


def resolve_scene(nusc, fn_idx, r):
    scenes = set()
    methods = set()

    for tok in direct_tokens(r):
        try:
            scenes.add(scene_for_sample(nusc, tok))
            methods.add("TOKEN_FIELD")
        except Exception:
            pass

    for fn in source_filenames(r):
        st = fn_idx.get(fn)
        if st:
            try:
                scenes.add(scene_for_sample(nusc, st))
                methods.add("SOURCE_FILENAME")
            except Exception:
                pass

    gt = graph_id_token(r)
    if gt:
        try:
            scenes.add(scene_for_sample(nusc, gt))
            methods.add("GRAPH_ID")
        except Exception:
            pass

    if len(scenes) != 1:
        raise RuntimeError(
            f"{case_id(r)} resolved to {len(scenes)} scenes: {sorted(scenes)}"
        )
    return next(iter(scenes)), sorted(methods)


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

    sdk_root = detect_sdk_root(args.nuscenes_root.expanduser().resolve(), args.version)
    nusc = NuScenes(version=args.version, dataroot=str(sdk_root), verbose=False)
    fn_idx = build_filename_index(nusc)

    few = [r for r in read_jsonl(p_few) if family(r) != DECISION]
    gold = [r for r in read_jsonl(p_gold) if family(r) != DECISION]

    few_by_scene = defaultdict(list)
    gold_by_scene = defaultdict(list)

    for r in few:
        scene, methods = resolve_scene(nusc, fn_idx, r)
        few_by_scene[scene].append((r, methods))

    for r in gold:
        scene, methods = resolve_scene(nusc, fn_idx, r)
        gold_by_scene[scene].append((r, methods))

    overlap = sorted(set(few_by_scene) & set(gold_by_scene))

    print("=== STAGE 52H: ONLY LEAKING SCENES ===")
    print("leaking scene count:", len(overlap))

    report = {
        "leaking_scene_count": len(overlap),
        "leaking_scenes": [],
    }

    for i, scene in enumerate(overlap, 1):
        frows = few_by_scene[scene]
        grows = gold_by_scene[scene]

        print(f"\n######## {i}/{len(overlap)} SCENE {scene} ########")
        print("few-shot count:", len(frows))
        print("few-shot families:", dict(Counter(family(r) for r, _ in frows)))
        for r, methods in frows:
            print(
                "  FEWSHOT",
                family(r),
                case_id(r),
                "| leakage_group=",
                r.get("leakage_group"),
                "| methods=",
                methods,
            )

        print("gold count:", len(grows))
        print("gold families:", dict(Counter(family(r) for r, _ in grows)))
        for r, methods in grows:
            print(
                "  GOLD   ",
                family(r),
                case_id(r),
                "| leakage_group=",
                r.get("leakage_group"),
                "| methods=",
                methods,
            )

        report["leaking_scenes"].append({
            "scene_token": scene,
            "fewshot_count": len(frows),
            "fewshot_family_counts": dict(Counter(family(r) for r, _ in frows)),
            "gold_count": len(grows),
            "gold_family_counts": dict(Counter(family(r) for r, _ in grows)),
            "fewshot_cases": [
                {
                    "case_id": case_id(r),
                    "question_family": family(r),
                    "existing_leakage_group": r.get("leakage_group"),
                    "resolution_methods": methods,
                }
                for r, methods in frows
            ],
            "gold_cases": [
                {
                    "case_id": case_id(r),
                    "question_family": family(r),
                    "existing_leakage_group": r.get("leakage_group"),
                    "resolution_methods": methods,
                }
                for r, methods in grows
            ],
        })

    summary = {
        "leaking_scene_count": len(overlap),
        "fewshot_cases_inside_leaking_scenes": sum(len(few_by_scene[s]) for s in overlap),
        "gold_cases_inside_leaking_scenes": sum(len(gold_by_scene[s]) for s in overlap),
        "fewshot_family_counts_inside_leaks": dict(Counter(
            family(r)
            for s in overlap
            for r, _ in few_by_scene[s]
        )),
        "gold_family_counts_inside_leaks": dict(Counter(
            family(r)
            for s in overlap
            for r, _ in gold_by_scene[s]
        )),
    }

    report["summary"] = summary

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))

    out = root / "driveanswer_stage52h_7_scene_leak_inspection.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote:", out)
    print("No split changes were made.")


if __name__ == "__main__":
    main()
