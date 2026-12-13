#!/usr/bin/env python3
"""
52i0_count_scene_coverage.py

Read-only scene coverage audit for the nuScenes mini benchmark pipeline.

Why:
Before replacing few-shot examples, measure how many distinct nuScenes scenes are
actually represented in:
- the full mini dataset
- V4 READY
- V4 few-shot
- V4 gold
- Stage-48 temporal candidates
- Stage-48 spatial candidates

Also reports per-family scene counts and which nuScenes mini scenes are completely
unused by READY/gold/few-shot.

Uses the verified provenance routes from Stages 52D/52F:
- sample-token fields
- state/frame sample tokens
- source_filename -> sample_data -> sample_token
- graph_id payload -> sample_token

No split changes. No model calls.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from nuscenes.nuscenes import NuScenes


def read_jsonl(path: Path):
    rows = []
    if not path.exists():
        return rows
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
    return "UNKNOWN"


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
                out.extend(x.strip() for x in v if isinstance(x, str) and x.strip())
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
    # Known old V4 path.
    try:
        gid = r["source_record"]["candidate"]["raw_record"]["graph_id"]
        if isinstance(gid, str) and gid.startswith("graph:"):
            return gid.split("graph:", 1)[1]
    except Exception:
        pass

    # Stage-48/source variants may carry graph_id elsewhere.
    for d in walk(r):
        gid = d.get("graph_id")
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

    if len(scenes) == 1:
        return next(iter(scenes)), sorted(methods)
    return None, sorted(methods)


def scene_name_map(nusc):
    out = {}
    for scene in nusc.scene:
        out[scene["token"]] = scene["name"]
    return out


def summarize_dataset(name, rows, nusc, fn_idx, names):
    scenes = set()
    unresolved = []
    fam_scenes = defaultdict(set)
    fam_cases = Counter()

    for r in rows:
        fam = family(r)
        fam_cases[fam] += 1
        scene, methods = resolve_scene(nusc, fn_idx, r)
        if not scene:
            unresolved.append({
                "case_id": case_id(r),
                "family": fam,
                "methods": methods,
            })
            continue
        scenes.add(scene)
        fam_scenes[fam].add(scene)

    return {
        "name": name,
        "rows": len(rows),
        "resolved_rows": len(rows) - len(unresolved),
        "unresolved_rows": len(unresolved),
        "unique_scenes": len(scenes),
        "scene_tokens": sorted(scenes),
        "scene_names": sorted(names.get(s, s) for s in scenes),
        "family_case_counts": dict(fam_cases),
        "family_unique_scene_counts": {
            fam: len(ss) for fam, ss in sorted(fam_scenes.items())
        },
        "family_scene_names": {
            fam: sorted(names.get(s, s) for s in ss)
            for fam, ss in sorted(fam_scenes.items())
        },
        "unresolved_examples": unresolved[:20],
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
    s48 = root / "driveanswer_stage48_question_freeze"

    paths = {
        "V4_READY": v4 / "mini_benchmark_ready.jsonl",
        "V4_FEWSHOT": v4 / "fewshot_frozen.jsonl",
        "V4_GOLD": v4 / "gold_frozen_candidates.jsonl",
        "STAGE48_TEMPORAL": s48 / "temporal_gold_candidates.jsonl",
        "STAGE48_SPATIAL": s48 / "spatial_gold_candidates.jsonl",
    }

    for name, p in paths.items():
        if not p.exists():
            raise SystemExit(f"Missing {name}: {p}")

    sdk_root = detect_sdk_root(args.nuscenes_root.expanduser().resolve(), args.version)
    nusc = NuScenes(version=args.version, dataroot=str(sdk_root), verbose=False)
    fn_idx = build_filename_index(nusc)
    names = scene_name_map(nusc)

    all_scene_tokens = {s["token"] for s in nusc.scene}
    all_scene_names = sorted(names.values())

    summaries = {}
    for name, p in paths.items():
        summaries[name] = summarize_dataset(
            name, read_jsonl(p), nusc, fn_idx, names
        )

    ready_scenes = set(summaries["V4_READY"]["scene_tokens"])
    few_scenes = set(summaries["V4_FEWSHOT"]["scene_tokens"])
    gold_scenes = set(summaries["V4_GOLD"]["scene_tokens"])
    temporal_scenes = set(summaries["STAGE48_TEMPORAL"]["scene_tokens"])

    unused_by_ready = sorted(all_scene_tokens - ready_scenes)
    unused_by_gold = sorted(all_scene_tokens - gold_scenes)
    unused_by_ready_names = [names[s] for s in unused_by_ready]
    unused_by_gold_names = [names[s] for s in unused_by_gold]

    print("=== STAGE 52I0: NUSCENES MINI SCENE COVERAGE ===")
    print("nuScenes mini total scenes:", len(all_scene_tokens))
    print("scene names:", all_scene_names)

    for name in ("V4_READY", "V4_FEWSHOT", "V4_GOLD", "STAGE48_TEMPORAL", "STAGE48_SPATIAL"):
        s = summaries[name]
        print(f"\n{name}")
        print("  rows:", s["rows"])
        print("  resolved:", s["resolved_rows"])
        print("  unresolved:", s["unresolved_rows"])
        print("  unique scenes:", s["unique_scenes"])
        print("  scene names:", s["scene_names"])
        print("  family unique scene counts:", s["family_unique_scene_counts"])

    print("\n=== COVERAGE GAPS ===")
    print("mini scenes not represented in V4_READY:", len(unused_by_ready_names), unused_by_ready_names)
    print("mini scenes not represented in V4_GOLD:", len(unused_by_gold_names), unused_by_gold_names)
    print("few-shot unique scenes:", len(few_scenes))
    print("gold unique scenes:", len(gold_scenes))
    print("fewshot/gold scene overlap:", len(few_scenes & gold_scenes))
    print("Stage48 temporal unique scenes:", len(temporal_scenes))

    report = {
        "nuscenes_mini": {
            "total_scenes": len(all_scene_tokens),
            "scene_tokens": sorted(all_scene_tokens),
            "scene_names": all_scene_names,
        },
        "datasets": summaries,
        "coverage_gaps": {
            "scenes_not_in_v4_ready": unused_by_ready,
            "scene_names_not_in_v4_ready": unused_by_ready_names,
            "scenes_not_in_v4_gold": unused_by_gold,
            "scene_names_not_in_v4_gold": unused_by_gold_names,
            "fewshot_gold_scene_overlap_count": len(few_scenes & gold_scenes),
        },
    }

    out = root / "driveanswer_stage52i0_scene_coverage_audit.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nWrote:", out)
    print("No split changes were made.")


if __name__ == "__main__":
    main()
