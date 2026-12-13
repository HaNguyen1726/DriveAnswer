#!/usr/bin/env python3
"""
52i_audit_clean_fewshot_replacements.py

Read-only audit for replacing the 20 leaking few-shot examples while preserving
the existing gold pool.

Key fact from Stage 52H:
- All 20 current few-shot cases are in scenes that overlap the gold set.
- Therefore, if we preserve gold, every current few-shot example must be replaced.

This script:
1. Canonicalizes every V4 READY record to nuScenes scene_token using the verified
   provenance routes from Stages 52D/52F/52G.
2. Builds the set of all scenes used by existing gold.
3. Finds READY candidates whose scenes are NOT in gold.
4. Excludes the current leaking few-shot case IDs.
5. Reports how many clean replacement candidates exist per family.
6. Suggests up to 3 candidate replacements per family, preferring different scenes.

No split changes are made.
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
        return None, sorted(methods), sorted(scenes)

    return next(iter(scenes)), sorted(methods), sorted(scenes)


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
    ap.add_argument("--show-per-family", type=int, default=5)
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    v4 = root / "driveanswer_mini_reconciled_v4"

    p_ready = v4 / "mini_benchmark_ready.jsonl"
    p_few = v4 / "fewshot_frozen.jsonl"
    p_gold = v4 / "gold_frozen_candidates.jsonl"

    for p in (p_ready, p_few, p_gold):
        if not p.exists():
            raise SystemExit(f"Missing required file: {p}")

    sdk_root = detect_sdk_root(args.nuscenes_root.expanduser().resolve(), args.version)
    nusc = NuScenes(version=args.version, dataroot=str(sdk_root), verbose=False)
    fn_idx = build_filename_index(nusc)

    ready = [r for r in read_jsonl(p_ready) if family(r) != DECISION]
    few = [r for r in read_jsonl(p_few) if family(r) != DECISION]
    gold = [r for r in read_jsonl(p_gold) if family(r) != DECISION]

    gold_scenes = set()
    unresolved_gold = []
    for r in gold:
        scene, methods, scenes = resolve_scene(nusc, fn_idx, r)
        if not scene:
            unresolved_gold.append({
                "case_id": case_id(r),
                "family": family(r),
                "candidate_scenes": scenes,
                "methods": methods,
            })
        else:
            gold_scenes.add(scene)

    if unresolved_gold:
        print("Unresolved gold records:", unresolved_gold[:10])
        raise SystemExit("Gold scene resolution failed.")

    current_few_ids = {case_id(r) for r in few}
    current_family_targets = Counter(family(r) for r in few)

    candidate_pool = defaultdict(list)
    unresolved_ready = []

    for r in ready:
        cid = case_id(r)
        if cid in current_few_ids:
            continue

        scene, methods, scenes = resolve_scene(nusc, fn_idx, r)
        if not scene:
            unresolved_ready.append({
                "case_id": cid,
                "family": family(r),
                "candidate_scenes": scenes,
                "methods": methods,
            })
            continue

        if scene in gold_scenes:
            continue

        candidate_pool[family(r)].append({
            "case_id": cid,
            "question_family": family(r),
            "scene_token": scene,
            "reference_answer": r.get("reference_answer"),
            "sufficiency": r.get("sufficiency"),
            "answerability": r.get("answerability"),
            "existing_leakage_group": r.get("leakage_group"),
            "resolution_methods": methods,
        })

    print("=== STAGE 52I CLEAN FEW-SHOT REPLACEMENT AUDIT ===")
    print("current few-shot cases needing replacement:", len(few))
    print("current per-family targets:", dict(current_family_targets))
    print("existing gold unique scenes:", len(gold_scenes))
    print("READY unresolved during audit:", len(unresolved_ready))

    report = {
        "current_fewshot_count": len(few),
        "current_family_targets": dict(current_family_targets),
        "existing_gold_unique_scenes": len(gold_scenes),
        "ready_unresolved": unresolved_ready,
        "families": {},
    }

    all_enough = True

    for fam in sorted(current_family_targets):
        needed = current_family_targets[fam]
        pool = candidate_pool.get(fam, [])

        by_scene = defaultdict(list)
        for x in pool:
            by_scene[x["scene_token"]].append(x)

        unique_scenes = len(by_scene)

        # Suggest one case per scene first.
        suggestions = []
        for scene in sorted(by_scene):
            suggestions.append(sorted(by_scene[scene], key=lambda x: x["case_id"])[0])
            if len(suggestions) >= args.show_per_family:
                break

        enough = unique_scenes >= needed
        all_enough = all_enough and enough

        print(f"\n{fam}")
        print("  replacements needed:", needed)
        print("  clean candidate cases:", len(pool))
        print("  clean candidate scenes:", unique_scenes)
        print("  enough distinct scenes:", enough)

        for x in suggestions:
            print(
                "   CANDIDATE",
                x["case_id"],
                "| scene=",
                x["scene_token"],
                "| answer=",
                x["reference_answer"],
                "| suff=",
                x["sufficiency"],
                "| answerability=",
                x["answerability"],
            )

        report["families"][fam] = {
            "replacements_needed": needed,
            "clean_candidate_cases": len(pool),
            "clean_candidate_scenes": unique_scenes,
            "enough_distinct_scenes": enough,
            "suggestions": suggestions,
        }

    report["all_families_have_enough_clean_scenes"] = all_enough

    print("\n=== SUMMARY ===")
    print("all families have enough clean replacement scenes:", all_enough)

    out = root / "driveanswer_stage52i_clean_fewshot_replacement_audit.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Wrote:", out)
    print("No split changes were made.")

    if not all_enough:
        raise SystemExit(
            "At least one family cannot replace all leaking few-shot examples "
            "while preserving the current gold scenes."
        )


if __name__ == "__main__":
    main()
