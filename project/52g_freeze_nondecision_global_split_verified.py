#!/usr/bin/env python3
"""
52g_freeze_nondecision_global_split_verified.py

Verified global non-decision split freeze.

Uses ONLY provenance routes already tested successfully:
1. direct sample_token-like fields already handled by Stage 52B
2. state_sample_token / frame_sample_token (verified for temporal recovery)
3. source_filename -> nuScenes sample_data -> sample_token (verified for most map/spatial)
4. raw_record.graph_id payload -> nuScenes sample_token (verified for remaining 19)

Policy:
- Preserve existing V4 few-shot/gold assignments.
- Canonicalize every record to nuScenes scene_token.
- Abort if existing few-shot and gold overlap by scene.
- Add Stage-48 QF_TEMPORAL_RELATION_CHANGE only.
- Select 3 temporal few-shot examples from clean scenes.
- Withhold all sibling temporal cases from those few-shot scenes.
- Put remaining temporal cases on evaluation side only when they do not overlap few-shot scenes.
- Do not duplicate Stage-48 spatial cases already represented in V4.
- No decision cases.
- No Qwen.
- Default is preflight only. Use --write only after PASS.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from nuscenes.nuscenes import NuScenes

DECISION = "QF_EVIDENCE_CONDITIONED_DECISION"
TEMPORAL = "QF_TEMPORAL_RELATION_CHANGE"

def read_jsonl(path: Path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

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

def reference_answer(r: dict) -> str:
    for d in walk(r):
        for k in ("reference_answer", "gold_answer", "correct_answer"):
            v = norm(d.get(k))
            if v:
                return v.upper()
    return ""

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

def filename_index(nusc):
    idx = {}
    collisions = set()
    for sd in nusc.sample_data:
        fn = norm(sd.get("filename"))
        st = norm(sd.get("sample_token"))
        if not fn or not st:
            continue
        if fn in idx and idx[fn] != st:
            collisions.add(fn)
        else:
            idx[fn] = st
    if collisions:
        raise RuntimeError(f"sample_data filename collisions: {len(collisions)}")
    return idx

def scene_for_sample(nusc, tok):
    return nusc.get("sample", tok)["scene_token"]

def resolve_scene(nusc, fn_idx, r):
    evidence = []

    # Route 1 + 2: direct and discovered sample-token fields.
    for tok in direct_tokens(r):
        try:
            evidence.append(("TOKEN_FIELD", tok, scene_for_sample(nusc, tok)))
        except Exception:
            pass

    # Route 3: source filename.
    for fn in source_filenames(r):
        st = fn_idx.get(fn)
        if st:
            try:
                evidence.append(("SOURCE_FILENAME", fn, scene_for_sample(nusc, st)))
            except Exception:
                pass

    # Route 4: graph_id payload.
    gt = graph_id_token(r)
    if gt:
        try:
            evidence.append(("GRAPH_ID", gt, scene_for_sample(nusc, gt)))
        except Exception:
            pass

    scenes = sorted({x[2] for x in evidence})
    if len(scenes) == 1:
        return scenes[0], evidence
    if len(scenes) == 0:
        return None, evidence
    raise RuntimeError(f"{case_id(r)} resolves to multiple scenes: {scenes}")

def enrich(nusc, fn_idx, r, source_split):
    scene, evidence = resolve_scene(nusc, fn_idx, r)
    out = dict(r)
    out["_split_audit"] = {
        "source_split": source_split,
        "canonical_scene_token": scene,
        "canonical_leakage_group": f"scene:{scene}" if scene else None,
        "resolution_methods": sorted({x[0] for x in evidence}),
    }
    return out

def fam_counts(rows):
    return dict(Counter(family(r) or "UNKNOWN" for r in rows))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home()/"Desktop/nuscenes/driveanswer_world_truth_completion")
    ap.add_argument("--nuscenes-root", type=Path, default=Path.home()/"Desktop/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--temporal-fewshot", type=int, default=3)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    v4 = root/"driveanswer_mini_reconciled_v4"
    p_few = v4/"fewshot_frozen.jsonl"
    p_gold = v4/"gold_frozen_candidates.jsonl"
    p_temp = root/"driveanswer_stage48_question_freeze"/"temporal_gold_candidates.jsonl"
    p_spatial = root/"driveanswer_stage48_question_freeze"/"spatial_gold_candidates.jsonl"

    for p in (p_few,p_gold,p_temp,p_spatial):
        if not p.exists():
            raise SystemExit(f"Missing required file: {p}")

    nusc = NuScenes(
        version=args.version,
        dataroot=str(detect_sdk_root(args.nuscenes_root.expanduser().resolve(), args.version)),
        verbose=False,
    )
    fn_idx = filename_index(nusc)

    old_few = [r for r in read_jsonl(p_few) if family(r) != DECISION]
    old_gold = [r for r in read_jsonl(p_gold) if family(r) != DECISION]
    temporal = read_jsonl(p_temp)
    spatial48 = read_jsonl(p_spatial)

    # Verify Stage48 spatial already represented by case ID in existing split.
    existing_ids = {case_id(r) for r in old_few + old_gold}
    missing_spatial = sorted({case_id(r) for r in spatial48} - existing_ids)
    if missing_spatial:
        raise SystemExit(f"Stage48 spatial cases missing from V4 split: {missing_spatial}")

    efew = [enrich(nusc, fn_idx, r, "V4_FEWSHOT") for r in old_few]
    egold = [enrich(nusc, fn_idx, r, "V4_GOLD") for r in old_gold]
    etemp = [enrich(nusc, fn_idx, r, "STAGE48_TEMPORAL") for r in temporal]

    unresolved = [
        {"case_id":case_id(r),"family":family(r),"source":r["_split_audit"]["source_split"]}
        for r in efew+egold+etemp
        if not r["_split_audit"]["canonical_scene_token"]
    ]

    print("=== STAGE 52G VERIFIED GLOBAL PREFLIGHT ===")
    print("existing few-shot:", len(efew), fam_counts(efew))
    print("existing gold:", len(egold), fam_counts(egold))
    print("stage48 temporal:", len(etemp))
    print("unresolved after verified resolver:", len(unresolved))

    if unresolved:
        for x in unresolved[:20]:
            print("UNRESOLVED", x)
        raise SystemExit("Verified resolver still has unresolved cases.")

    old_few_scenes = {r["_split_audit"]["canonical_scene_token"] for r in efew}
    old_gold_scenes = {r["_split_audit"]["canonical_scene_token"] for r in egold}
    old_overlap = sorted(old_few_scenes & old_gold_scenes)

    print("existing canonical scene overlap:", len(old_overlap))
    if old_overlap:
        print("overlap scenes:", old_overlap[:20])
        raise SystemExit("Existing V4 few-shot/gold has scene-level leakage; repair before adding temporal.")

    # Group temporal by scene.
    by_scene = defaultdict(list)
    for r in etemp:
        by_scene[r["_split_audit"]["canonical_scene_token"]].append(r)

    clean_scenes = sorted(
        s for s in by_scene
        if s not in old_few_scenes and s not in old_gold_scenes
    )

    # Pick up to requested demonstrations from separate clean scenes,
    # trying to include both CHANGED and UNCHANGED.
    temporal_few = []
    chosen_scenes = set()

    for wanted_label in ("CHANGED","UNCHANGED"):
        if len(temporal_few) >= args.temporal_fewshot:
            break
        found = False
        for s in clean_scenes:
            if s in chosen_scenes:
                continue
            for r in sorted(by_scene[s], key=case_id):
                if reference_answer(r) == wanted_label:
                    temporal_few.append(r)
                    chosen_scenes.add(s)
                    found = True
                    break
            if found:
                break

    for s in clean_scenes:
        if len(temporal_few) >= args.temporal_fewshot:
            break
        if s in chosen_scenes:
            continue
        temporal_few.append(sorted(by_scene[s], key=case_id)[0])
        chosen_scenes.add(s)

    if len(temporal_few) != args.temporal_fewshot:
        raise SystemExit(
            f"Could only choose {len(temporal_few)} clean temporal few-shot examples."
        )

    temporal_gold = []
    withheld = []

    selected_ids_by_scene = {
        r["_split_audit"]["canonical_scene_token"]: case_id(r)
        for r in temporal_few
    }

    for s, rows in sorted(by_scene.items()):
        if s in chosen_scenes:
            selected_id = selected_ids_by_scene[s]
            for r in rows:
                if case_id(r) != selected_id:
                    withheld.append({
                        "case_id": case_id(r),
                        "scene_token": s,
                        "reason": "SAME_SCENE_AS_TEMPORAL_FEWSHOT",
                        "source_record": r,
                    })
            continue

        if s in old_few_scenes:
            for r in rows:
                withheld.append({
                    "case_id": case_id(r),
                    "scene_token": s,
                    "reason": "SCENE_ALREADY_USED_BY_EXISTING_FEWSHOT",
                    "source_record": r,
                })
            continue

        temporal_gold.extend(rows)

    final_few = efew + temporal_few
    final_gold = egold + temporal_gold

    few_scenes = {r["_split_audit"]["canonical_scene_token"] for r in final_few}
    gold_scenes = {r["_split_audit"]["canonical_scene_token"] for r in final_gold}
    final_overlap = sorted(few_scenes & gold_scenes)

    if final_overlap:
        raise SystemExit(f"Internal final scene overlap: {final_overlap[:20]}")
    if {case_id(r) for r in final_few} & {case_id(r) for r in final_gold}:
        raise SystemExit("Internal case-ID overlap.")

    summary = {
        "verified_resolver_unresolved": 0,
        "existing_v4_fewshot": len(efew),
        "existing_v4_gold": len(egold),
        "stage48_temporal_input": len(etemp),
        "temporal_unique_scenes": len(by_scene),
        "temporal_clean_scenes_available": len(clean_scenes),
        "temporal_fewshot_added": len(temporal_few),
        "temporal_fewshot_answers": dict(Counter(reference_answer(r) for r in temporal_few)),
        "temporal_gold_added": len(temporal_gold),
        "temporal_withheld": len(withheld),
        "final_fewshot": len(final_few),
        "final_gold": len(final_gold),
        "final_fewshot_by_family": fam_counts(final_few),
        "final_gold_by_family": fam_counts(final_gold),
        "final_fewshot_unique_scenes": len(few_scenes),
        "final_gold_unique_scenes": len(gold_scenes),
        "final_scene_overlap": 0,
        "policy": {
            "existing_v4_assignments_preserved": True,
            "stage48_spatial_not_duplicated": True,
            "decision_excluded": True,
            "leakage_unit": "nuScenes scene_token",
            "same_scene_never_split_across_fewshot_and_gold": True,
            "verified_resolution_routes": [
                "sample token fields",
                "state/frame sample token",
                "source_filename -> sample_data -> sample_token",
                "graph_id payload -> sample_token",
            ],
        },
    }

    print("\n=== STAGE 52G PROPOSED FREEZE ===")
    print(json.dumps(summary, indent=2))

    if not args.write:
        print("\nPRECHECK PASS: nothing written. Re-run with --write only if this looks correct.")
        return

    out = root/"driveanswer_stage52g_nondecision_freeze"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out/"fewshot_frozen_v5_nondecision.jsonl", final_few)
    write_jsonl(out/"gold_frozen_v5_nondecision.jsonl", final_gold)
    write_jsonl(out/"temporal_fewshot_added.jsonl", temporal_few)
    write_jsonl(out/"temporal_gold_added.jsonl", temporal_gold)
    write_jsonl(out/"temporal_withheld_due_to_scene_leakage.jsonl", withheld)
    (out/"split_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Wrote:", out)

if __name__ == "__main__":
    main()
