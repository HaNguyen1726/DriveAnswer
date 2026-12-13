#!/usr/bin/env python3
"""
52b_freeze_nondecision_global_split.py

Targeted, leakage-safe freeze for CURRENT non-decision families.

Goals:
- Preserve existing V4 few-shot/gold assignments whenever possible.
- Add only Stage-48 QF_TEMPORAL_RELATION_CHANGE.
- Do NOT modify decision or map observations.
- Canonicalize leakage at SCENE level using nuScenes sample->scene mapping.
- Refuse to write if existing V4 few-shot/gold already overlap by canonical scene.
- Refuse to invent scene groups when no sample token can be recovered.
- Select temporal few-shot examples only from scenes absent from existing gold.
- Put remaining temporal cases into gold only if their scenes are absent from all few-shot scenes.
- Keep Stage-48 spatial untouched because those 8 case IDs are already represented in V4.

Default is read-only preflight. Use --write only after preflight passes.

Outputs with --write:
  driveanswer_stage52b_nondecision_freeze/
    fewshot_frozen_v5_nondecision.jsonl
    gold_frozen_v5_nondecision.jsonl
    temporal_fewshot_added.jsonl
    temporal_gold_added.jsonl
    excluded_due_to_scene_leakage.jsonl
    split_manifest.json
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


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def walk(obj: Any):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk(v)


def norm(v: Any) -> str:
    return "" if v is None else str(v).strip()


def family(r: dict) -> str:
    for d in walk(r):
        for k in ("question_family", "normalized_family", "family"):
            v = norm(d.get(k))
            if v.startswith("QF_"):
                return v
    return ""


def case_id(r: dict) -> str:
    for k in ("case_id", "question_id", "id"):
        if norm(r.get(k)):
            return norm(r[k])
    return ""


def reference_answer(r: dict) -> str:
    for d in walk(r):
        for k in ("reference_answer", "gold_answer", "correct_answer"):
            if norm(d.get(k)):
                return norm(d[k]).upper()
    return ""


def detect_sdk_root(base: Path, version: str) -> Path:
    for cand in (base, base / version):
        if (cand / version / "category.json").exists():
            return cand
    raise SystemExit(f"Could not locate nuScenes metadata below {base}")


def sample_tokens(r: dict) -> list[str]:
    """
    Recover only actual sample-token fields already present in records.
    Do not parse opaque case IDs.
    """
    out = []

    preferred_keys = {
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

    for d in walk(r):
        for k in preferred_keys:
            v = d.get(k)
            if isinstance(v, str) and v.strip():
                out.append(v.strip())
        for k in list_keys:
            v = d.get(k)
            if isinstance(v, list):
                for x in v:
                    if isinstance(x, str) and x.strip():
                        out.append(x.strip())

    # Stable de-duplication.
    seen = set()
    uniq = []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


def canonical_scene(nusc: NuScenes, r: dict) -> tuple[str | None, list[str]]:
    toks = sample_tokens(r)
    if not toks:
        return None, []

    scenes = []
    bad = []
    for tok in toks:
        try:
            smp = nusc.get("sample", tok)
            scenes.append(smp["scene_token"])
        except Exception:
            bad.append(tok)

    uniq = sorted(set(scenes))
    if len(uniq) == 1:
        return uniq[0], bad
    if len(uniq) > 1:
        raise ValueError(f"RECORD_SPANS_MULTIPLE_SCENES:{uniq}")
    return None, bad


def enrich(nusc: NuScenes, r: dict, split_name: str) -> dict:
    scene, bad = canonical_scene(nusc, r)
    out = dict(r)
    out["_split_audit"] = {
        "source_split": split_name,
        "canonical_scene_token": scene,
        "canonical_leakage_group": f"scene:{scene}" if scene else None,
        "unresolved_sample_tokens": bad,
    }
    return out


def fam_counts(rows):
    return dict(Counter(family(r) or "UNKNOWN" for r in rows))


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
    ap.add_argument("--temporal-fewshot", type=int, default=3)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    sdk_root = detect_sdk_root(args.nuscenes_root.expanduser().resolve(), args.version)
    nusc = NuScenes(version=args.version, dataroot=str(sdk_root), verbose=False)

    v4 = root / "driveanswer_mini_reconciled_v4"
    p_few = v4 / "fewshot_frozen.jsonl"
    p_gold = v4 / "gold_frozen_candidates.jsonl"
    p_temp = root / "driveanswer_stage48_question_freeze" / "temporal_gold_candidates.jsonl"
    p_spatial = root / "driveanswer_stage48_question_freeze" / "spatial_gold_candidates.jsonl"

    for p in (p_few, p_gold, p_temp, p_spatial):
        if not p.exists():
            raise SystemExit(f"Missing required file: {p}")

    old_few = [r for r in read_jsonl(p_few) if family(r) != DECISION]
    old_gold = [r for r in read_jsonl(p_gold) if family(r) != DECISION]
    temporal = read_jsonl(p_temp)
    spatial48 = read_jsonl(p_spatial)

    # Stage48 spatial should already be represented in V4 by case ID.
    v4_ids = {case_id(r) for r in old_few + old_gold}
    spatial_ids = {case_id(r) for r in spatial48}
    missing_spatial = sorted(spatial_ids - v4_ids)

    print("=== STAGE 52B PRECHECK ===")
    print("existing few-shot:", len(old_few), fam_counts(old_few))
    print("existing gold:", len(old_gold), fam_counts(old_gold))
    print("stage48 temporal:", len(temporal), fam_counts(temporal))
    print("stage48 spatial:", len(spatial48), "not represented in V4 split:", len(missing_spatial))

    if missing_spatial:
        print("Missing Stage48 spatial IDs:", missing_spatial[:20])
        raise SystemExit("Spatial assumption failed; no split changes made.")

    # Enrich actual records with canonical scene.
    efew, egold, etemp = [], [], []
    unresolved = []

    for split_name, src, dst in (
        ("V4_FEWSHOT", old_few, efew),
        ("V4_GOLD", old_gold, egold),
        ("STAGE48_TEMPORAL", temporal, etemp),
    ):
        for r in src:
            try:
                x = enrich(nusc, r, split_name)
            except ValueError as e:
                unresolved.append({"case_id": case_id(r), "split": split_name, "error": str(e)})
                continue
            if x["_split_audit"]["canonical_scene_token"] is None:
                unresolved.append({
                    "case_id": case_id(r),
                    "split": split_name,
                    "error": "NO_RECOVERABLE_SAMPLE_TOKEN_TO_SCENE",
                    "sample_tokens_found": sample_tokens(r),
                })
            dst.append(x)

    print("canonical-scene unresolved records:", len(unresolved))
    if unresolved:
        for x in unresolved[:20]:
            print("UNRESOLVED", x)
        raise SystemExit("Canonical scene preflight failed; no split changes made.")

    old_few_scenes = {r["_split_audit"]["canonical_scene_token"] for r in efew}
    old_gold_scenes = {r["_split_audit"]["canonical_scene_token"] for r in egold}
    hidden_overlap = sorted(old_few_scenes & old_gold_scenes)

    print("existing few-shot unique scenes:", len(old_few_scenes))
    print("existing gold unique scenes:", len(old_gold_scenes))
    print("existing canonical scene overlap:", len(hidden_overlap))

    if hidden_overlap:
        print("Overlap scene tokens:", hidden_overlap[:20])
        raise SystemExit(
            "Existing V4 split has hidden scene-level leakage. "
            "Repair that targeted overlap before adding Stage48 temporal."
        )

    # Group temporal by scene. No scene is split between few-shot and gold.
    by_scene = defaultdict(list)
    for r in etemp:
        by_scene[r["_split_audit"]["canonical_scene_token"]].append(r)

    # Prefer scenes not used by old few-shot or old gold.
    clean_scenes = sorted(
        s for s in by_scene
        if s not in old_few_scenes and s not in old_gold_scenes
    )

    print("temporal unique scenes:", len(by_scene))
    print("temporal scenes clean vs existing split:", len(clean_scenes))
    print("temporal scenes colliding existing few-shot:", sum(s in old_few_scenes for s in by_scene))
    print("temporal scenes colliding existing gold:", sum(s in old_gold_scenes for s in by_scene))

    # Select a small temporal few-shot set by whole scenes, preferring answer diversity.
    # Need at least one CHANGED and one UNCHANGED when available.
    temporal_few = []
    chosen_few_scenes = set()
    wanted = args.temporal_fewshot

    answer_to_candidates = defaultdict(list)
    for s in clean_scenes:
        for r in by_scene[s]:
            answer_to_candidates[reference_answer(r)].append((s, r))

    for label in ("CHANGED", "UNCHANGED"):
        if len(temporal_few) >= wanted:
            break
        for s, r in answer_to_candidates.get(label, []):
            if s in chosen_few_scenes:
                continue
            temporal_few.append(r)
            chosen_few_scenes.add(s)
            break

    for s in clean_scenes:
        if len(temporal_few) >= wanted:
            break
        if s in chosen_few_scenes:
            continue
        # One demonstration from a new scene.
        temporal_few.append(sorted(by_scene[s], key=case_id)[0])
        chosen_few_scenes.add(s)

    if len(temporal_few) < wanted:
        raise SystemExit(
            f"Could only choose {len(temporal_few)} clean temporal few-shot examples; "
            f"requested {wanted}."
        )

    all_few_scenes = old_few_scenes | chosen_few_scenes

    temporal_gold = []
    excluded = []
    for s, rows in sorted(by_scene.items()):
        if s in chosen_few_scenes:
            # Whole scene reserved from evaluation. Only selected demo is written as few-shot;
            # sibling cases are withheld to prevent leakage.
            for r in rows:
                if case_id(r) != case_id(next(x for x in temporal_few if x["_split_audit"]["canonical_scene_token"] == s)):
                    excluded.append({
                        "case_id": case_id(r),
                        "reason": "SAME_SCENE_AS_TEMPORAL_FEWSHOT",
                        "scene_token": s,
                        "source_record": r,
                    })
            continue

        if s in old_few_scenes:
            for r in rows:
                excluded.append({
                    "case_id": case_id(r),
                    "reason": "SCENE_ALREADY_USED_BY_EXISTING_FEWSHOT",
                    "scene_token": s,
                    "source_record": r,
                })
            continue

        # If scene is in old gold, it can stay evaluation-side; this creates no few-shot leakage.
        temporal_gold.extend(rows)

    # Final global assertions.
    final_few = efew + temporal_few
    final_gold = egold + temporal_gold

    final_few_scenes = {r["_split_audit"]["canonical_scene_token"] for r in final_few}
    final_gold_scenes = {r["_split_audit"]["canonical_scene_token"] for r in final_gold}
    final_overlap = sorted(final_few_scenes & final_gold_scenes)

    if final_overlap:
        raise SystemExit(f"INTERNAL ERROR: final scene overlap: {final_overlap[:20]}")

    if {case_id(r) for r in final_few} & {case_id(r) for r in final_gold}:
        raise SystemExit("INTERNAL ERROR: final case-ID overlap.")

    summary = {
        "existing_v4_fewshot": len(efew),
        "existing_v4_gold": len(egold),
        "stage48_temporal_input": len(etemp),
        "temporal_fewshot_added": len(temporal_few),
        "temporal_gold_added": len(temporal_gold),
        "temporal_withheld_due_to_fewshot_scene": len(excluded),
        "final_fewshot": len(final_few),
        "final_gold": len(final_gold),
        "final_fewshot_by_family": fam_counts(final_few),
        "final_gold_by_family": fam_counts(final_gold),
        "final_fewshot_unique_scenes": len(final_few_scenes),
        "final_gold_unique_scenes": len(final_gold_scenes),
        "final_scene_overlap": len(final_overlap),
        "temporal_fewshot_answers": dict(Counter(reference_answer(r) for r in temporal_few)),
        "policy": {
            "decision_excluded": True,
            "map_observation_not_modified": True,
            "stage48_spatial_not_duplicated": True,
            "existing_v4_assignments_preserved": True,
            "leakage_unit": "nuScenes scene_token",
            "persistent_track_leakage_prevented_by_scene_grouping": True,
            "same_scene_never_split_across_fewshot_and_gold": True,
        },
    }

    print("\n=== STAGE 52B PROPOSED FREEZE ===")
    print(json.dumps(summary, indent=2))

    if not args.write:
        print("\nPRECHECK PASS: nothing written. Re-run with --write to freeze.")
        return

    out = root / "driveanswer_stage52b_nondecision_freeze"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "fewshot_frozen_v5_nondecision.jsonl", final_few)
    write_jsonl(out / "gold_frozen_v5_nondecision.jsonl", final_gold)
    write_jsonl(out / "temporal_fewshot_added.jsonl", temporal_few)
    write_jsonl(out / "temporal_gold_added.jsonl", temporal_gold)
    write_jsonl(out / "excluded_due_to_scene_leakage.jsonl", excluded)
    (out / "split_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("Wrote:", out)


if __name__ == "__main__":
    main()
