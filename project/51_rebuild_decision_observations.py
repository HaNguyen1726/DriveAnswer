#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from nuscenes.nuscenes import NuScenes

CAMERAS = {
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
}

def norm(v: Any) -> str:
    return "" if v is None else str(v).strip()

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

def write_json(path: Path, obj: Any):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def detect_sdk_root(base: Path, version: str) -> Path:
    for cand in [base, base / version]:
        if (cand / version / "category.json").exists():
            return cand
    tried = [str(c / version / "category.json") for c in [base, base / version]]
    raise SystemExit("Could not locate nuScenes metadata. Tried:\n  - " + "\n  - ".join(tried))

def unwrap_decision_record(stage48: dict) -> tuple[dict, dict]:
    s47 = stage48.get("source_record")
    if not isinstance(s47, dict):
        raise ValueError("MISSING_STAGE47_SOURCE_RECORD")
    seq = s47.get("source_record")
    if not isinstance(seq, dict):
        raise ValueError("MISSING_STAGE45B_SEQUENCE_RECORD")
    return s47, seq

def validate_schema(stage48: dict) -> tuple[list[str], dict | None, dict | None]:
    problems = []
    try:
        s47, seq = unwrap_decision_record(stage48)
    except ValueError as e:
        return [str(e)], None, None

    case_id = norm(s47.get("case_id") or stage48.get("case_id"))
    if not case_id:
        problems.append("MISSING_CASE_ID")

    if not norm(s47.get("refined_question")):
        problems.append("MISSING_REFINED_QUESTION")

    selected_camera = norm(seq.get("selected_camera"))
    if selected_camera not in CAMERAS:
        problems.append(f"INVALID_SELECTED_CAMERA:{selected_camera}")

    frames = seq.get("frames")
    if not isinstance(frames, list):
        problems.append("FRAMES_NOT_LIST")
        return problems, s47, seq

    if len(frames) != 5:
        problems.append(f"EXPECTED_5_FRAMES_GOT_{len(frames)}")

    for i, fr in enumerate(frames):
        if not isinstance(fr, dict):
            problems.append(f"FRAME_{i}_NOT_DICT")
            continue
        for key in ("frame_index", "display_index", "sample_token", "timestamp", "camera", "filename"):
            if key not in fr:
                problems.append(f"FRAME_{i}_MISSING_{key}")
        if norm(fr.get("camera")) != selected_camera:
            problems.append(f"FRAME_{i}_CAMERA_MISMATCH:{norm(fr.get('camera'))}!={selected_camera}")

    if seq.get("answer_choices") != ["PROCEED", "SLOW", "STOP", "DEFER"]:
        problems.append(f"UNEXPECTED_ANSWER_CHOICES:{seq.get('answer_choices')}")

    if norm(seq.get("reference_answer")).upper() not in {"", "UNRESOLVED"}:
        problems.append("DECISION_LABEL_ALREADY_RESOLVED_UNEXPECTEDLY")

    return problems, s47, seq

def build_frame_record(nusc: NuScenes, sample_token: str, camera: str, frame_index: int, display_index: int) -> dict:
    sample = nusc.get("sample", sample_token)
    sd_token = sample["data"].get(camera)
    if not sd_token:
        raise KeyError(f"SAMPLE_MISSING_CAMERA:{camera}")

    sd = nusc.get("sample_data", sd_token)
    filename = sd.get("filename")
    if not filename:
        raise KeyError(f"SAMPLEDATA_MISSING_FILENAME:{camera}")

    path = Path(nusc.dataroot) / filename
    return {
        "frame_index": frame_index,
        "display_index": display_index,
        "sample_token": sample_token,
        "timestamp": sample.get("timestamp"),
        "camera": camera,
        "sample_data_token": sd_token,
        "filename": filename,
        "resolved_path": str(path),
        "file_exists": path.exists(),
    }

def build_package(nusc: NuScenes, stage48: dict) -> tuple[dict | None, list[str]]:
    schema_problems, s47, seq = validate_schema(stage48)
    if schema_problems:
        return None, schema_problems
    assert s47 is not None and seq is not None

    original_frames = sorted(
        seq["frames"],
        key=lambda fr: (int(fr.get("frame_index", 0)), float(fr.get("timestamp", 0))),
    )

    selected_camera = norm(seq.get("selected_camera"))
    cameras = ["CAM_FRONT"] + ([] if selected_camera == "CAM_FRONT" else [selected_camera])

    frames_by_camera = {}
    problems = []

    for camera in cameras:
        camera_frames = []
        for pos, src_fr in enumerate(original_frames):
            sample_token = norm(src_fr.get("sample_token"))
            if not sample_token:
                problems.append(f"{camera}:FRAME_{pos}_MISSING_SAMPLE_TOKEN")
                continue
            try:
                fr = build_frame_record(
                    nusc,
                    sample_token,
                    camera,
                    int(src_fr.get("frame_index", pos)),
                    int(src_fr.get("display_index", pos + 1)),
                )
                if not fr["file_exists"]:
                    problems.append(f"{camera}:FRAME_{pos}_FILE_NOT_FOUND:{fr['resolved_path']}")
                camera_frames.append(fr)
            except Exception as e:
                problems.append(f"{camera}:FRAME_{pos}:{type(e).__name__}:{e}")
        frames_by_camera[camera] = camera_frames

    if len(cameras) == 2:
        front = frames_by_camera.get("CAM_FRONT", [])
        aux = frames_by_camera.get(selected_camera, [])
        if len(front) == 5 and len(aux) == 5:
            for i, (a, b) in enumerate(zip(front, aux)):
                if a["sample_token"] != b["sample_token"]:
                    problems.append(f"UNSYNCED_SAMPLE_TOKEN_T{i}")

    if problems:
        return None, problems

    case_id = norm(s47.get("case_id") or stage48.get("case_id"))
    return {
        "case_id": case_id,
        "question_family": "QF_EVIDENCE_CONDITIONED_DECISION",
        "refined_question": s47.get("refined_question"),
        "answer_choices": ["PROCEED", "SLOW", "STOP", "DEFER"],
        "reference_answer": "UNRESOLVED",
        "observation_configuration": {
            "type": "FRONT_ONLY_TEMPORAL" if selected_camera == "CAM_FRONT" else "FRONT_PLUS_AUXILIARY_TEMPORAL",
            "mandatory_camera": "CAM_FRONT",
            "auxiliary_camera": None if selected_camera == "CAM_FRONT" else selected_camera,
            "sequence_length": 5,
            "synchronized_by_sample_token": True,
            "decision_time": "LAST_FRAME",
        },
        "model_visible_frames_by_camera": frames_by_camera,
        "original_selected_camera": selected_camera,
        "target_instance_token": seq.get("target_instance_token"),
        "decision_relevant_agents": seq.get("decision_relevant_agents", []),
        "source_anchor_case_id": seq.get("source_anchor_case_id"),
        "provenance": {
            "stage": "51",
            "question_construction_frozen": True,
            "question_text_changed": False,
            "decision_label_changed": False,
            "observation_only_rebuild": True,
            "source_sequence_policy": seq.get("sequence_policy"),
        },
        "source_record": stage48,
    }, []

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion")
    ap.add_argument("--nuscenes-root", type=Path, default=Path.home() / "Desktop/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--camera", choices=sorted(CAMERAS), default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    inp = root / "driveanswer_stage48_question_freeze" / "decision_question_candidates.jsonl"
    if not inp.exists():
        raise SystemExit(f"Missing {inp}")

    rows = read_jsonl(inp)

    schema_failures = []
    camera_counts = Counter()
    valid_rows = []

    for rec in rows:
        probs, _, seq = validate_schema(rec)
        if probs:
            schema_failures.append({"case_id": rec.get("case_id"), "problems": probs})
            continue
        assert seq is not None
        camera_counts[norm(seq.get("selected_camera"))] += 1
        valid_rows.append(rec)

    print("=== STAGE 51 SCHEMA PREFLIGHT ===")
    print("input decision candidates:", len(rows))
    print("schema valid:", len(valid_rows))
    print("schema failures:", len(schema_failures))
    print("original selected camera counts:", dict(camera_counts))

    if schema_failures:
        for x in schema_failures[:10]:
            print(" ", x)
        raise SystemExit("Schema preflight failed. No nuScenes processing performed.")

    targeted = []
    for rec in valid_rows:
        _, seq = unwrap_decision_record(rec)
        if args.camera and norm(seq.get("selected_camera")) != args.camera:
            continue
        targeted.append(rec)

    if args.limit:
        targeted = targeted[:args.limit]

    print("targeted cases:", len(targeted))
    if args.camera:
        print("targeted original camera:", args.camera)

    sdk_root = detect_sdk_root(args.nuscenes_root.expanduser().resolve(), args.version)
    print("nuScenes SDK dataroot:", sdk_root)
    nusc = NuScenes(version=args.version, dataroot=str(sdk_root), verbose=False)

    packages, review = [], []

    for i, rec in enumerate(targeted, 1):
        pkg, problems = build_package(nusc, rec)
        cid = norm((rec.get("source_record") or {}).get("case_id") or rec.get("case_id"))
        if pkg is None:
            review.append({"case_id": cid, "stage51_status": "NEEDS_REVIEW", "problems": problems})
            print(f"[{i}/{len(targeted)}] FAIL {cid}: {problems}")
        else:
            packages.append(pkg)
            aux = pkg["observation_configuration"]["auxiliary_camera"]
            print(f"[{i}/{len(targeted)}] OK {pkg['case_id']} CAM_FRONT" + (f" + {aux}" if aux else ""))

    for pkg in packages:
        fb = pkg["model_visible_frames_by_camera"]
        assert "CAM_FRONT" in fb and len(fb["CAM_FRONT"]) == 5
        assert all(x["file_exists"] for x in fb["CAM_FRONT"])
        aux = pkg["observation_configuration"]["auxiliary_camera"]
        if aux:
            assert aux in fb and len(fb[aux]) == 5
            assert all(x["file_exists"] for x in fb[aux])
            assert [x["sample_token"] for x in fb["CAM_FRONT"]] == [x["sample_token"] for x in fb[aux]]

    summary = {
        "all_stage48_decision_candidates": len(rows),
        "schema_valid_all": len(valid_rows),
        "schema_failures_all": len(schema_failures),
        "original_camera_distribution_all": dict(camera_counts),
        "target_filter_camera": args.camera,
        "target_limit": args.limit,
        "targeted_cases": len(targeted),
        "packages_valid": len(packages),
        "needs_review": len(review),
        "policy": {
            "question_generation_rerun": False,
            "question_text_changed": False,
            "decision_gold_assigned": False,
            "mandatory_cam_front": True,
            "auxiliary_is_original_selected_camera": True,
            "synchronized_by_sample_token": True,
        },
    }

    print("\n=== STAGE 51 TARGETED PREFLIGHT SUMMARY ===")
    print(json.dumps(summary, indent=2))

    if args.preflight_only:
        if review:
            raise SystemExit(f"Preflight found {len(review)} targeted failures. Nothing written.")
        print("PRECHECK PASS: nothing written (--preflight-only).")
        return

    out_dir = root / "driveanswer_stage51_decision_observations"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "decision_observation_packages.jsonl", packages)
    write_jsonl(out_dir / "needs_review.jsonl", review)
    write_json(out_dir / "stage51_summary.json", summary)
    print("Wrote:", out_dir)

    if review:
        raise SystemExit(f"Stage51 wrote outputs but {len(review)} targeted cases need review.")

if __name__ == "__main__":
    main()
