#!/usr/bin/env python3
"""
49a2_extract_privileged_decision_evidence_autoroot.py

DriveAnswer Stage 49A
---------------------
Extracts privileged, deterministic decision evidence for the Stage-48
decision-question candidates.

This script DOES NOT assign PROCEED/SLOW/STOP/DEFER yet.

Why:
- We first inspect the actual distribution of distances, relative motion,
  corridor occupancy, and conflict times.
- Then Stage 49B can calibrate explicit thresholds from the dataset rather
  than inventing ad-hoc decision rules.

Decision-time convention:
- The five frames are chronological.
- The driving action is defined at the LAST frame.
- Earlier frames provide temporal history.
- This avoids using post-decision/future frames as evidence.

Outputs:
  driveanswer_stage49a_decision_evidence/
    decision_evidence.jsonl
    decision_agent_evidence.csv
    decision_case_summary.csv
    stage49a_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes


DYNAMIC_PREFIXES = (
    "human.pedestrian",
    "vehicle.car",
    "vehicle.bus",
    "vehicle.truck",
    "vehicle.trailer",
    "vehicle.construction",
    "vehicle.motorcycle",
    "vehicle.bicycle",
    "vehicle.emergency",
)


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


def unwrap_stage48(row: dict) -> dict:
    """
    Stage48 row:
      source_record -> Stage47 accepted row
        source_record -> Stage45b decision sequence
    """
    r = row.get("source_record")
    if isinstance(r, dict):
        return r
    return row


def sequence_record(stage47: dict) -> dict:
    r = stage47.get("source_record")
    return r if isinstance(r, dict) else {}


def yaw_from_quaternion(q) -> float:
    # nuScenes rotation is [w, x, y, z].
    return Quaternion(q).yaw_pitch_roll[0]


def world_to_ego_xy(point_xy, ego_translation, ego_rotation):
    """
    Transform global XY to ego-local coordinates:
      +x forward
      +y left
    """
    dx = float(point_xy[0]) - float(ego_translation[0])
    dy = float(point_xy[1]) - float(ego_translation[1])
    yaw = yaw_from_quaternion(ego_rotation)

    c = math.cos(yaw)
    s = math.sin(yaw)

    x = c * dx + s * dy
    y = -s * dx + c * dy
    return float(x), float(y)


def ego_pose_for_sample(nusc: NuScenes, sample: dict, camera: str):
    sd_token = sample["data"].get(camera)
    if not sd_token:
        # Fallback to CAM_FRONT because every keyframe sample should have it.
        sd_token = sample["data"]["CAM_FRONT"]
    sd = nusc.get("sample_data", sd_token)
    return nusc.get("ego_pose", sd["ego_pose_token"])


def sample_timestamp_s(sample: dict) -> float:
    return float(sample["timestamp"]) / 1e6


def annotation_by_instance(nusc: NuScenes, sample: dict) -> dict[str, dict]:
    out = {}
    for tok in sample.get("anns", []):
        ann = nusc.get("sample_annotation", tok)
        out[ann["instance_token"]] = ann
    return out


def category_is_dynamic(cat: str) -> bool:
    return any(cat.startswith(p) for p in DYNAMIC_PREFIXES)


def finite_diff(values, times):
    """
    Central difference where possible; forward/backward at ends.
    Missing values propagate as None.
    """
    out = [None] * len(values)
    n = len(values)

    for i in range(n):
        if values[i] is None:
            continue

        j0 = i - 1
        while j0 >= 0 and values[j0] is None:
            j0 -= 1

        j1 = i + 1
        while j1 < n and values[j1] is None:
            j1 += 1

        if j0 >= 0 and j1 < n:
            dt = times[j1] - times[j0]
            if dt > 1e-6:
                out[i] = (values[j1] - values[j0]) / dt
        elif j0 >= 0:
            dt = times[i] - times[j0]
            if dt > 1e-6:
                out[i] = (values[i] - values[j0]) / dt
        elif j1 < n:
            dt = times[j1] - times[i]
            if dt > 1e-6:
                out[i] = (values[j1] - values[i]) / dt

    return out


def safe_min(vals):
    vals = [v for v in vals if isinstance(v, (int, float)) and math.isfinite(v)]
    return min(vals) if vals else None


def safe_max(vals):
    vals = [v for v in vals if isinstance(v, (int, float)) and math.isfinite(v)]
    return max(vals) if vals else None


def estimated_time_to_corridor(x, y, vx, vy, corridor_half_width=2.25):
    """
    Relative kinematic estimate at decision time.
    Returns time until agent reaches ego corridor, if moving toward it and
    projected forward position is plausible.
    """
    if None in (x, y, vx, vy):
        return None, None

    ay = abs(y)
    if ay <= corridor_half_width:
        return 0.0, x

    # Must be moving laterally toward y=0.
    toward = (y > 0 and vy < 0) or (y < 0 and vy > 0)
    if not toward or abs(vy) < 1e-3:
        return None, None

    t = (ay - corridor_half_width) / abs(vy)
    if t < 0 or t > 8.0:
        return None, None

    projected_x = x + vx * t
    return float(t), float(projected_x)


def longitudinal_ttc(x, vx):
    """
    Relative longitudinal TTC for an object ahead that is closing.
    x is ego-local forward distance; vx is relative longitudinal velocity.
    """
    if x is None or vx is None:
        return None
    if x <= 0 or vx >= -1e-3:
        return None
    t = x / (-vx)
    if 0 <= t <= 20:
        return float(t)
    return None


def agent_category(nusc: NuScenes, ann: dict) -> str:
    return norm(ann.get("category_name"))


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
    nusc_root = args.nuscenes_root.expanduser().resolve()

    # Auto-detect the nuScenes SDK dataroot. The SDK expects:
    #   <dataroot>/<version>/category.json
    # Common local layouts for this project are:
    #   ~/Desktop/nuscenes/v1.0-mini/category.json
    #   ~/Desktop/nuscenes/v1.0-mini/v1.0-mini/category.json
    # In the second case the SDK dataroot must be ~/Desktop/nuscenes/v1.0-mini.
    sdk_root_candidates = [
        nusc_root,
        nusc_root / args.version,
    ]
    sdk_root = None
    for cand in sdk_root_candidates:
        if (cand / args.version / "category.json").exists():
            sdk_root = cand
            break

    if sdk_root is None:
        tried = [
            str(c / args.version / "category.json")
            for c in sdk_root_candidates
        ]
        raise SystemExit(
            "Could not locate nuScenes metadata. Expected category.json at one "
            "of:\n  - " + "\n  - ".join(tried)
        )

    print(f"Using nuScenes SDK dataroot: {sdk_root}")

    inp = (
        root
        / "driveanswer_stage48_question_freeze"
        / "decision_question_candidates.jsonl"
    )
    if not inp.exists():
        raise SystemExit(f"Missing {inp}")

    out_dir = root / "driveanswer_stage49a_decision_evidence"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(inp)

    print("Loading nuScenes...")
    nusc = NuScenes(
        version=args.version,
        dataroot=str(sdk_root),
        verbose=False,
    )

    all_case_rows = []
    agent_rows = []

    for idx, stage48 in enumerate(rows, 1):
        s47 = unwrap_stage48(stage48)
        seq = sequence_record(s47)

        case_id = norm(s47.get("case_id") or stage48.get("case_id"))
        question = norm(s47.get("refined_question"))
        frames = seq.get("frames") if isinstance(seq.get("frames"), list) else []

        if len(frames) < 2:
            all_case_rows.append({
                "case_id": case_id,
                "question": question,
                "status": "INSUFFICIENT_SEQUENCE",
            })
            print(f"[{idx}/{len(rows)}] REVIEW {case_id} insufficient sequence")
            continue

        # Chronological order is authoritative.
        frames = sorted(
            frames,
            key=lambda f: (
                float(f.get("timestamp") or 0),
                int(f.get("frame_index") or 0),
            ),
        )

        samples = [nusc.get("sample", f["sample_token"]) for f in frames]
        times = [sample_timestamp_s(s) for s in samples]

        camera = norm(seq.get("selected_camera")) or "CAM_FRONT"
        ego_poses = [ego_pose_for_sample(nusc, s, camera) for s in samples]

        # Ego displacement/speed in global coordinates.
        ego_x = [float(p["translation"][0]) for p in ego_poses]
        ego_y = [float(p["translation"][1]) for p in ego_poses]
        ego_speed = [None] * len(frames)
        for i in range(len(frames)):
            if i == 0:
                j0, j1 = 0, 1
            elif i == len(frames) - 1:
                j0, j1 = i - 1, i
            else:
                j0, j1 = i - 1, i + 1
            dt = times[j1] - times[j0]
            if dt > 1e-6:
                d = math.hypot(
                    ego_x[j1] - ego_x[j0],
                    ego_y[j1] - ego_y[j0],
                )
                ego_speed[i] = d / dt

        ann_maps = [annotation_by_instance(nusc, s) for s in samples]

        # Union of all dynamic instances visible in GT across the sequence.
        instance_tokens = set()
        for amap in ann_maps:
            for inst, ann in amap.items():
                if category_is_dynamic(agent_category(nusc, ann)):
                    instance_tokens.add(inst)

        per_agents = []

        for inst in sorted(instance_tokens):
            rel_x = []
            rel_y = []
            cats = []
            present = []

            for amap, pose in zip(ann_maps, ego_poses):
                ann = amap.get(inst)
                if ann is None:
                    rel_x.append(None)
                    rel_y.append(None)
                    cats.append(None)
                    present.append(False)
                    continue

                x, y = world_to_ego_xy(
                    ann["translation"][:2],
                    pose["translation"],
                    pose["rotation"],
                )
                rel_x.append(x)
                rel_y.append(y)
                cats.append(agent_category(nusc, ann))
                present.append(True)

            vx = finite_diff(rel_x, times)
            vy = finite_diff(rel_y, times)

            decision_i = len(frames) - 1
            x_now = rel_x[decision_i]
            y_now = rel_y[decision_i]
            vx_now = vx[decision_i]
            vy_now = vy[decision_i]

            t_corridor, x_at_corridor = estimated_time_to_corridor(
                x_now, y_now, vx_now, vy_now
            )
            ttc = longitudinal_ttc(x_now, vx_now)

            valid_ranges = [
                math.hypot(x, y)
                for x, y in zip(rel_x, rel_y)
                if x is not None and y is not None
            ]

            # Sign change is a useful privileged indicator of crossing the ego axis.
            yvals = [y for y in rel_y if y is not None]
            lateral_sign_change = (
                any(y < -0.5 for y in yvals)
                and any(y > 0.5 for y in yvals)
            )

            agent = {
                "instance_token": inst,
                "category": next((c for c in reversed(cats) if c), ""),
                "present_frames": int(sum(present)),
                "decision_frame_present": bool(present[decision_i]),
                "rel_x_m": rel_x,
                "rel_y_m": rel_y,
                "rel_vx_mps": vx,
                "rel_vy_mps": vy,
                "decision_rel_x_m": x_now,
                "decision_rel_y_m": y_now,
                "decision_rel_vx_mps": vx_now,
                "decision_rel_vy_mps": vy_now,
                "decision_range_m": (
                    math.hypot(x_now, y_now)
                    if x_now is not None and y_now is not None
                    else None
                ),
                "min_range_m": safe_min(valid_ranges),
                "min_abs_lateral_m": safe_min(
                    [abs(y) for y in rel_y if y is not None]
                ),
                "min_forward_m": safe_min(
                    [x for x in rel_x if x is not None and x > 0]
                ),
                "longitudinal_ttc_s": ttc,
                "time_to_ego_corridor_s": t_corridor,
                "projected_x_at_corridor_m": x_at_corridor,
                "lateral_sign_change": lateral_sign_change,
                "in_forward_corridor_now": bool(
                    x_now is not None
                    and y_now is not None
                    and 0.0 < x_now <= 40.0
                    and abs(y_now) <= 2.25
                ),
                "near_forward_corridor_now": bool(
                    x_now is not None
                    and y_now is not None
                    and 0.0 < x_now <= 40.0
                    and abs(y_now) <= 5.0
                ),
            }
            per_agents.append(agent)

            agent_rows.append({
                "case_id": case_id,
                **{
                    k: v
                    for k, v in agent.items()
                    if not isinstance(v, list)
                },
            })

        decision_present = [
            a for a in per_agents
            if a["decision_frame_present"]
            and a["decision_rel_x_m"] is not None
            and a["decision_rel_x_m"] > -10.0
            and a["decision_range_m"] is not None
            and a["decision_range_m"] <= 60.0
        ]

        corridor_now = [
            a for a in decision_present
            if a["in_forward_corridor_now"]
        ]

        predicted_corridor = [
            a for a in decision_present
            if a["time_to_ego_corridor_s"] is not None
            and a["projected_x_at_corridor_m"] is not None
            and 0.0 < a["projected_x_at_corridor_m"] <= 40.0
        ]

        closing = [
            a for a in decision_present
            if a["longitudinal_ttc_s"] is not None
        ]

        case_row = {
            "case_id": case_id,
            "question_family": "QF_EVIDENCE_CONDITIONED_DECISION",
            "refined_question": question,
            "decision_time_policy": "LAST_FRAME_OF_FIVE_FRAME_SEQUENCE",
            "decision_frame_index": len(frames) - 1,
            "camera": camera,
            "sample_tokens": [s["token"] for s in samples],
            "timestamps_s": times,
            "ego_speed_mps": ego_speed,
            "decision_ego_speed_mps": ego_speed[-1],
            "num_dynamic_instances_sequence": len(per_agents),
            "num_dynamic_instances_decision_nearby": len(decision_present),
            "num_in_forward_corridor_now": len(corridor_now),
            "num_predicted_corridor_entries": len(predicted_corridor),
            "num_longitudinal_closing_ttc": len(closing),
            "min_forward_corridor_distance_m": safe_min(
                [a["decision_rel_x_m"] for a in corridor_now]
            ),
            "min_predicted_corridor_time_s": safe_min(
                [a["time_to_ego_corridor_s"] for a in predicted_corridor]
            ),
            "min_predicted_corridor_x_m": safe_min(
                [a["projected_x_at_corridor_m"] for a in predicted_corridor]
            ),
            "min_longitudinal_ttc_s": safe_min(
                [a["longitudinal_ttc_s"] for a in closing]
            ),
            "agents": per_agents,
            "stage49a_status": "EVIDENCE_EXTRACTED",
            "reference_answer": "UNRESOLVED",
            "automatic_label_assigned": False,
        }
        all_case_rows.append(case_row)

        print(
            f"[{idx}/{len(rows)}] {case_id} "
            f"v={ego_speed[-1]:.2f}m/s "
            f"corridor={len(corridor_now)} "
            f"pred={len(predicted_corridor)} "
            f"ttc={case_row['min_longitudinal_ttc_s']}"
        )

    write_jsonl(out_dir / "decision_evidence.jsonl", all_case_rows)

    case_csv_fields = [
        "case_id",
        "stage49a_status",
        "decision_ego_speed_mps",
        "num_dynamic_instances_sequence",
        "num_dynamic_instances_decision_nearby",
        "num_in_forward_corridor_now",
        "num_predicted_corridor_entries",
        "num_longitudinal_closing_ttc",
        "min_forward_corridor_distance_m",
        "min_predicted_corridor_time_s",
        "min_predicted_corridor_x_m",
        "min_longitudinal_ttc_s",
        "refined_question",
    ]
    with (out_dir / "decision_case_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=case_csv_fields)
        w.writeheader()
        for r in all_case_rows:
            w.writerow({k: r.get(k) for k in case_csv_fields})

    agent_fields = [
        "case_id",
        "instance_token",
        "category",
        "present_frames",
        "decision_frame_present",
        "decision_rel_x_m",
        "decision_rel_y_m",
        "decision_rel_vx_mps",
        "decision_rel_vy_mps",
        "decision_range_m",
        "min_range_m",
        "min_abs_lateral_m",
        "min_forward_m",
        "longitudinal_ttc_s",
        "time_to_ego_corridor_s",
        "projected_x_at_corridor_m",
        "lateral_sign_change",
        "in_forward_corridor_now",
        "near_forward_corridor_now",
    ]
    with (out_dir / "decision_agent_evidence.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=agent_fields)
        w.writeheader()
        for r in agent_rows:
            w.writerow({k: r.get(k) for k in agent_fields})

    usable = [r for r in all_case_rows if r.get("stage49a_status") == "EVIDENCE_EXTRACTED"]

    summary = {
        "input_decision_question_candidates": len(rows),
        "evidence_extracted": len(usable),
        "insufficient_sequence": len(rows) - len(usable),
        "decision_time_policy": "LAST_FRAME_OF_FIVE_FRAME_SEQUENCE",
        "automatic_labels_assigned": 0,
        "case_feature_coverage": {
            "with_current_forward_corridor_agent": sum(
                bool(r.get("num_in_forward_corridor_now"))
                for r in usable
            ),
            "with_predicted_corridor_entry": sum(
                bool(r.get("num_predicted_corridor_entries"))
                for r in usable
            ),
            "with_longitudinal_ttc": sum(
                r.get("min_longitudinal_ttc_s") is not None
                for r in usable
            ),
        },
        "policy": {
            "privileged_world_truth_used": True,
            "qwen_used": False,
            "legacy_single_frame_answer_used": False,
            "future_frames_after_decision_used": False,
            "decision_thresholds_calibrated_here": False,
        },
    }

    write_json(out_dir / "stage49a_summary.json", summary)

    print("\n=== STAGE 49A SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("Wrote:", out_dir)


if __name__ == "__main__":
    main()
