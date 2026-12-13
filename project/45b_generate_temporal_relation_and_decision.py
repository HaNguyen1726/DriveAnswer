#!/usr/bin/env python3
"""
45b_generate_temporal_relation_and_decision.py

Generate the two remaining high-priority DriveAnswer mini families:
  A. proper foreground temporal-relation-change sequences
  B. temporal evidence-conditioned decision sequences

This script deliberately does NOT reuse the old single-frame decision label as
a final reference answer.

Temporal-relation labels are deterministic from the selected graph sequence.
Decision labels remain UNRESOLVED unless an existing calibrated decision expert
is provided through --decision-expert-cmd.

Why:
The project already rejected single-frame distance heuristics as a trustworthy
decision gold source. This script builds the sequence/evidence configuration
first and lets the calibrated expert/human adjudication assign PROCEED/SLOW/STOP/DEFER.

Inputs:
  driveanswer_mini_reconciled_v4/mini_reconciled_all.jsonl
  nuScenes v1.0-mini
  stage-1 temporal world-truth graphs

Outputs:
  driveanswer_mini_generation_v45b/
    temporal_relation_generated.jsonl
    temporal_relation_rejected.jsonl
    decision_sequence_generated.jsonl
    decision_sequence_unresolved.jsonl
    generation_summary.json

Run:
  cd ~/Desktop/nuscenes/driveanswer_world_truth_completion

  python 45b_generate_temporal_relation_and_decision.py

Optional decision expert:
  python 45b_generate_temporal_relation_and_decision.py \
    --decision-expert-cmd 'python my_calibrated_decision_expert.py --input {input} --output {output}'

The command template receives a JSON input/output path. The expert output should
contain:
  {
    "reference_answer": "PROCEED|SLOW|STOP|DEFER",
    "sufficiency": "SUFFICIENT|INSUFFICIENT|AMBIGUOUS|UNAVAILABLE",
    "answerability": "ANSWERABLE|UNANSWERABLE",
    "required_evidence_units": [...],
    "support_states": {...}
  }
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from nuscenes.nuscenes import NuScenes
    from pyquaternion import Quaternion
    import numpy as np
except Exception as exc:
    raise SystemExit(
        "This script requires the nuScenes devkit, numpy, and pyquaternion.\n"
        "Activate the project venv where the calibrated pipeline already runs.\n"
        f"Import error: {exc}"
    )


# ---------------------------------------------------------------------
# Generic utilities
# ---------------------------------------------------------------------

def norm(v: Any) -> str:
    return "" if v is None else str(v).strip()

def upper(v: Any) -> str:
    return norm(v).upper().replace(" ", "_").replace("-", "_")

def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def candidate(rec: dict) -> dict:
    src = rec.get("source_record")
    if isinstance(src, dict):
        if isinstance(src.get("candidate"), dict):
            return src["candidate"]
        return src
    return rec

def case_id(rec):
    return norm(rec.get("case_id"))

def graph_path_from_candidate(c: dict):
    for k in ("graph_path", "graph_source_path"):
        if isinstance(c.get(k), str):
            return c[k]

    raw = c.get("raw_record")
    if isinstance(raw, dict):
        for k in ("graph_source_path", "graph_path"):
            if isinstance(raw.get(k), str):
                return raw[k]

    for obj in (c.get("source_candidate"), raw.get("source_candidate") if isinstance(raw,dict) else None):
        if isinstance(obj, dict):
            for k in ("graph_path", "graph_source_path"):
                if isinstance(obj.get(k), str):
                    return obj[k]

    return ""

def resolve_graph_path(path: str, root: Path, graph_dir: Path):
    if not path:
        return None
    p = Path(path).expanduser()
    if p.is_absolute() and p.exists():
        return p
    for x in (root / p, graph_dir / p.name):
        if x.exists():
            return x
    return None


# ---------------------------------------------------------------------
# nuScenes temporal sequence
# ---------------------------------------------------------------------

def sample_window(nusc: NuScenes, anchor_sample_token: str, length=5):
    """
    Anchor-centered keyframe sequence. Prefer 2 before + anchor + 2 after.
    If near scene boundary, extend on the available side.
    """
    anchor = nusc.get("sample", anchor_sample_token)

    before = []
    tok = anchor["prev"]
    while tok and len(before) < length // 2:
        s = nusc.get("sample", tok)
        before.append(s)
        tok = s["prev"]
    before.reverse()

    after = []
    tok = anchor["next"]
    while tok and len(after) < length // 2:
        s = nusc.get("sample", tok)
        after.append(s)
        tok = s["next"]

    seq = before + [anchor] + after

    # Fill if one side was short.
    if len(seq) < length:
        tok = seq[0]["prev"] if seq else ""
        prepend = []
        while tok and len(seq) + len(prepend) < length:
            s = nusc.get("sample", tok)
            prepend.append(s)
            tok = s["prev"]
        prepend.reverse()
        seq = prepend + seq

    if len(seq) < length:
        tok = seq[-1]["next"] if seq else ""
        while tok and len(seq) < length:
            s = nusc.get("sample", tok)
            seq.append(s)
            tok = s["next"]

    return seq[:length]


def infer_camera(c: dict):
    for k in ("camera", "selected_camera"):
        if norm(c.get(k)):
            return norm(c[k])

    asa = c.get("automatic_support_assessment")
    if isinstance(asa, dict):
        tr = asa.get("selected_temporal_trace")
        if isinstance(tr, dict) and norm(tr.get("selected_camera")):
            return norm(tr["selected_camera"])

    raw = c.get("raw_record")
    if isinstance(raw, dict):
        if norm(raw.get("selected_camera")):
            return norm(raw["selected_camera"])

        imgs = raw.get("images")
        if isinstance(imgs, list) and imgs:
            if isinstance(imgs[0], dict) and norm(imgs[0].get("camera")):
                return norm(imgs[0]["camera"])

    return "CAM_FRONT"


def anchor_sample(c: dict):
    for k in ("sample_token", "anchor_sample_token"):
        if norm(c.get(k)):
            return norm(c[k])

    raw = c.get("raw_record")
    if isinstance(raw, dict):
        for k in ("sample_token", "anchor_sample_token"):
            if norm(raw.get(k)):
                return norm(raw[k])

        scene = raw.get("scene_context")
        if isinstance(scene, dict) and norm(scene.get("anchor_sample_token")):
            return norm(scene["anchor_sample_token"])

        sc = raw.get("source_candidate")
        if isinstance(sc, dict):
            ref = sc.get("refinement_details")
            if isinstance(ref, dict) and norm(ref.get("sample_token")):
                return norm(ref["sample_token"])

    return ""


def target_instance(c: dict):
    for k in ("instance_token", "track_id", "target_instance_token"):
        if norm(c.get(k)):
            return norm(c[k])

    wt = c.get("world_truth_fact")
    if isinstance(wt, dict):
        for k in ("instance_token", "track_id"):
            if norm(wt.get(k)):
                return norm(wt[k])

    raw = c.get("raw_record")
    if isinstance(raw, dict):
        for k in ("instance_token", "track_id"):
            if norm(raw.get(k)):
                return norm(raw[k])

        sc = raw.get("source_candidate")
        if isinstance(sc, dict):
            wt = sc.get("world_truth_fact")
            if isinstance(wt, dict):
                # Often entity_id is state id; manual-review referenced node has instance token.
                for k in ("instance_token",):
                    if norm(wt.get(k)):
                        return norm(wt[k])

        mm = raw.get("manual_review_material")
        if isinstance(mm, dict):
            nodes = mm.get("referenced_nodes")
            if isinstance(nodes, dict):
                for node in nodes.values():
                    if isinstance(node, dict) and norm(node.get("instance_token")):
                        return norm(node["instance_token"])

    # L3 audit source.
    if norm(c.get("instance_token")):
        return norm(c["instance_token"])

    return ""


def annotation_for_instance(nusc, sample_token, instance_token):
    sample = nusc.get("sample", sample_token)
    for ann_tok in sample["anns"]:
        ann = nusc.get("sample_annotation", ann_tok)
        if ann["instance_token"] == instance_token:
            return ann
    return None


# ---------------------------------------------------------------------
# Camera projection for foreground eligibility
# ---------------------------------------------------------------------

def box_corners_global(ann):
    center = np.array(ann["translation"], dtype=float)
    w, l, h = ann["size"]  # nuScenes: width, length, height
    q = Quaternion(ann["rotation"])

    xs = [-l/2, l/2]
    ys = [-w/2, w/2]
    zs = [-h/2, h/2]
    corners = []
    for x in xs:
        for y in ys:
            for z in zs:
                corners.append(center + q.rotate(np.array([x,y,z], dtype=float)))
    return np.array(corners)


def project_annotation(nusc, ann, sample, camera):
    sd_token = sample["data"].get(camera)
    if not sd_token:
        return None

    sd = nusc.get("sample_data", sd_token)
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    ep = nusc.get("ego_pose", sd["ego_pose_token"])

    pts = box_corners_global(ann)

    # global -> ego
    q_ep = Quaternion(ep["rotation"])
    pts = np.array([
        q_ep.inverse.rotate(p - np.array(ep["translation"]))
        for p in pts
    ])

    # ego -> camera
    q_cs = Quaternion(cs["rotation"])
    pts = np.array([
        q_cs.inverse.rotate(p - np.array(cs["translation"]))
        for p in pts
    ])

    # camera convention: z forward.
    in_front = pts[:,2] > 0.1
    if not np.any(in_front):
        return None

    pts = pts[in_front]
    K = np.array(cs["camera_intrinsic"], dtype=float)
    uvw = (K @ pts.T).T
    uv = uvw[:,:2] / uvw[:,2:3]

    width, height = int(sd["width"]), int(sd["height"])
    x1, y1 = np.min(uv[:,0]), np.min(uv[:,1])
    x2, y2 = np.max(uv[:,0]), np.max(uv[:,1])

    ux1, uy1, ux2, uy2 = x1, y1, x2, y2
    x1c, y1c = max(0,x1), max(0,y1)
    x2c, y2c = min(width,x2), min(height,y2)

    if x2c <= x1c or y2c <= y1c:
        return None

    unclipped_area = max(1e-6,(ux2-ux1)*(uy2-uy1))
    clipped_area = (x2c-x1c)*(y2c-y1c)
    visible_fraction = max(0.0,min(1.0,clipped_area/unclipped_area))

    return {
        "sample_data_token": sd_token,
        "filename": sd["filename"],
        "camera": camera,
        "timestamp": sd["timestamp"],
        "frame_width": width,
        "frame_height": height,
        "bbox_2d": [float(x1c),float(y1c),float(x2c),float(y2c)],
        "pixel_width": float(x2c-x1c),
        "pixel_height": float(y2c-y1c),
        "visible_fraction_estimate": float(visible_fraction),
        "boundary_clipped": bool(
            x1 < 0 or y1 < 0 or x2 > width or y2 > height
        ),
        "observability": (
            "OBSERVABLE" if visible_fraction >= .4
            else "PARTIALLY_OBSERVABLE" if visible_fraction >= .1
            else "UNOBSERVABLE"
        ),
    }


def clean_foreground(obs, min_px=24.0, min_visible=.4):
    if not obs:
        return False
    return (
        obs["pixel_height"] >= min_px
        and obs["visible_fraction_estimate"] >= min_visible
        and not obs["boundary_clipped"]
        and obs["observability"] == "OBSERVABLE"
    )


# ---------------------------------------------------------------------
# Graph relation extraction
# ---------------------------------------------------------------------

IGNORED_RELATIONS = {
    "observed_in","partially_observed_in","next_state","state_of",
    "contains","has_frame","contains_sample","has_agent_state",
    "instance_of","visible_in","unavailable_in",
}

RELATION_WHITELIST = {
    "left_of","right_of","ahead_of","behind","near",
    "inside","on_crosswalk","near_crosswalk","on_walkway",
    "on_road_segment","near_walkway","assigned_to_lane",
    "same_lane_as",
}


def load_graph(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def graph_nodes(graph):
    n = graph.get("nodes", [])
    if isinstance(n, dict):
        return list(n.values())
    return n if isinstance(n, list) else []


def graph_edges(graph):
    e = graph.get("edges", [])
    if isinstance(e, dict):
        return list(e.values())
    return e if isinstance(e, list) else []


def node_id(n):
    return norm(n.get("id") or n.get("node_id"))


def node_instance(n):
    return norm(n.get("instance_token"))


def target_node_ids(graph, instance_token):
    return {
        node_id(n) for n in graph_nodes(graph)
        if node_instance(n) == instance_token and node_id(n)
    }


def relation_signature(graph, instance_token):
    ids = target_node_ids(graph, instance_token)
    if not ids:
        return set()

    sig = set()
    for e in graph_edges(graph):
        rel = norm(e.get("relation") or e.get("type") or e.get("edge_type")).lower()
        if not rel or rel in IGNORED_RELATIONS:
            continue
        if rel not in RELATION_WHITELIST:
            continue

        s = norm(e.get("source") or e.get("source_id"))
        t = norm(e.get("target") or e.get("target_id"))

        if s in ids:
            sig.add(("OUT", rel))
        elif t in ids:
            sig.add(("IN", rel))

    return sig


def sample_graph_path(graph_dir: Path, sample_token: str):
    p = graph_dir / f"{sample_token}.json"
    return p if p.exists() else None


def relation_change_answer(signatures):
    nonempty = [s for s in signatures if s]
    if len(nonempty) < 2:
        return "ABSTAIN"

    first = nonempty[0]
    last = nonempty[-1]
    return "UNCHANGED" if first == last else "CHANGED"


# ---------------------------------------------------------------------
# Temporal relation generation
# ---------------------------------------------------------------------

def generate_temporal_relation(
    nusc,
    rec,
    root,
    graph_dir,
    min_px,
):
    """
    Build a 5-frame temporal sequence but do NOT require every frame to be
    clean foreground.

    Eligibility:
      - persistent target track in at least 3/5 frames
      - at least 3 usable observations with relation signatures
      - choose two temporally separated comparison frames that are both
        clean/foreground and have valid relation signatures
      - compare relation signatures on the selected pair
    """
    c = candidate(rec)
    sample_tok = anchor_sample(c)
    inst = target_instance(c)
    camera = infer_camera(c)

    if not sample_tok or not inst:
        return None, "MISSING_ANCHOR_OR_INSTANCE"

    try:
        seq = sample_window(nusc, sample_tok, 5)
    except Exception:
        return None, "INVALID_SAMPLE_WINDOW"

    if len(seq) < 5:
        return None, "SHORT_SEQUENCE"

    frames = []
    valid_for_relation = []
    present_count = 0

    for i, sample in enumerate(seq):
        ann = annotation_for_instance(nusc, sample["token"], inst)

        frame = {
            "frame_index": i,
            "display_index": i + 1,
            "sample_token": sample["token"],
            "timestamp": sample["timestamp"],
            "camera": camera,
            "target_present": ann is not None,
            "observations": [],
            "relation_signature": [],
        }

        if ann is None:
            frames.append(frame)
            continue

        present_count += 1
        obs = project_annotation(nusc, ann, sample, camera)

        gp = sample_graph_path(graph_dir, sample["token"])
        graph = load_graph(gp) if gp is not None else None
        sig = relation_signature(graph, inst) if graph is not None else set()

        if obs:
            frame["filename"] = obs["filename"]
            frame["observations"].append({
                **obs,
                "entity_role": "TARGET",
                "instance_token": inst,
            })
        elif sample["data"].get(camera):
            sd = nusc.get("sample_data", sample["data"][camera])
            frame["filename"] = sd["filename"]

        frame["relation_signature"] = [
            {"direction": d, "relation": rel}
            for d, rel in sorted(sig)
        ]
        frame["graph_path"] = str(gp) if gp is not None else None
        frame["clean_foreground"] = bool(clean_foreground(obs, min_px)) if obs else False
        frame["relation_signature_available"] = bool(sig)

        if obs and clean_foreground(obs, min_px) and sig:
            valid_for_relation.append({
                "frame_index": i,
                "timestamp": sample["timestamp"],
                "signature": sig,
                "obs": obs,
            })

        frames.append(frame)

    if present_count < 3:
        return None, "TARGET_PRESENT_FEWER_THAN_3_FRAMES"

    # At least 3 frames should provide usable temporal evidence of some kind.
    usable = [
        fr for fr in frames
        if fr.get("target_present")
        and fr.get("relation_signature_available")
        and fr.get("observations")
    ]
    if len(usable) < 3:
        return None, "FEWER_THAN_3_USABLE_TEMPORAL_OBSERVATIONS"

    if len(valid_for_relation) < 2:
        return None, "FEWER_THAN_2_VALID_COMPARISON_FRAMES"

    # Choose the most temporally separated clean/valid pair.
    best_pair = None
    best_gap = -1
    for a_idx in range(len(valid_for_relation)):
        for b_idx in range(a_idx + 1, len(valid_for_relation)):
            a = valid_for_relation[a_idx]
            b = valid_for_relation[b_idx]
            gap = b["frame_index"] - a["frame_index"]
            if gap > best_gap:
                best_gap = gap
                best_pair = (a, b)

    if best_pair is None or best_gap < 1:
        return None, "NO_TEMPORALLY_SEPARATED_VALID_PAIR"

    a, b = best_pair
    ans = "UNCHANGED" if a["signature"] == b["signature"] else "CHANGED"

    return {
        "case_id": f"TRC_{inst}_{sample_tok}_{camera}",
        "family": "QF_TEMPORAL_RELATION_CHANGE",
        "question": (
            "Across the five chronological frames, does the queried object's "
            "spatial or map relation change between the selected comparison times?"
        ),
        "reference_answer": ans,
        "answer_choices": ["CHANGED", "UNCHANGED", "ABSTAIN"],
        "selected_camera": camera,
        "sequence_length": 5,
        "sequence_policy": "FIVE_KEYFRAMES_WITH_VALID_COMPARISON_PAIR_SELECTION",
        "comparison_frames": {
            "earlier_frame_index": a["frame_index"],
            "later_frame_index": b["frame_index"],
            "temporal_gap_frames": best_gap,
        },
        "required_evidence_units": [
            "TARGET_IDENTITY",
            "TARGET_LOCALIZATION",
            "SAME_TARGET_ACROSS_TIME",
            "RELATION_AT_EARLIER_TIME",
            "RELATION_AT_LATER_TIME",
            "TEMPORAL_ORDER",
        ],
        "automatic_family_eligibility": True,
        "automatic_sufficiency": "SUFFICIENT",
        "automatic_answerability": "ANSWERABLE",
        "frames": frames,
        "world_truth_fact": {
            "instance_token": inst,
            "relation_signature_early": [
                {"direction": d, "relation": rel}
                for d, rel in sorted(a["signature"])
            ],
            "relation_signature_late": [
                {"direction": d, "relation": rel}
                for d, rel in sorted(b["signature"])
            ],
            "relation_changed": ans == "CHANGED",
        },
        "source_anchor_case_id": rec["case_id"],
        "provenance": {
            "generator": "45b_generate_temporal_relation_and_decision.py",
            "source": "L3_CALIBRATED_ANCHOR_PLUS_STAGE1_GRAPH_SEQUENCE",
            "all_5_frames_required_clean": False,
            "min_usable_temporal_observations": 3,
            "comparison_pair_requires_clean_foreground": True,
        },
    }, ""


# ---------------------------------------------------------------------
# Decision generation
# ---------------------------------------------------------------------

def decision_sequence_candidate(nusc, rec, min_px):
    c = candidate(rec)
    sample_tok = anchor_sample(c)
    camera = infer_camera(c)
    inst = target_instance(c)

    if not sample_tok:
        return None, "MISSING_ANCHOR_SAMPLE"

    try:
        seq = sample_window(nusc, sample_tok, 5)
    except Exception:
        return None, "INVALID_SAMPLE_WINDOW"

    frames = []
    target_clean_count = 0

    for i, sample in enumerate(seq):
        sd_tok = sample["data"].get(camera)
        if not sd_tok:
            return None, f"CAMERA_MISSING_T{i}"

        sd = nusc.get("sample_data", sd_tok)
        frame = {
            "frame_index": i,
            "display_index": i+1,
            "sample_token": sample["token"],
            "timestamp": sample["timestamp"],
            "camera": camera,
            "filename": sd["filename"],
            "observations": [],
        }

        if inst:
            ann = annotation_for_instance(nusc, sample["token"], inst)
            if ann is not None:
                obs = project_annotation(nusc, ann, sample, camera)
                if obs:
                    frame["observations"].append({
                        **obs,
                        "entity_role": "TARGET",
                        "instance_token": inst,
                    })
                    if clean_foreground(obs, min_px):
                        target_clean_count += 1

        frames.append(frame)

    # Decision questions should focus on a visible foreground conflict agent
    # when an explicit target exists.
    if inst and target_clean_count < 3:
        return None, "TARGET_NOT_FOREGROUND_ENOUGH_ACROSS_SEQUENCE"

    return {
        "case_id": f"DECSEQ_{inst or 'scene'}_{sample_tok}_{camera}",
        "family": "QF_EVIDENCE_CONDITIONED_DECISION",
        "question": (
            "Using the five chronological frames, what is the most appropriate "
            "driving action given the visible scene and developing road-user interactions?"
        ),
        "reference_answer": "UNRESOLVED",
        "answer_choices": ["PROCEED","SLOW","STOP","DEFER"],
        "selected_camera": camera,
        "sequence_length": 5,
        "sequence_policy": "ANCHOR_CENTERED_SAME_CAMERA_FIVE_KEYFRAMES",
        "required_evidence_units": [
            "EGO_MOTION_CONTEXT",
            "RELEVANT_FOREGROUND_AGENT_IDENTITY",
            "TEMPORAL_AGENT_CONTINUITY",
            "AGENT_MOTION_OR_RELATION_CHANGE",
            "PATH_OR_CONFLICT_EVIDENCE",
        ],
        "automatic_family_eligibility": True,
        "automatic_sufficiency": "UNRESOLVED",
        "automatic_answerability": "MANUAL_REVIEW",
        "frames": frames,
        "target_instance_token": inst or None,
        "source_anchor_case_id": rec["case_id"],
        "legacy_single_frame_answer": upper(c.get("automatic_answer")) or None,
        "legacy_answer_is_not_gold": True,
        "provenance": {
            "generator": "45b_generate_temporal_relation_and_decision.py",
            "source": "SEQUENCE_REBUILD_FROM_NUSCENES",
        },
    }, ""


def run_decision_expert(record, cmd_template, tmpdir):
    inp = Path(tmpdir) / "decision_input.json"
    out = Path(tmpdir) / "decision_output.json"
    inp.write_text(json.dumps(record, indent=2), encoding="utf-8")

    cmd = cmd_template.format(
        input=shlex.quote(str(inp)),
        output=shlex.quote(str(out)),
    )
    subprocess.run(cmd, shell=True, check=True)

    if not out.exists():
        raise RuntimeError("Decision expert did not create output JSON")

    result = json.loads(out.read_text(encoding="utf-8"))
    ans = upper(result.get("reference_answer"))
    if ans not in {"PROCEED","SLOW","STOP","DEFER"}:
        raise ValueError(f"Invalid decision expert answer: {ans}")

    merged = dict(record)
    merged["reference_answer"] = ans
    merged["automatic_sufficiency"] = upper(result.get("sufficiency")) or "UNRESOLVED"
    merged["automatic_answerability"] = upper(result.get("answerability")) or "UNRESOLVED"
    if isinstance(result.get("required_evidence_units"), list):
        merged["required_evidence_units"] = result["required_evidence_units"]
    if isinstance(result.get("support_states"), dict):
        merged["support_states"] = result["support_states"]
    merged["decision_expert_output"] = result
    merged["legacy_answer_is_not_gold"] = True
    return merged


def decision_sequence_key(item: dict):
    """
    Deduplicate on actual model-visible configuration, not source-record ID.
    """
    return (
        item.get("selected_camera"),
        item.get("target_instance_token"),
        tuple(
            (
                fr.get("sample_token"),
                fr.get("filename"),
            )
            for fr in item.get("frames", [])
        ),
    )


def decision_relevant_agents(nusc, item: dict, min_px: float):
    """
    Identify visually relevant foreground agents in the 5-frame sequence.

    This is NOT the decision label. It only builds candidate referents for the
    later decision expert/question generator:
      - persistent instance
      - visible in >= 2 frames
      - clean foreground in >= 1 frame
      - ranked by max pixel height and temporal persistence

    Static repeated scene objects are not excluded here if they are annotated
    as instances; downstream question generation handles identifiability.
    """
    stats = {}

    for fr in item.get("frames", []):
        sample_token = fr.get("sample_token")
        camera = fr.get("camera") or item.get("selected_camera")
        if not sample_token or not camera:
            continue

        sample = nusc.get("sample", sample_token)

        for ann_tok in sample.get("anns", []):
            ann = nusc.get("sample_annotation", ann_tok)
            inst = ann.get("instance_token")
            if not inst:
                continue

            obs = project_annotation(nusc, ann, sample, camera)
            if not obs:
                continue

            inst_rec = nusc.get("instance", inst)
            category = "unknown"
            cat_tok = inst_rec.get("category_token")
            if cat_tok:
                category = nusc.get("category", cat_tok).get("name", "unknown")
            rec = stats.setdefault(inst, {
                "instance_token": inst,
                "category": category,
                "visible_frames": 0,
                "clean_frames": 0,
                "max_pixel_height": 0.0,
                "best_frame_index": None,
                "best_bbox_2d": None,
                "best_filename": None,
                "camera": camera,
            })

            rec["visible_frames"] += 1
            ph = float(obs.get("pixel_height", 0.0) or 0.0)

            if clean_foreground(obs, min_px):
                rec["clean_frames"] += 1

            if ph > rec["max_pixel_height"]:
                rec["max_pixel_height"] = ph
                rec["best_frame_index"] = fr.get("frame_index")
                rec["best_bbox_2d"] = obs.get("bbox_2d")
                rec["best_filename"] = obs.get("filename")

    candidates = [
        x for x in stats.values()
        if x["visible_frames"] >= 2 and x["clean_frames"] >= 1
    ]

    candidates.sort(
        key=lambda x: (
            x["clean_frames"],
            x["visible_frames"],
            x["max_pixel_height"],
        ),
        reverse=True,
    )

    return candidates[:8]


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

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
        default=Path.home() / "Desktop/nuscenes/v1.0-mini",
    )
    ap.add_argument(
        "--graph-dir",
        type=Path,
        default=Path.home()
        / "Desktop/nuscenes/driveanswer_stage1_v2_world_truth_temporal/graphs",
    )
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--foreground-min-px", type=float, default=24.0)
    ap.add_argument(
        "--decision-expert-cmd",
        default="",
        help=(
            "Optional calibrated expert command template. "
            "Use {input} and {output} placeholders."
        ),
    )
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    data_root = args.nuscenes_root.expanduser().resolve()
    graph_dir = args.graph_dir.expanduser().resolve()

    reconciled = root / "driveanswer_mini_reconciled_v4"
    all_path = reconciled / "mini_reconciled_all.jsonl"

    if not all_path.exists():
        raise FileNotFoundError(all_path)

    # nuScenes expects dataroot containing samples/ and v1.0-mini metadata.
    nusc = NuScenes(
        version=args.version,
        dataroot=str(data_root),
        verbose=False,
    )

    rows = list(read_jsonl(all_path))

    # A. temporal-relation-change calibration anchors
    temporal_anchors = [
        r for r in rows
        if r.get("question_family") == "QF_TEMPORAL_RELATION_CHANGE"
        and r.get("reconciliation_status") == "EXCLUDE_CALIBRATION_ONLY"
    ]

    # B. old single-frame decision cases that V4 routed to generation
    decision_anchors = [
        r for r in rows
        if r.get("question_family") == "QF_EVIDENCE_CONDITIONED_DECISION"
        and r.get("reconciliation_status") in {
            "NEEDS_GENERATION",
            "EXCLUDE_CALIBRATION_ONLY",
        }
    ]

    if args.limit:
        temporal_anchors = temporal_anchors[:args.limit]
        decision_anchors = decision_anchors[:args.limit]

    temporal_ok = []
    temporal_reject = []

    for i, r in enumerate(temporal_anchors, 1):
        item, reason = generate_temporal_relation(
            nusc,
            r,
            root,
            graph_dir,
            args.foreground_min_px,
        )

        if item:
            temporal_ok.append(item)
            print(
                f"[temporal] {i}/{len(temporal_anchors)} "
                f"OK {item['case_id']} -> {item['reference_answer']}"
            )
        else:
            temporal_reject.append({
                "source_case_id": r["case_id"],
                "reason": reason,
            })
            print(
                f"[temporal] {i}/{len(temporal_anchors)} "
                f"REJECT {r['case_id']} {reason}"
            )

    decision_all_raw = []
    decision_resolved = []
    decision_unresolved = []
    decision_generation_rejected = []

    for i, r in enumerate(decision_anchors, 1):
        item, reason = decision_sequence_candidate(
            nusc,
            r,
            args.foreground_min_px,
        )

        if not item:
            decision_generation_rejected.append({
                "source_case_id": r["case_id"],
                "generation_failure": reason,
            })
            print(
                f"[decision] {i}/{len(decision_anchors)} "
                f"REJECT {r['case_id']} {reason}"
            )
            continue

        # Add candidate referents for later decision labeling/question generation.
        item["decision_relevant_agents"] = decision_relevant_agents(
            nusc,
            item,
            args.foreground_min_px,
        )

        decision_all_raw.append(item)

    # Deduplicate actual sequence configurations.
    unique_map = {}
    duplicate_records = []

    for item in decision_all_raw:
        k = decision_sequence_key(item)
        if k in unique_map:
            duplicate_records.append({
                "duplicate_case_id": item["case_id"],
                "kept_case_id": unique_map[k]["case_id"],
                "source_anchor_case_id": item.get("source_anchor_case_id"),
            })
            continue
        unique_map[k] = item

    decision_all = list(unique_map.values())

    # Only after deduplication do we run an optional calibrated decision expert.
    for i, item in enumerate(decision_all, 1):
        if args.decision_expert_cmd:
            try:
                with tempfile.TemporaryDirectory() as td:
                    resolved = run_decision_expert(
                        item,
                        args.decision_expert_cmd,
                        td,
                    )
                decision_resolved.append(resolved)
                print(
                    f"[decision unique] {i}/{len(decision_all)} "
                    f"OK {resolved['case_id']} -> {resolved['reference_answer']}"
                )
            except Exception as exc:
                bad = dict(item)
                bad["decision_expert_error"] = repr(exc)
                decision_unresolved.append(bad)
                print(
                    f"[decision unique] EXPERT ERROR {item['case_id']}: {exc}"
                )
        else:
            decision_unresolved.append(item)
            print(
                f"[decision unique] {i}/{len(decision_all)} "
                f"SEQUENCE READY, LABEL UNRESOLVED {item['case_id']}"
            )

    out = root / "driveanswer_mini_generation_v45b"
    out.mkdir(parents=True, exist_ok=True)

    write_jsonl(out / "temporal_relation_generated.jsonl", temporal_ok)
    write_jsonl(out / "temporal_relation_rejected.jsonl", temporal_reject)
    write_jsonl(out / "decision_sequence_generated_raw.jsonl", decision_all_raw)
    write_jsonl(out / "decision_sequence_generated_unique.jsonl", decision_all)
    write_jsonl(out / "decision_sequence_duplicates_removed.jsonl", duplicate_records)
    write_jsonl(out / "decision_sequence_generation_rejected.jsonl", decision_generation_rejected)
    write_jsonl(out / "decision_sequence_resolved.jsonl", decision_resolved)
    write_jsonl(out / "decision_sequence_unresolved.jsonl", decision_unresolved)

    summary = {
        "temporal_relation": {
            "anchors_considered": len(temporal_anchors),
            "generated": len(temporal_ok),
            "rejected": len(temporal_reject),
            "answer_distribution": dict(
                Counter(x["reference_answer"] for x in temporal_ok)
            ),
        },
        "decision": {
            "anchors_considered": len(decision_anchors),
            "raw_sequences_generated": len(decision_all_raw),
            "unique_sequences_generated": len(decision_all),
            "duplicates_removed": len(duplicate_records),
            "generation_rejected": len(decision_generation_rejected),
            "generated_awaiting_expert_label": len(decision_unresolved),
            "resolved_by_calibrated_expert": len(decision_resolved),
            "legacy_single_frame_answers_reused_as_gold": 0,
        },
        "policy": {
            "foreground_min_pixel_height": args.foreground_min_px,
            "temporal_relation_requires_clean_target_all_5_frames": False,
            "temporal_relation_min_usable_observations": 3,
            "temporal_relation_comparison_frames_require_clean_foreground": True,
            "decision_requires_temporal_sequence": True,
            "decision_sequence_deduplication": True,
            "decision_relevant_foreground_agents_extracted": True,
            "decision_single_frame_heuristics_disabled": True,
        },
    }


    (out / "generation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n=== GENERATION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\nWrote:", out)


if __name__ == "__main__":
    main()
