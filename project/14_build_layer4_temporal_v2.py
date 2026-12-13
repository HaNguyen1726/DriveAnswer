#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

MIN_TIMESTEPS = 5
PRIMARY_PER_FAMILY = 2
BACKUP_PER_FAMILY = 1

FAMILIES = [
    "QF_SPATIAL_RELATION",
    "QF_MAP_RELATION",
    "QF_RELATIVE_MOTION",
    "QF_TEMPORAL_RELATION_PERSISTENCE",
    "QF_TEMPORAL_RELATION_TRANSITION",
    "QF_CROSS_VIEW_RECOVERY",
]

TEMPORAL_OLD_FAMILIES = {
    "QF_MOTION_STATE",
    "QF_TEMPORAL_RELATION_CHANGE",
}


def load_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def first_present(mapping, keys, default=None):
    if not isinstance(mapping, dict):
        return default
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return value
    return default


def node_id(node):
    return first_present(node, ["id", "node_id", "token"])


def node_type(node):
    return first_present(node, ["node_type", "type"])


def edge_relation(edge):
    return first_present(edge, ["relation", "edge_type", "type", "label"])


def edge_source(edge):
    return first_present(edge, ["source", "src", "from"])


def edge_target(edge):
    return first_present(edge, ["target", "dst", "to"])


def parse_filename_timestamp(filename):
    if not filename:
        return None
    match = re.search(r"(\d{12,})\D*$", str(filename))
    return int(match.group(1)) if match else None


def observation_quality(obs):
    score = 0.0
    if obs.get("relation") == "observed_in":
        score += 10.0
    else:
        score += 5.0
    ph = obs.get("pixel_height")
    if isinstance(ph, (int, float)):
        score += min(float(ph) / 20.0, 5.0)
    vf = obs.get("visible_fraction_estimate")
    if isinstance(vf, (int, float)):
        score += 3.0 * float(vf)
    if not obs.get("boundary_clipped"):
        score += 1.0
    return score


def semantic_group(category):
    category = str(category or "")
    if category == "vehicle.bicycle":
        return "CYCLIST"
    if category == "vehicle.motorcycle":
        return "MOTORCYCLIST"
    if category.startswith("vehicle."):
        return "MOTOR_VEHICLE"
    if category.startswith("human.pedestrian"):
        return "PEDESTRIAN"
    return "OTHER"


def build_graph_index(graph_dir):
    result = {}
    for path in sorted(Path(graph_dir).glob("*.json")):
        graph = load_json(path)
        gid = str(graph.get("graph_id") or graph.get("id") or path.stem)
        result[gid] = path
    return result


def build_indexes(graph):
    nodes = {}
    states = {}
    tracks = {}
    frames = {}
    states_by_track = defaultdict(list)
    track_by_token = {}
    obs_by_state = defaultdict(list)

    for node in graph.get("nodes", []):
        ident = node_id(node)
        if ident is None:
            continue
        ident = str(ident)
        nodes[ident] = node
        ntype = node_type(node)
        if ntype == "AgentState":
            states[ident] = node
        elif ntype == "AgentTrack":
            tracks[ident] = node
            for key in ["token", "instance_token", "track_id", "track_token"]:
                if node.get(key) is not None:
                    track_by_token[str(node.get(key))] = ident
        elif ntype == "CameraFrame":
            frames[ident] = node

    for edge in graph.get("edges", []):
        rel = edge_relation(edge)
        src = edge_source(edge)
        dst = edge_target(edge)
        src = str(src) if src is not None else None
        dst = str(dst) if dst is not None else None
        if rel == "state_of" and src in states and dst in tracks:
            states_by_track[dst].append(src)
        elif rel in {"observed_in", "partially_observed_in"} and src in states:
            frame = frames.get(dst)
            if not frame:
                continue
            obs_by_state[src].append({
                "state_id": src,
                "state_sample_token": states[src].get("sample_token"),
                "state_timestamp": states[src].get("timestamp"),
                "instance_token": states[src].get("instance_token"),
                "category": states[src].get("category"),
                "ego_distance_m": (states[src].get("ego_relative") or {}).get("distance_m"),
                "relation": rel,
                "edge_id": edge.get("id"),
                "frame_id": dst,
                "frame_sample_token": frame.get("sample_token"),
                "camera": frame.get("camera"),
                "filename": frame.get("filename"),
                "timestamp": frame.get("timestamp") or parse_filename_timestamp(frame.get("filename")),
                "bbox_2d": edge.get("bbox_2d"),
                "bbox_2d_unclipped": edge.get("bbox_2d_unclipped"),
                "pixel_width": edge.get("pixel_width"),
                "pixel_height": edge.get("pixel_height"),
                "visible_fraction_estimate": edge.get("visible_fraction_estimate"),
                "boundary_clipped": edge.get("boundary_clipped"),
                "clipped_sides": edge.get("clipped_sides"),
                "observability": edge.get("observability"),
                "support_mechanism": edge.get("support_mechanism"),
            })

    # Fallback from instance tokens when state_of edges are absent/incomplete.
    for state_id, state in states.items():
        token = state.get("instance_token")
        if token is None:
            continue
        track_id = track_by_token.get(str(token))
        if track_id and state_id not in states_by_track[track_id]:
            states_by_track[track_id].append(state_id)

    # Establish one chronological index per track.
    state_position = {}
    for track_id, state_ids in states_by_track.items():
        unique = list(dict.fromkeys(state_ids))
        unique.sort(key=lambda sid: (
            states[sid].get("timestamp") is None,
            states[sid].get("timestamp") or 0,
            str(states[sid].get("sample_token")),
            sid,
        ))
        states_by_track[track_id] = unique
        for pos, sid in enumerate(unique):
            state_position[(track_id, sid)] = pos

    return {
        "nodes": nodes,
        "states": states,
        "tracks": tracks,
        "frames": frames,
        "states_by_track": states_by_track,
        "track_by_token": track_by_token,
        "obs_by_state": obs_by_state,
        "state_position": state_position,
    }


def resolve_track_id(value, indexes):
    if value is None:
        return None
    value = str(value)
    if value in indexes["tracks"]:
        return value
    if value.startswith("track:") and value in indexes["tracks"]:
        return value
    stripped = value.split("track:", 1)[1] if value.startswith("track:") else value
    return indexes["track_by_token"].get(value) or indexes["track_by_token"].get(stripped)


def best_obs_for_state_camera(state_id, camera, indexes):
    candidates = [o for o in indexes["obs_by_state"].get(state_id, []) if o.get("camera") == camera]
    return max(candidates, key=observation_quality) if candidates else None


def split_consecutive(entries, positions):
    if not entries:
        return []
    runs = [[entries[0]]]
    for prev, cur in zip(entries, entries[1:]):
        if positions(cur) == positions(prev) + 1:
            runs[-1].append(cur)
        else:
            runs.append([cur])
    return runs


def select_motion_run(track_id, indexes):
    state_ids = indexes["states_by_track"].get(track_id, [])
    by_camera = defaultdict(list)
    for sid in state_ids:
        for obs in indexes["obs_by_state"].get(sid, []):
            if obs.get("camera") and obs.get("filename"):
                by_camera[obs["camera"]].append(sid)

    candidates = []
    pos = lambda sid: indexes["state_position"][(track_id, sid)]
    for camera, sids in by_camera.items():
        ordered = sorted(set(sids), key=pos)
        for run_ids in split_consecutive(ordered, pos):
            if len(run_ids) < MIN_TIMESTEPS:
                continue
            obs = [best_obs_for_state_camera(sid, camera, indexes) for sid in run_ids]
            if any(o is None for o in obs):
                continue
            candidates.append((
                len(obs),
                sum(observation_quality(o) for o in obs) / len(obs),
                sum((o.get("pixel_height") or 0) for o in obs) / len(obs),
                camera,
                obs,
            ))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
    _, _, _, camera, obs = candidates[0]
    return camera, obs


def select_pair_run(track_a, track_b, indexes, sample_t0=None, sample_t1=None):
    states_a = indexes["states_by_track"].get(track_a, [])
    states_b = indexes["states_by_track"].get(track_b, [])
    by_sample_a = {str(indexes["states"][sid].get("sample_token")): sid for sid in states_a}
    by_sample_b = {str(indexes["states"][sid].get("sample_token")): sid for sid in states_b}
    common_samples = set(by_sample_a) & set(by_sample_b)
    if sample_t0 is not None and str(sample_t0) not in common_samples:
        return None
    if sample_t1 is not None and str(sample_t1) not in common_samples:
        return None

    cameras = set()
    for sample in common_samples:
        sa, sb = by_sample_a[sample], by_sample_b[sample]
        ca = {o.get("camera") for o in indexes["obs_by_state"].get(sa, []) if o.get("camera")}
        cb = {o.get("camera") for o in indexes["obs_by_state"].get(sb, []) if o.get("camera")}
        cameras.update(ca & cb)

    candidates = []
    pos_a = indexes["state_position"]
    pos_b = indexes["state_position"]
    for camera in cameras:
        entries = []
        for sample in common_samples:
            sa, sb = by_sample_a[sample], by_sample_b[sample]
            oa = best_obs_for_state_camera(sa, camera, indexes)
            ob = best_obs_for_state_camera(sb, camera, indexes)
            if oa and ob:
                entries.append((sa, sb, sample, oa, ob))
        entries.sort(key=lambda e: pos_a[(track_a, e[0])])

        runs = []
        if entries:
            runs = [[entries[0]]]
            for prev, cur in zip(entries, entries[1:]):
                consecutive = (
                    pos_a[(track_a, cur[0])] == pos_a[(track_a, prev[0])] + 1
                    and pos_b[(track_b, cur[1])] == pos_b[(track_b, prev[1])] + 1
                )
                if consecutive:
                    runs[-1].append(cur)
                else:
                    runs.append([cur])

        for run in runs:
            samples = {e[2] for e in run}
            if len(run) < MIN_TIMESTEPS:
                continue
            if sample_t0 is not None and str(sample_t0) not in samples:
                continue
            if sample_t1 is not None and str(sample_t1) not in samples:
                continue
            quality = sum(observation_quality(e[3]) + observation_quality(e[4]) for e in run) / (2 * len(run))
            mean_height = sum((e[3].get("pixel_height") or 0) + (e[4].get("pixel_height") or 0) for e in run) / (2 * len(run))
            candidates.append((len(run), quality, mean_height, camera, run))

    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
    _, _, _, camera, run = candidates[0]
    return camera, run


def classify_relative_motion(observations):
    distances = [o.get("ego_distance_m") for o in observations]
    distances = [float(d) for d in distances if isinstance(d, (int, float))]
    if len(distances) < 2:
        return None, None
    delta = distances[-1] - distances[0]
    threshold = max(1.0, 0.05 * max(distances[0], 1.0))
    if delta > threshold:
        label = "RELATIVE_DISTANCE_INCREASING"
    elif delta < -threshold:
        label = "RELATIVE_DISTANCE_DECREASING"
    else:
        label = "RELATIVE_DISTANCE_STABLE"
    return label, {
        "distance_start_m": distances[0],
        "distance_end_m": distances[-1],
        "distance_change_m": delta,
        "classification_threshold_m": threshold,
    }


def selected_motion_payload(camera, obs):
    return {
        "evidence_configuration": "SAME_CAMERA_TEMPORAL_SEQUENCE",
        "selected_camera": camera,
        "consecutive_timesteps_available": len(obs),
        "selected_state_ids": [o["state_id"] for o in obs],
        "selected_sample_tokens": [o.get("state_sample_token") for o in obs],
        "selected_frame_ids": [o.get("frame_id") for o in obs],
        "selected_timestamps": [o.get("timestamp") for o in obs],
        "observation_records": obs,
        "image_filenames": [o.get("filename") for o in obs],
    }


def selected_pair_payload(camera, run):
    records = []
    for index, (sa, sb, sample, oa, ob) in enumerate(run):
        a = dict(oa)
        b = dict(ob)
        a["entity_role"] = "ENDPOINT_A"
        b["entity_role"] = "ENDPOINT_B"
        a["timestep_index"] = index
        b["timestep_index"] = index
        records.extend([a, b])
    return {
        "evidence_configuration": "SAME_CAMERA_JOINT_TEMPORAL_SEQUENCE",
        "selected_camera": camera,
        "consecutive_timesteps_available": len(run),
        "selected_state_ids_a": [e[0] for e in run],
        "selected_state_ids_b": [e[1] for e in run],
        "selected_sample_tokens": [e[2] for e in run],
        "selected_frame_ids": [e[3].get("frame_id") for e in run],
        "selected_timestamps": [e[3].get("timestamp") for e in run],
        "observation_records": records,
        "image_filenames": [e[3].get("filename") for e in run],
    }


def normalize_relation_set(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value.upper()]
    return sorted({str(v).upper() for v in value if v is not None})


def persistence_label(relations):
    relations = normalize_relation_set(relations)
    return "PERSISTS_" + "_AND_".join(relations) if relations else None


def candidate_label(record):
    if record.get("question_family") == "QF_CROSS_VIEW_RECOVERY":
        return "RECOVERABLE"
    fact = record.get("world_truth_fact", {})
    return (
        fact.get("relation")
        or fact.get("relative_motion_label")
        or fact.get("temporal_relation_label")
        or fact.get("temporal_change_type")
        or fact.get("motion_state")
        or "UNLABELED"
    )


def candidate_semantic_signature(record):
    d = record.get("difficulty_attributes", {})
    a, b = d.get("endpoint_a_group"), d.get("endpoint_b_group")
    if a or b:
        return f"{a}->{b}"
    return d.get("semantic_group") or d.get("entity_group") or d.get("category") or "UNKNOWN"


def score_candidate(record):
    family = record["question_family"]
    label = candidate_label(record)
    score = 5.0
    reasons = []
    if family in {"QF_RELATIVE_MOTION", "QF_TEMPORAL_RELATION_PERSISTENCE", "QF_TEMPORAL_RELATION_TRANSITION"}:
        run = record.get("selected_temporal_evidence", {})
        n = run.get("consecutive_timesteps_available", 0)
        score += min(n, 12)
        reasons.append(f"same-camera run of {n} timesteps")
        if run.get("selected_camera") == "CAM_FRONT":
            score += 1
        if family == "QF_TEMPORAL_RELATION_TRANSITION":
            score += 3
        if family == "QF_TEMPORAL_RELATION_PERSISTENCE" and "NEAR" in label:
            score += 2
    if "PEDESTRIAN" in candidate_semantic_signature(record):
        score += 2
        reasons.append("pedestrian-relevant")
    return score, reasons


def make_question(record):
    family = record["question_family"]
    label = candidate_label(record)
    if family == "QF_RELATIVE_MOTION":
        return "Based on this sequence, how does the distance between the ego vehicle and the highlighted road user change?"
    if family == "QF_TEMPORAL_RELATION_PERSISTENCE":
        return "Which spatial relation between the two highlighted road users remains true throughout the sequence?"
    if family == "QF_TEMPORAL_RELATION_TRANSITION":
        return "How does the spatial relation between the two highlighted road users change across the sequence?"
    if family == "QF_SPATIAL_RELATION":
        return "What is the spatial relation between the two grounded road users?"
    if family == "QF_MAP_RELATION":
        return "What is the relation between the grounded road user and the referenced map element?"
    if family == "QF_CROSS_VIEW_RECOVERY":
        anchor = record.get("difficulty_attributes", {}).get("anchor_camera", "anchor camera")
        return f"Can the grounded road user be recovered from synchronized alternative views when it is unavailable in {anchor}?"
    return f"Determine the correct label: {label}."


def evidence_units(family):
    templates = {
        "QF_RELATIVE_MOTION": [
            "Ground the same road user in every selected frame.",
            "Verify that all selected frames come from one camera and are chronologically consecutive.",
            "Establish whether ego-to-target distance increases, decreases, or remains approximately stable.",
        ],
        "QF_TEMPORAL_RELATION_PERSISTENCE": [
            "Ground both road users in every selected frame.",
            "Verify that all selected frames come from one camera and are chronologically consecutive.",
            "Establish that the stated spatial relation remains true throughout the sequence.",
        ],
        "QF_TEMPORAL_RELATION_TRANSITION": [
            "Ground both road users in every selected frame.",
            "Verify that all selected frames come from one camera and are chronologically consecutive.",
            "Establish the relation before and after the transition.",
        ],
        "QF_SPATIAL_RELATION": ["Ground both road users.", "Establish their relative spatial arrangement."],
        "QF_MAP_RELATION": ["Ground the road user.", "Locate the map element.", "Establish the entity-to-map relation."],
        "QF_CROSS_VIEW_RECOVERY": ["Confirm the target is unsupported in the anchor camera.", "Ground the same target in a synchronized supporting camera."],
    }
    return [
        {"evidence_unit_id": f"REU_{i:02d}", "description": text, "mandatory": True, "support_state": None, "annotator_verified": False}
        for i, text in enumerate(templates.get(family, []), 1)
    ]


def choose_diverse(records, rng):
    records = list(records)
    rng.shuffle(records)
    primary, backup = [], []
    used_graphs, used_labels, used_semantics = set(), set(), set()
    while records and len(primary) < PRIMARY_PER_FAMILY:
        ranked = []
        for r in records:
            score = r["_quality_score"]
            if r.get("graph_id") not in used_graphs:
                score += 4
            if candidate_label(r) not in used_labels:
                score += 3
            if candidate_semantic_signature(r) not in used_semantics:
                score += 2
            ranked.append((score, rng.random(), r))
        ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
        chosen = ranked[0][2]
        records.remove(chosen)
        primary.append(chosen)
        used_graphs.add(chosen.get("graph_id"))
        used_labels.add(candidate_label(chosen))
        used_semantics.add(candidate_semantic_signature(chosen))
    records.sort(key=lambda r: r["_quality_score"], reverse=True)
    backup = records[:BACKUP_PER_FAMILY]
    return primary, backup


def build_case(case_id, role, record, graph_path, graph):
    selected = record.get("selected_temporal_evidence")
    material = {
        "image_filenames": selected.get("image_filenames", []) if selected else [],
        "camera_names": [selected.get("selected_camera")] if selected else [],
        "image_count": len(selected.get("image_filenames", [])) if selected else 0,
        "temporal_trace": selected,
        "review_instructions": [
            "Review only the selected same-camera sequence.",
            "Confirm chronological ordering and persistent identity grounding.",
            "Confirm that the reference label is supported by the sequence.",
            "Mark the case ambiguous if any mandatory evidence is missing.",
        ] if selected else ["Review the listed evidence and verify the reference answer."],
    }
    return {
        "development_case_id": case_id,
        "selection_role": role,
        "annotation_status": "UNANNOTATED",
        "question_family": record["question_family"],
        "provisional_target_label": candidate_label(record),
        "selection_quality": {
            "score": record["_quality_score"],
            "reasons": record["_quality_reasons"],
            "semantic_signature": candidate_semantic_signature(record),
        },
        "source_candidate": {k: v for k, v in record.items() if not k.startswith("_")},
        "scene_context": {
            "graph_id": record.get("graph_id"),
            "graph_path": str(graph_path),
            "scene_token": graph.get("scene_token"),
            "scene_name": graph.get("scene_name"),
            "location": graph.get("location"),
            "anchor_sample_token": graph.get("anchor_sample_token"),
        },
        "manual_review_material": material,
        "layer4_annotation": {
            "question_text": make_question(record),
            "question_text_verified": False,
            "grounded_entity_ids": [],
            "grounded_relation_ids": [],
            "reference_answer": candidate_label(record),
            "reference_answer_verified": False,
            "required_evidence_units": evidence_units(record["question_family"]),
            "observation_configurations": [selected] if selected else [],
            "sufficiency_label": None,
            "answer_or_abstain_target": None,
            "ambiguity_notes": None,
            "annotator_notes": None,
        },
        "verification": {
            "primary_annotator": None,
            "secondary_verifier": None,
            "adjudication_required": None,
            "adjudication_notes": None,
            "final_status": "PENDING",
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refined-candidates", default="driveanswer_question_family_eligibility/refined_five_family_candidates.jsonl")
    parser.add_argument("--raw-temporal-file", default="driveanswer_world_truth_output/temporal_relation_changes.jsonl")
    parser.add_argument("--graph-dir", default="../driveanswer_stage1_v2_world_truth_temporal/graphs")
    parser.add_argument("--output-dir", default="driveanswer_layer4_development_set_v2")
    parser.add_argument("--existing-development-dir", default="driveanswer_layer4_development_set")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    graph_index = build_graph_index(args.graph_dir)
    graph_cache = {}
    index_cache = {}
    def bundle(graph_id):
        if graph_id not in graph_cache:
            path = graph_index.get(str(graph_id))
            if not path:
                return None, None, None
            graph_cache[graph_id] = load_json(path)
            index_cache[graph_id] = build_indexes(graph_cache[graph_id])
        return graph_index[str(graph_id)], graph_cache[graph_id], index_cache[graph_id]

    output = []
    audit = Counter()

    # Preserve non-temporal refined candidates.
    for record in load_jsonl(args.refined_candidates):
        family = record.get("question_family")
        if family not in TEMPORAL_OLD_FAMILIES:
            output.append(record)
            continue
        gid = str(record.get("graph_id"))
        _, graph, indexes = bundle(gid)
        if not graph:
            audit[f"{family}:GRAPH_NOT_FOUND"] += 1
            continue

        if family == "QF_MOTION_STATE":
            track_id = resolve_track_id((record.get("candidate_ids") or {}).get("track_node_id"), indexes)
            if not track_id:
                audit["QF_RELATIVE_MOTION:TRACK_NOT_FOUND"] += 1
                continue
            selected = select_motion_run(track_id, indexes)
            if not selected:
                audit["QF_RELATIVE_MOTION:NO_QUALIFYING_SAME_CAMERA_RUN"] += 1
                continue
            camera, obs = selected
            label, metrics = classify_relative_motion(obs)
            if not label:
                audit["QF_RELATIVE_MOTION:MISSING_EGO_DISTANCE"] += 1
                continue
            new = dict(record)
            new["question_family"] = "QF_RELATIVE_MOTION"
            new["candidate_key"] = f"{track_id}:{label}:{camera}:{obs[0]['state_id']}:{obs[-1]['state_id']}"
            new["candidate_ids"] = {**(record.get("candidate_ids") or {}), "track_node_id": track_id}
            new["world_truth_fact"] = {
                "relative_motion_label": label,
                "track_node_id": track_id,
                **metrics,
            }
            new["selected_temporal_evidence"] = selected_motion_payload(camera, obs)
            new["eligibility_reason"] = "same target visible for at least five consecutive timesteps in one camera"
            output.append(new)
            audit["QF_RELATIVE_MOTION:ACCEPTED"] += 1

        elif family == "QF_TEMPORAL_RELATION_CHANGE":
            ids = record.get("candidate_ids") or {}
            ta = resolve_track_id(ids.get("endpoint_a_track_id"), indexes)
            tb = resolve_track_id(ids.get("endpoint_b_track_id"), indexes)
            if not ta or not tb:
                audit["QF_TEMPORAL_RELATION_TRANSITION:TRACK_NOT_FOUND"] += 1
                continue
            selected = select_pair_run(ta, tb, indexes, ids.get("sample_t0"), ids.get("sample_t1"))
            if not selected:
                audit["QF_TEMPORAL_RELATION_TRANSITION:NO_QUALIFYING_SAME_CAMERA_RUN"] += 1
                continue
            camera, run = selected
            new = dict(record)
            new["question_family"] = "QF_TEMPORAL_RELATION_TRANSITION"
            fact = dict(record.get("world_truth_fact") or {})
            fact["temporal_relation_label"] = fact.get("temporal_change_type")
            new["world_truth_fact"] = fact
            new["selected_temporal_evidence"] = selected_pair_payload(camera, run)
            new["eligibility_reason"] = "both targets jointly visible for at least five consecutive timesteps in one camera"
            output.append(new)
            audit["QF_TEMPORAL_RELATION_TRANSITION:ACCEPTED"] += 1

    # Add persistence candidates directly from raw unchanged rows.
    seen_persistence = set()
    for row in load_jsonl(args.raw_temporal_file):
        rel0 = normalize_relation_set(row.get("relation_t0"))
        rel1 = normalize_relation_set(row.get("relation_t1"))
        if not rel0 or rel0 != rel1:
            continue
        gid = str(row.get("graph_id"))
        _, graph, indexes = bundle(gid)
        if not graph:
            audit["QF_TEMPORAL_RELATION_PERSISTENCE:GRAPH_NOT_FOUND"] += 1
            continue
        ta = resolve_track_id(row.get("subject_track_id"), indexes)
        tb = resolve_track_id(row.get("object_track_id"), indexes)
        if not ta or not tb:
            audit["QF_TEMPORAL_RELATION_PERSISTENCE:TRACK_NOT_FOUND"] += 1
            continue
        selected = select_pair_run(ta, tb, indexes, row.get("sample_t0"), row.get("sample_t1"))
        if not selected:
            audit["QF_TEMPORAL_RELATION_PERSISTENCE:NO_QUALIFYING_SAME_CAMERA_RUN"] += 1
            continue
        camera, run = selected
        label = persistence_label(rel0)
        key = (gid, ta, tb, tuple(rel0), run[0][2], run[-1][2], camera)
        if key in seen_persistence:
            continue
        seen_persistence.add(key)
        track_a = indexes["tracks"][ta]
        track_b = indexes["tracks"][tb]
        record = {
            "graph_id": gid,
            "question_family": "QF_TEMPORAL_RELATION_PERSISTENCE",
            "eligible": True,
            "candidate_key": ":".join(map(str, key)),
            "candidate_ids": {
                "endpoint_a_track_id": ta,
                "endpoint_b_track_id": tb,
                "sample_t0": row.get("sample_t0"),
                "sample_t1": row.get("sample_t1"),
            },
            "world_truth_fact": {
                "temporal_relation_label": label,
                "persistent_relations": rel0,
                "relation_t0": rel0,
                "relation_t1": rel1,
            },
            "eligibility_reason": "unchanged nonempty relation set with both targets jointly visible for at least five consecutive timesteps in one camera",
            "evidence_route": "TEMPORAL_SAME_CAMERA",
            "difficulty_attributes": {
                "endpoint_a_group": semantic_group(track_a.get("category")),
                "endpoint_b_group": semantic_group(track_b.get("category")),
                "distance_t0_m": row.get("distance_t0_m"),
                "distance_t1_m": row.get("distance_t1_m"),
                "distance_change_m": row.get("distance_change_m"),
            },
            "selected_temporal_evidence": selected_pair_payload(camera, run),
            "review_required": False,
        }
        output.append(record)
        audit["QF_TEMPORAL_RELATION_PERSISTENCE:ACCEPTED"] += 1

    # Score new temporal candidates. Existing QC material for the three
    # non-temporal families is preserved from the current final set.
    temporal_families = [
        "QF_RELATIVE_MOTION",
        "QF_TEMPORAL_RELATION_PERSISTENCE",
        "QF_TEMPORAL_RELATION_TRANSITION",
    ]
    by_family = defaultdict(list)
    for record in output:
        family = record.get("question_family")
        if family not in temporal_families:
            continue
        score, reasons = score_candidate(record)
        record["_quality_score"] = score
        record["_quality_reasons"] = reasons
        by_family[family].append(record)

    for family in temporal_families:
        if len(by_family[family]) < PRIMARY_PER_FAMILY + BACKUP_PER_FAMILY:
            raise RuntimeError(f"Not enough candidates for {family}: {len(by_family[family])}")

    rng = random.Random(args.seed)
    new_cases = []
    new_manifest = []
    counters = defaultdict(Counter)
    for family in temporal_families:
        primary, backup = choose_diverse(by_family[family], rng)
        for role, record in [("PRIMARY", r) for r in primary] + [("BACKUP", r) for r in backup]:
            counters[role][family] += 1
            case_id = f"DEV_{family.replace('QF_', '')}_{role}_{counters[role][family]:02d}"
            graph_path, graph, _ = bundle(str(record.get("graph_id")))
            case = build_case(case_id, role, record, graph_path, graph)
            new_cases.append(case)
            new_manifest.append({
                "development_case_id": case_id,
                "selection_role": role,
                "question_family": family,
                "graph_id": record.get("graph_id"),
                "label": candidate_label(record),
                "semantic_signature": candidate_semantic_signature(record),
                "quality_score": record["_quality_score"],
                "quality_reasons": record["_quality_reasons"],
                "selected_camera": (record.get("selected_temporal_evidence") or {}).get("selected_camera"),
                "consecutive_timesteps_available": (record.get("selected_temporal_evidence") or {}).get("consecutive_timesteps_available"),
                "image_filenames": (record.get("selected_temporal_evidence") or {}).get("image_filenames", []),
            })

    existing_dir = Path(args.existing_development_dir)
    primary_existing_path = existing_dir / "layer4_primary_10_annotations_final.jsonl"
    backup_existing_path = existing_dir / "layer4_backup_5_annotations_final.jsonl"
    if not primary_existing_path.exists() or not backup_existing_path.exists():
        raise FileNotFoundError(
            "Existing final development files are required so the already-reviewed "
            "spatial, map, and cross-view cases can be preserved."
        )

    keep_existing_families = {
        "QF_SPATIAL_RELATION",
        "QF_MAP_RELATION",
        "QF_CROSS_VIEW_RECOVERY",
    }
    preserved_primary = [
        r for r in load_jsonl(primary_existing_path)
        if r.get("question_family") in keep_existing_families
    ]
    preserved_backup = [
        r for r in load_jsonl(backup_existing_path)
        if r.get("question_family") in keep_existing_families
    ]

    primary_cases = preserved_primary + [c for c in new_cases if c["selection_role"] == "PRIMARY"]
    backup_cases = preserved_backup + [c for c in new_cases if c["selection_role"] == "BACKUP"]

    order = {f: i for i, f in enumerate(FAMILIES)}
    primary_cases.sort(key=lambda c: (order[c["question_family"]], c["development_case_id"]))
    backup_cases.sort(key=lambda c: (order[c["question_family"]], c["development_case_id"]))

    manifest = []
    for case in primary_cases + backup_cases:
        material = case.get("manual_review_material", {})
        trace = material.get("temporal_trace") or {}
        selection = case.get("selection_quality", {})
        manifest.append({
            "development_case_id": case.get("development_case_id"),
            "selection_role": case.get("selection_role"),
            "question_family": case.get("question_family"),
            "graph_id": (case.get("scene_context") or {}).get("graph_id"),
            "label": case.get("provisional_target_label"),
            "semantic_signature": selection.get("semantic_signature"),
            "quality_score": selection.get("score"),
            "quality_reasons": selection.get("reasons"),
            "selected_camera": trace.get("selected_camera"),
            "consecutive_timesteps_available": trace.get("consecutive_timesteps_available"),
            "image_filenames": material.get("image_filenames", []),
        })
    manifest.sort(key=lambda c: (0 if c["selection_role"] == "PRIMARY" else 1, order[c["question_family"]], c["development_case_id"]))

    outdir = Path(args.output_dir)
    save_jsonl(outdir / "layer4_primary_12_annotations.jsonl", primary_cases)
    save_jsonl(outdir / "layer4_backup_6_annotations.jsonl", backup_cases)
    save_jsonl(outdir / "layer4_development_manifest_v2.jsonl", manifest)
    save_json(outdir / "layer4_temporal_v2_summary.json", {
        "minimum_consecutive_timesteps": MIN_TIMESTEPS,
        "families": FAMILIES,
        "primary_count": len(primary_cases),
        "backup_count": len(backup_cases),
        "preserved_non_temporal_primary_count": len(preserved_primary),
        "preserved_non_temporal_backup_count": len(preserved_backup),
        "new_temporal_candidate_counts": {f: len(by_family[f]) for f in temporal_families},
        "audit_counts": dict(audit),
        "policy": {
            "relative_motion": "longest qualifying same-camera consecutive run for one target",
            "temporal_relation": "longest qualifying same-camera consecutive run where both targets are visible at every timestep",
            "camera_tie_break": "run length, mean observation quality, mean box height, camera name",
            "relative_motion_reference": "ego-relative distance change across selected run",
            "non_temporal_examples": "preserved from existing final QC set",
        },
    })
    print(json.dumps({
        "output_dir": str(outdir),
        "primary_count": len(primary_cases),
        "backup_count": len(backup_cases),
        "new_temporal_candidate_counts": {f: len(by_family[f]) for f in temporal_families},
        "audit_counts": dict(audit),
    }, indent=2))


if __name__ == "__main__":
    main()
