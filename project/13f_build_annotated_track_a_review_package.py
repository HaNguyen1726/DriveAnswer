#!/usr/bin/env python3

import argparse
import csv
import html
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path


from PIL import Image, ImageDraw, ImageFont


def html_text(value):
    """Convert any value, including None, into escaped HTML text."""
    if value is None:
        return ""
    return html.escape(str(value))


FAMILY_ORDER = [
    "QF_SPATIAL_RELATION",
    "QF_MAP_RELATION",
    "QF_MOTION_STATE",
    "QF_TEMPORAL_RELATION_CHANGE",
    "QF_CROSS_VIEW_RECOVERY",
]

FAMILY_NAMES = {
    "QF_SPATIAL_RELATION": "Spatial Relation",
    "QF_MAP_RELATION": "Map Relation",
    "QF_MOTION_STATE": "Motion State",
    "QF_TEMPORAL_RELATION_CHANGE": "Temporal Relation Change",
    "QF_CROSS_VIEW_RECOVERY": "Cross-View Recovery",
}

FAMILY_INSTRUCTIONS = {
    "QF_SPATIAL_RELATION": [
        "Review Entity A and Entity B in the annotated anchor frame.",
        "Confirm that both highlighted entities match the intended graph endpoints.",
        "Judge the proposed spatial relation at this timestamp only.",
        "Do not use temporal frames for this family.",
    ],
    "QF_MAP_RELATION": [
        "Review the highlighted target entity and the graph record.",
        "Confirm that the intended target and map relation are correct.",
        "The image overlay identifies the target; the graph provides the map evidence.",
        "Use NOT_VISUALLY_VERIFIABLE when the camera frame alone cannot establish the map element.",
    ],
    "QF_MOTION_STATE": [
        "Review every annotated frame in sequence order.",
        "Confirm that the same target track is highlighted throughout the sequence.",
        "Judge whether the proposed motion state is supported by the temporal window.",
    ],
    "QF_TEMPORAL_RELATION_CHANGE": [
        "Review Entity A and Entity B throughout the sequence.",
        "Confirm identity continuity for both endpoints.",
        "Verify the relation at the first and last relevant states.",
        "Then verify the proposed temporal transition.",
    ],
    "QF_CROSS_VIEW_RECOVERY": [
        "Review the annotated anchor and supporting camera views.",
        "Confirm that the anchor view lacks adequate evidence.",
        "Confirm that the supporting view shows the same physical target.",
        "Judge whether the cross-view recovery is valid.",
    ],
}

OPTIONS = {
    "grounding": ["", "CORRECT", "INCORRECT", "AMBIGUOUS"],
    "relation": [
        "",
        "CORRECT",
        "INCORRECT",
        "AMBIGUOUS",
        "NOT_APPLICABLE",
    ],
    "identity": [
        "",
        "CORRECT",
        "INCORRECT",
        "AMBIGUOUS",
        "NOT_APPLICABLE",
    ],
    "evidence": ["", "SUPPORTED", "AMBIGUOUS", "UNAVAILABLE"],
    "sufficiency": [
        "",
        "SUFFICIENT",
        "AMBIGUOUS",
        "INSUFFICIENT",
        "UNAVAILABLE",
    ],
    "final": [
        "",
        "ACCEPTED",
        "REPLACE",
        "NEEDS_ADJUDICATION",
    ],
    "yes_no_ambiguous": ["", "YES", "NO", "AMBIGUOUS"],
    "recovery": [
        "",
        "RECOVERABLE",
        "NOT_RECOVERABLE",
        "AMBIGUOUS",
    ],
    "temporal_evidence": [
        "",
        "SUFFICIENT",
        "PARTIAL",
        "UNAVAILABLE",
    ],
    "sequence": ["", "CORRECT", "INCORRECT"],
    "map_element": [
        "",
        "CORRECT",
        "INCORRECT",
        "AMBIGUOUS",
        "NOT_VISUALLY_VERIFIABLE",
    ],
}

FAMILY_FIELDS = {
    "QF_SPATIAL_RELATION": [
        ("entity_a_grounding", "Entity A grounding", "grounding"),
        ("entity_b_grounding", "Entity B grounding", "grounding"),
        ("relation_judgment", "Relation judgment", "relation"),
        (
            "temporal_leakage_absent",
            "Temporal leakage absent",
            "yes_no_ambiguous",
        ),
        ("evidence_support", "Evidence support", "evidence"),
        ("sufficiency_label", "Sufficiency", "sufficiency"),
        ("final_status", "Final status", "final"),
        ("notes", "Notes", None),
    ],
    "QF_MAP_RELATION": [
        ("entity_grounding", "Entity grounding", "grounding"),
        (
            "map_element_grounding",
            "Map element grounding",
            "map_element",
        ),
        ("map_relation", "Map relation", "relation"),
        ("evidence_support", "Evidence support", "evidence"),
        ("sufficiency_label", "Sufficiency", "sufficiency"),
        ("final_status", "Final status", "final"),
        ("replacement_case_id", "Replacement case ID", None),
        ("notes", "Notes", None),
    ],
    "QF_MOTION_STATE": [
        ("track_identity", "Track identity", "identity"),
        ("sequence_order", "Sequence order", "sequence"),
        ("motion_state", "Motion state", "relation"),
        (
            "temporal_evidence",
            "Temporal evidence",
            "temporal_evidence",
        ),
        ("sufficiency_label", "Sufficiency", "sufficiency"),
        ("final_status", "Final status", "final"),
        ("replacement_case_id", "Replacement case ID", None),
        ("notes", "Notes", None),
    ],
    "QF_TEMPORAL_RELATION_CHANGE": [
        ("endpoint_a_identity", "Endpoint A identity", "identity"),
        ("endpoint_b_identity", "Endpoint B identity", "identity"),
        ("relation_t0", "Relation at t0", "relation"),
        ("relation_t1", "Relation at t1", "relation"),
        ("transition_label", "Transition label", "relation"),
        ("sufficiency_label", "Sufficiency", "sufficiency"),
        ("final_status", "Final status", "final"),
        ("notes", "Notes", None),
    ],
    "QF_CROSS_VIEW_RECOVERY": [
        (
            "unsupported_in_anchor",
            "Unsupported in anchor",
            "yes_no_ambiguous",
        ),
        (
            "visible_in_support_view",
            "Visible in support view",
            "yes_no_ambiguous",
        ),
        (
            "same_entity_across_views",
            "Same entity across views",
            "yes_no_ambiguous",
        ),
        ("recovery_label", "Recovery label", "recovery"),
        ("evidence_support", "Evidence support", "evidence"),
        ("final_status", "Final status", "final"),
        ("replacement_case_id", "Replacement case ID", None),
        ("notes", "Notes", None),
    ],
}


def load_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(path):
    records = []

    with Path(path).open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON on line {line_number} of {path}: {exc}"
                ) from exc

    return records


def safe_name(value):
    text = str(value or "unknown")

    return "".join(
        character
        if character.isalnum() or character in "._-"
        else "_"
        for character in text
    )


def normalize_id(value):
    if value is None:
        return None

    if isinstance(value, dict):
        for key in [
            "id",
            "node_id",
            "entity_id",
            "agent_id",
            "track_id",
            "token",
            "instance_token",
            "annotation_token",
        ]:
            if value.get(key):
                return str(value[key])

        return None

    return str(value)


def recursive_find_values(data, candidate_keys):
    results = []

    if isinstance(data, dict):
        for key, value in data.items():
            if key in candidate_keys:
                results.append(value)

            results.extend(
                recursive_find_values(value, candidate_keys)
            )

    elif isinstance(data, list):
        for item in data:
            results.extend(
                recursive_find_values(item, candidate_keys)
            )

    return results


def first_nonempty(record, candidate_paths):
    for path in candidate_paths:
        current = record
        valid = True

        for key in path:
            if not isinstance(current, dict) or key not in current:
                valid = False
                break

            current = current[key]

        if valid and current not in [None, "", [], {}]:
            return current

    return None


def extract_case_endpoint_ids(record):
    family = record.get("question_family")

    # Prefer the explicit candidate endpoints produced by Stage II.
    candidate_ids = (
        record.get("source_candidate", {}).get("candidate_ids", {})
        or {}
    )

    world_truth_fact = (
        record.get("source_candidate", {}).get("world_truth_fact", {})
        or {}
    )

    explicit_source = (
        candidate_ids.get("source_node_id")
        or world_truth_fact.get("source_node_id")
    )

    explicit_target = (
        candidate_ids.get("target_node_id")
        or world_truth_fact.get("target_node_id")
    )

    entity_a = first_nonempty(
        record,
        [
            ("entity_a_id",),
            ("source_entity_id",),
            ("subject_entity_id",),
            ("subject_id",),
            ("endpoint_a_id",),
            ("source_candidate", "entity_a_id"),
            ("source_candidate", "source_entity_id"),
            ("source_candidate", "subject_entity_id"),
            ("source_candidate", "endpoint_a_id"),
            ("question_instance", "entity_a_id"),
            ("question_instance", "subject_entity_id"),
            ("required_evidence", "entity_a_id"),
        ],
    )

    entity_b = first_nonempty(
        record,
        [
            ("entity_b_id",),
            ("target_entity_id",),
            ("object_entity_id",),
            ("object_id",),
            ("endpoint_b_id",),
            ("source_candidate", "entity_b_id"),
            ("source_candidate", "target_entity_id"),
            ("source_candidate", "object_entity_id"),
            ("source_candidate", "endpoint_b_id"),
            ("question_instance", "entity_b_id"),
            ("question_instance", "object_entity_id"),
            ("required_evidence", "entity_b_id"),
        ],
    )

    target = first_nonempty(
        record,
        [
            ("target_entity_id",),
            ("entity_id",),
            ("target_id",),
            ("track_id",),
            ("source_candidate", "target_entity_id"),
            ("source_candidate", "entity_id"),
            ("source_candidate", "target_id"),
            ("source_candidate", "track_id"),
            ("question_instance", "target_entity_id"),
            ("required_evidence", "target_entity_id"),
        ],
    )

    entity_a = normalize_id(entity_a)
    entity_b = normalize_id(entity_b)
    target = normalize_id(target)

    if family in [
        "QF_SPATIAL_RELATION",
        "QF_TEMPORAL_RELATION_CHANGE",
    ]:
        if not entity_a or not entity_b:
            discovered = []

            for value in recursive_find_values(
                record,
                {
                    "entity_id",
                    "agent_id",
                    "track_id",
                    "node_id",
                    "endpoint_id",
                    "instance_token",
                    "annotation_token",
                },
            ):
                normalized = normalize_id(value)

                if normalized and normalized not in discovered:
                    discovered.append(normalized)

            if not entity_a and discovered:
                entity_a = discovered[0]

            if not entity_b and len(discovered) > 1:
                entity_b = discovered[1]

    else:
        if not target:
            discovered = []

            for value in recursive_find_values(
                record,
                {
                    "target_entity_id",
                    "entity_id",
                    "agent_id",
                    "track_id",
                    "node_id",
                    "instance_token",
                    "annotation_token",
                },
            ):
                normalized = normalize_id(value)

                if normalized and normalized not in discovered:
                    discovered.append(normalized)

            if discovered:
                target = discovered[0]

    # Override generic recursive guesses with explicit Stage-II
    # endpoints whenever they are available.
    if family in [
        "QF_SPATIAL_RELATION",
        "QF_TEMPORAL_RELATION_CHANGE",
    ]:
        entity_a = normalize_id(explicit_source) or entity_a
        entity_b = normalize_id(explicit_target) or entity_b

    elif family == "QF_MAP_RELATION":
        # The source endpoint is the observable road user.
        # The target endpoint is the map element and normally has no
        # camera bounding box.
        target = normalize_id(explicit_source) or target

    elif family in [
        "QF_MOTION_STATE",
        "QF_CROSS_VIEW_RECOVERY",
    ]:
        target = (
            normalize_id(explicit_source)
            or normalize_id(explicit_target)
            or target
        )

    return {
        "entity_a": entity_a,
        "entity_b": entity_b,
        "target": target,
        "map_element": (
            normalize_id(explicit_target)
            if family == "QF_MAP_RELATION"
            else None
        ),
    }


def find_graph_path(record, graph_dir, project_root):
    graph_value = first_nonempty(
        record,
        [
            ("scene_context", "graph_path"),
            ("graph_path",),
            ("source_candidate", "graph_path"),
        ],
    )

    graph_id = first_nonempty(
        record,
        [
            ("scene_context", "graph_id"),
            ("graph_id",),
            ("source_candidate", "graph_id"),
            ("scene_token",),
            ("sample_token",),
        ],
    )

    candidates = []

    if graph_value:
        raw = Path(str(graph_value)).expanduser()

        if raw.is_absolute():
            candidates.append(raw)
        else:
            candidates.extend(
                [
                    project_root / raw,
                    Path.cwd() / raw,
                ]
            )

    if graph_id:
        candidates.append(graph_dir / f"{graph_id}.json")

    for candidate in candidates:
        candidate = candidate.resolve()

        if candidate.exists():
            return candidate

    return None


def collect_image_records(record, nuscenes_root):
    material = record.get("manual_review_material", {})
    records = []

    filenames = material.get("image_filenames", []) or []
    cameras = material.get("image_cameras", []) or []

    for index, filename in enumerate(filenames):
        camera = cameras[index] if index < len(cameras) else None

        records.append(
            {
                "filename": filename,
                "camera": camera,
                "sequence_index": index,
                "role": None,
            }
        )

    temporal_trace = material.get("temporal_trace", {})

    for index, observation in enumerate(
        temporal_trace.get("observation_records", []) or []
    ):
        filename = observation.get("filename")

        if not filename:
            continue

        records.append(
            {
                "filename": filename,
                "camera": (
                    observation.get("camera")
                    or observation.get("channel")
                    or observation.get("sensor_channel")
                ),
                "sequence_index": (
                    observation.get("sequence_index")
                    if observation.get("sequence_index") is not None
                    else observation.get("frame_index", index)
                ),
                "sample_token": observation.get("sample_token"),
                "sample_data_token": observation.get(
                    "sample_data_token"
                ),
                "timestamp": observation.get("timestamp"),
                "role": observation.get("role"),
            }
        )

    cross_view = material.get("cross_view_evidence", {})

    for role_key in [
        "anchor_view",
        "support_view",
        "supporting_view",
    ]:
        view = cross_view.get(role_key)

        if not isinstance(view, dict):
            continue

        filename = view.get("filename")

        if filename:
            records.append(
                {
                    "filename": filename,
                    "camera": (
                        view.get("camera")
                        or view.get("channel")
                        or view.get("sensor_channel")
                    ),
                    "sequence_index": len(records),
                    "sample_token": view.get("sample_token"),
                    "sample_data_token": view.get(
                        "sample_data_token"
                    ),
                    "timestamp": view.get("timestamp"),
                    "role": role_key.upper(),
                }
            )

    unique = []
    seen = set()

    for item in records:
        filename = item.get("filename")

        if not filename:
            continue

        raw = Path(str(filename)).expanduser()

        if raw.is_absolute():
            path = raw.resolve()
        else:
            path = (nuscenes_root / raw).resolve()

        key = str(path)

        if key in seen:
            continue

        seen.add(key)
        item = dict(item)
        item["path"] = path

        if not item.get("camera"):
            parent_name = path.parent.name

            if parent_name.startswith("CAM_"):
                item["camera"] = parent_name

        unique.append(item)

    unique.sort(
        key=lambda item: (
            item.get("sequence_index", 0),
            str(item["path"]),
        )
    )

    return unique


def node_identifier_candidates(node):
    values = []

    if not isinstance(node, dict):
        return values

    for key in [
        "id",
        "node_id",
        "entity_id",
        "agent_id",
        "track_id",
        "token",
        "instance_token",
        "annotation_token",
        "sample_annotation_token",
    ]:
        value = node.get(key)

        if value is not None:
            values.append(str(value))

    attributes = node.get("attributes", {})

    if isinstance(attributes, dict):
        for key in [
            "id",
            "entity_id",
            "agent_id",
            "track_id",
            "token",
            "instance_token",
            "annotation_token",
        ]:
            value = attributes.get(key)

            if value is not None:
                values.append(str(value))

    return list(dict.fromkeys(values))


def collect_graph_nodes(graph):
    nodes = []

    if isinstance(graph, dict):
        for key in [
            "nodes",
            "entities",
            "agents",
            "objects",
            "vertices",
        ]:
            value = graph.get(key)

            if isinstance(value, list):
                nodes.extend(
                    item for item in value if isinstance(item, dict)
                )

            elif isinstance(value, dict):
                for node_id, item in value.items():
                    if isinstance(item, dict):
                        copy = dict(item)
                        copy.setdefault("id", node_id)
                        nodes.append(copy)

        for value in graph.values():
            if isinstance(value, dict):
                nodes.extend(collect_graph_nodes(value))

    elif isinstance(graph, list):
        for item in graph:
            if isinstance(item, dict):
                nodes.extend(collect_graph_nodes(item))

    deduplicated = []
    seen = set()

    for node in nodes:
        identifiers = node_identifier_candidates(node)
        signature = (
            identifiers[0]
            if identifiers
            else json.dumps(node, sort_keys=True, default=str)
        )

        if signature in seen:
            continue

        seen.add(signature)
        deduplicated.append(node)

    return deduplicated


def find_graph_node(graph, entity_id):
    if not entity_id:
        return None

    entity_id = str(entity_id)

    for node in collect_graph_nodes(graph):
        if entity_id in node_identifier_candidates(node):
            return node

    return None


def normalize_bbox(candidate):
    if candidate is None:
        return None

    if isinstance(candidate, dict):
        for key in [
            "bbox",
            "box",
            "bbox_xyxy",
            "xyxy",
            "box_2d",
            "bbox_2d",
        ]:
            if key in candidate:
                result = normalize_bbox(candidate[key])

                if result:
                    return result

        keys_xyxy = ["x1", "y1", "x2", "y2"]

        if all(key in candidate for key in keys_xyxy):
            return [
                float(candidate["x1"]),
                float(candidate["y1"]),
                float(candidate["x2"]),
                float(candidate["y2"]),
            ]

        keys_ltrb = ["left", "top", "right", "bottom"]

        if all(key in candidate for key in keys_ltrb):
            return [
                float(candidate["left"]),
                float(candidate["top"]),
                float(candidate["right"]),
                float(candidate["bottom"]),
            ]

        keys_xywh = ["x", "y", "width", "height"]

        if all(key in candidate for key in keys_xywh):
            x = float(candidate["x"])
            y = float(candidate["y"])
            width = float(candidate["width"])
            height = float(candidate["height"])

            return [x, y, x + width, y + height]

    if isinstance(candidate, (list, tuple)) and len(candidate) >= 4:
        values = [float(value) for value in candidate[:4]]

        x1, y1, x2, y2 = values

        if x2 > x1 and y2 > y1:
            return values

        if x2 > 0 and y2 > 0:
            return [x1, y1, x1 + x2, y1 + y2]

    return None


def observation_camera(observation):
    if not isinstance(observation, dict):
        return None

    return (
        observation.get("camera")
        or observation.get("channel")
        or observation.get("sensor_channel")
        or observation.get("camera_channel")
        or observation.get("view")
    )


def observation_filename(observation):
    if not isinstance(observation, dict):
        return None

    return (
        observation.get("filename")
        or observation.get("image_filename")
        or observation.get("file_name")
        or observation.get("image_path")
    )


def observation_bbox(observation):
    if not isinstance(observation, dict):
        return None

    for key in [
        "bbox",
        "bbox_xyxy",
        "xyxy",
        "box_2d",
        "bbox_2d",
        "projected_bbox",
        "projection_bbox",
        "image_bbox",
        "pixel_bbox",
    ]:
        if key in observation:
            bbox = normalize_bbox(observation[key])

            if bbox:
                return bbox

    projection = observation.get("projection")

    if isinstance(projection, dict):
        bbox = normalize_bbox(projection)

        if bbox:
            return bbox

    metadata = observation.get("metadata")

    if isinstance(metadata, dict):
        bbox = observation_bbox(metadata)

        if bbox:
            return bbox

    return None


def collect_node_observations(node):
    if not isinstance(node, dict):
        return []

    observations = []

    for key in [
        "observations",
        "sensor_observations",
        "camera_observations",
        "projections",
        "camera_projections",
        "image_projections",
        "visibility_records",
        "observed_in",
    ]:
        value = node.get(key)

        if isinstance(value, list):
            observations.extend(
                item for item in value if isinstance(item, dict)
            )

        elif isinstance(value, dict):
            for nested_key, item in value.items():
                if isinstance(item, dict):
                    copy = dict(item)
                    copy.setdefault("camera", nested_key)
                    observations.append(copy)

    attributes = node.get("attributes")

    if isinstance(attributes, dict):
        observations.extend(collect_node_observations(attributes))

    return observations



def find_projection_from_case(record, entity_id, image_record):
    """
    Resolve a verified 2D projection from the Layer-4 case's prepared
    manual-review observation records.

    These records are the preferred annotation source because they already
    bind:
      entity/state ID -> camera frame -> filename -> bbox_2d.
    """
    if not entity_id:
        return None

    entity_id = str(entity_id)

    material = record.get("manual_review_material", {}) or {}

    candidate_records = []

    # Direct, synchronized, or cross-view observations selected for review.
    direct_records = material.get("observation_records", []) or []

    for observation in direct_records:
        if isinstance(observation, dict):
            candidate_records.append(observation)

    # Temporally ordered observations selected for motion/transition review.
    temporal_trace = material.get("temporal_trace", {}) or {}
    temporal_records = temporal_trace.get("observation_records", []) or []

    for observation in temporal_records:
        if isinstance(observation, dict):
            candidate_records.append(observation)

    image_path = Path(image_record["path"])
    image_name = image_path.name

    requested_camera = image_record.get("camera")
    requested_sample_token = (
        image_record.get("sample_token")
        or image_record.get("frame_sample_token")
    )
    requested_sample_data_token = image_record.get(
        "sample_data_token"
    )

    matches = []

    for observation in candidate_records:
        observation_entity_id = (
            observation.get("source")
            or observation.get("state_id")
            or observation.get("entity_id")
            or observation.get("agent_id")
            or observation.get("node_id")
        )

        if str(observation_entity_id) != entity_id:
            continue

        bbox = normalize_bbox(
            observation.get("bbox_2d")
            or observation.get("bbox_2d_unclipped")
            or observation.get("bbox")
            or observation.get("projected_bbox")
        )

        if bbox is None:
            continue

        observation_filename = (
            observation.get("filename")
            or observation.get("image_filename")
            or observation.get("image_path")
        )

        observation_camera = (
            observation.get("camera")
            or observation.get("channel")
            or observation.get("sensor_channel")
        )

        observation_sample_token = (
            observation.get("frame_sample_token")
            or observation.get("state_sample_token")
            or observation.get("sample_token")
        )

        observation_sample_data_token = observation.get(
            "sample_data_token"
        )

        score = 0

        if observation_filename:
            if Path(str(observation_filename)).name == image_name:
                score += 100

        if (
            requested_camera
            and observation_camera
            and requested_camera == observation_camera
        ):
            score += 30

        if (
            requested_sample_token
            and observation_sample_token
            and requested_sample_token == observation_sample_token
        ):
            score += 40

        if (
            requested_sample_data_token
            and observation_sample_data_token
            and requested_sample_data_token
            == observation_sample_data_token
        ):
            score += 80

        # Exact filename is required when filenames are available.
        if observation_filename:
            if Path(str(observation_filename)).name != image_name:
                continue

        # Camera mismatch is not acceptable when both sides specify it.
        if (
            requested_camera
            and observation_camera
            and requested_camera != observation_camera
        ):
            continue

        matches.append(
            {
                "bbox": bbox,
                "score": score,
                "observation": observation,
                "source": "manual_review_material",
            }
        )

    if not matches:
        return None

    matches.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return matches[0]


def find_projection_for_image(node, image_record):
    if node is None:
        return None

    image_path = Path(image_record["path"])
    image_name = image_path.name
    camera = image_record.get("camera")
    sample_token = image_record.get("sample_token")
    sample_data_token = image_record.get("sample_data_token")

    ranked = []

    for observation in collect_node_observations(node):
        bbox = observation_bbox(observation)

        if not bbox:
            continue

        score = 0
        observation_file = observation_filename(observation)
        observation_cam = observation_camera(observation)

        if observation_file:
            observation_name = Path(
                str(observation_file)
            ).name

            if observation_name == image_name:
                score += 100

        if camera and observation_cam == camera:
            score += 20

        if (
            sample_data_token
            and observation.get("sample_data_token")
            == sample_data_token
        ):
            score += 80

        if (
            sample_token
            and observation.get("sample_token")
            == sample_token
        ):
            score += 40

        if score > 0:
            ranked.append((score, bbox, observation))

    if not ranked:
        return None

    ranked.sort(key=lambda item: item[0], reverse=True)

    score, bbox, observation = ranked[0]

    return {
        "bbox": bbox,
        "score": score,
        "observation": observation,
    }


def clamp_bbox(bbox, width, height):
    x1, y1, x2, y2 = bbox

    x1 = max(0, min(width - 1, int(round(x1))))
    y1 = max(0, min(height - 1, int(round(y1))))
    x2 = max(0, min(width - 1, int(round(x2))))
    y2 = max(0, min(height - 1, int(round(y2))))

    if x2 <= x1 or y2 <= y1:
        return None

    return [x1, y1, x2, y2]


def load_font(size):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]

    for candidate in candidates:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                pass

    return ImageFont.load_default()


def draw_label(draw, x, y, text, font, fill, outline="black"):
    bbox = draw.textbbox((x, y), text, font=font, stroke_width=2)

    padding = 5
    background = [
        bbox[0] - padding,
        bbox[1] - padding,
        bbox[2] + padding,
        bbox[3] + padding,
    ]

    draw.rectangle(background, fill=fill)

    draw.text(
        (x, y),
        text,
        fill="white",
        font=font,
        stroke_width=2,
        stroke_fill=outline,
    )


def draw_banner(draw, width, text, font, fill):
    text_bbox = draw.textbbox((0, 0), text, font=font)
    banner_height = max(44, text_bbox[3] - text_bbox[1] + 18)

    draw.rectangle(
        [0, 0, width, banner_height],
        fill=fill,
    )

    draw.text(
        (12, 8),
        text,
        font=font,
        fill="white",
        stroke_width=1,
        stroke_fill="black",
    )

    return banner_height


def create_overlay(
    source_path,
    destination_path,
    family,
    case_id,
    image_record,
    projection_entries,
    provisional_label,
):
    with Image.open(source_path) as source_image:
        image = source_image.convert("RGB")

    width, height = image.size
    draw = ImageDraw.Draw(image)

    title_font = load_font(max(18, width // 70))
    label_font = load_font(max(16, width // 90))

    role = image_record.get("role")
    camera = image_record.get("camera") or "UNKNOWN_CAMERA"
    sequence_number = image_record.get("sequence_index", 0) + 1

    title_parts = [
        case_id,
        camera,
        f"Frame {sequence_number:02d}",
    ]

    if role:
        title_parts.append(str(role))

    draw_banner(
        draw,
        width,
        " | ".join(title_parts),
        title_font,
        fill=(31, 78, 121),
    )

    colors = {
        "Entity A": (220, 40, 40),
        "Entity B": (40, 130, 230),
        "Target": (255, 145, 0),
    }

    valid_count = 0

    for entry in projection_entries:
        label = entry["label"]
        projection = entry.get("projection")

        if projection is None:
            continue

        bbox = clamp_bbox(
            projection["bbox"],
            width,
            height,
        )

        if bbox is None:
            continue

        valid_count += 1
        color = colors.get(label, (180, 40, 180))

        line_width = max(3, width // 450)

        for offset in range(line_width):
            draw.rectangle(
                [
                    bbox[0] - offset,
                    bbox[1] - offset,
                    bbox[2] + offset,
                    bbox[3] + offset,
                ],
                outline=color,
            )

        label_text = label

        entity_id = entry.get("entity_id")

        if entity_id:
            label_text += f" [{entity_id}]"

        label_y = max(50, bbox[1] - 34)

        draw_label(
            draw,
            bbox[0],
            label_y,
            label_text,
            label_font,
            fill=color,
        )

    if valid_count == 0:
        draw_banner(
            draw,
            width,
            "NO VERIFIED PROJECTION AVAILABLE",
            title_font,
            fill=(170, 20, 20),
        )

    elif valid_count < len(projection_entries):
        missing_labels = [
            entry["label"]
            for entry in projection_entries
            if entry.get("projection") is None
        ]

        draw_banner(
            draw,
            width,
            "MISSING VERIFIED PROJECTION: "
            + ", ".join(missing_labels),
            label_font,
            fill=(180, 100, 0),
        )

    footer = (
        f"Family: {FAMILY_NAMES[family]} | "
        f"Provisional target: {provisional_label or 'UNSPECIFIED'}"
    )

    footer_bbox = draw.textbbox(
        (0, 0),
        footer,
        font=label_font,
    )

    footer_height = footer_bbox[3] - footer_bbox[1] + 16

    draw.rectangle(
        [0, height - footer_height, width, height],
        fill=(0, 0, 0),
    )

    draw.text(
        (10, height - footer_height + 7),
        footer,
        font=label_font,
        fill="white",
    )

    destination_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image.save(
        destination_path,
        quality=94,
        subsampling=0,
    )


def copy_or_symlink(source, destination, mode):
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() or destination.is_symlink():
        destination.unlink()

    if mode == "copy":
        shutil.copy2(source, destination)
        return "COPIED"

    try:
        relative_source = os.path.relpath(
            source,
            start=destination.parent,
        )

        destination.symlink_to(relative_source)
        return "SYMLINKED"

    except OSError:
        shutil.copy2(source, destination)
        return "COPIED_FALLBACK"


def option_html(values):
    output = []

    for value in values:
        label = value if value else "— Select —"

        output.append(
            f'<option value="{html_text(value)}">'
            f"{html_text(label)}"
            "</option>"
        )

    return "".join(output)


def render_field(case_id, field_name, option_key):
    storage_key = f"{case_id}::{field_name}"

    if option_key is None:
        return (
            f'<textarea class="annotation-input" '
            f'data-key="{html_text(storage_key)}" '
            f'placeholder="Enter text"></textarea>'
        )

    return (
        f'<select class="annotation-input" '
        f'data-key="{html_text(storage_key)}">'
        f"{option_html(OPTIONS[option_key])}"
        "</select>"
    )


def render_case_card(case):
    family = case["question_family"]
    case_id = case["development_case_id"]

    graph_link = (
        f'<a href="{html_text(case.get("graph_relative_path"))}" '
        f'target="_blank">Open graph JSON</a>'
        if case.get("graph_relative_path")
        else '<span class="warning">Graph unavailable</span>'
    )

    overlay_items = []

    for image in case["images"]:
        status_class = (
            "projection-ok"
            if image["verified_projection_count"] > 0
            else "projection-missing"
        )

        overlay_items.append(
            f"""
            <div class="image-card {status_class}">
              <a href="{html_text(image.get("overlay_relative_path"))}"
                 target="_blank">
                <img src="{html_text(image.get("overlay_relative_path"))}"
                     alt="{html_text(image.get("link_label"))}">
              </a>
              <div class="image-caption">
                <strong>{html_text(image.get("link_label"))}</strong><br>
                Verified projections:
                {image["verified_projection_count"]}/
                {image["required_projection_count"]}
              </div>
              <div class="secondary-link">
                <a href="{html_text(image.get("original_relative_path"))}"
                   target="_blank">
                  Open original image
                </a>
              </div>
            </div>
            """
        )

    annotation_fields = []

    for field_name, label, option_key in FAMILY_FIELDS[family]:
        annotation_fields.append(
            f"""
            <div class="annotation-field">
              <label>{html_text(label)}</label>
              {render_field(case_id, field_name, option_key)}
            </div>
            """
        )

    endpoints = case["endpoints"]

    endpoint_text = []

    if endpoints.get("entity_a"):
        endpoint_text.append(
            f"Entity A: {endpoints['entity_a']}"
        )

    if endpoints.get("entity_b"):
        endpoint_text.append(
            f"Entity B: {endpoints['entity_b']}"
        )

    if endpoints.get("target"):
        endpoint_text.append(
            f"Target agent: {endpoints['target']}"
        )

    if endpoints.get("map_element"):
        endpoint_text.append(
            f"Map element: {endpoints['map_element']}"
        )

    if not endpoint_text:
        endpoint_text.append(
            "No endpoint identifiers resolved"
        )

    return f"""
    <article class="case-card">
      <div class="case-header">
        <div>
          <h2>{html_text(case_id)}</h2>
          <div class="case-badges">
            <span>{html_text(case.get("selection_role"))}</span>
            <span>{html_text(FAMILY_NAMES.get(family, family))}</span>
            <span>
              {html_text(case.get("provisional_label") or "NO LABEL")}
            </span>
          </div>
        </div>
        <div class="graph-link">{graph_link}</div>
      </div>

      <div class="case-metadata">
        <div>
          <strong>Endpoint identifiers</strong><br>
          {html_text(" | ".join(endpoint_text))}
        </div>
        <div>
          <strong>Semantic signature</strong><br>
          {html_text(case.get("semantic_signature") or "Not provided")}
        </div>
        <div>
          <strong>Distance bucket</strong><br>
          {html_text(case.get("distance_bucket") or "Not provided")}
        </div>
        <div>
          <strong>Evidence configuration</strong><br>
          {html_text(case.get("evidence_route") or "Not provided")}
        </div>
      </div>

      <div class="image-grid">
        {''.join(overlay_items)}
      </div>

      <div class="annotation-grid">
        {''.join(annotation_fields)}
      </div>
    </article>
    """


def build_html(cases, audit):
    grouped = defaultdict(list)

    for case in cases:
        grouped[case["question_family"]].append(case)

    tab_buttons = [
        """
        <button class="tab-button active"
                onclick="openTab(event, 'README')">
          README
        </button>
        """,
        """
        <button class="tab-button"
                onclick="openTab(event, 'AUDIT')">
          Audit
        </button>
        """,
    ]

    for family in FAMILY_ORDER:
        tab_buttons.append(
            f"""
            <button class="tab-button"
                    onclick="openTab(event, '{family}')">
              {html_text(FAMILY_NAMES.get(family, family))}
            </button>
            """
        )

    family_sections = []

    for family in FAMILY_ORDER:
        instructions = "".join(
            f"<li>{html.escape(instruction)}</li>"
            for instruction in FAMILY_INSTRUCTIONS[family]
        )

        cards = "".join(
            render_case_card(case)
            for case in grouped[family]
        )

        family_sections.append(
            f"""
            <section id="{family}" class="tab-content">
              <h1>{html_text(FAMILY_NAMES.get(family, family))}</h1>

              <div class="instruction-box">
                <strong>Review instructions</strong>
                <ol>{instructions}</ol>
              </div>

              {cards}
            </section>
            """
        )

    audit_rows = []

    for case in audit["cases"]:
        status_class = (
            "audit-pass"
            if case["status"] == "PASS"
            else "audit-check"
        )

        audit_rows.append(
            f"""
            <tr class="{status_class}">
              <td>{html.escape(case["development_case_id"])}</td>
              <td>{html.escape(case["question_family"])}</td>
              <td>{html_text(case.get("selection_role"))}</td>
              <td>{html.escape(case["endpoint_status"])}</td>
              <td>{case["image_count"]}</td>
              <td>{case["images_with_projection"]}</td>
              <td>{case["required_projection_total"]}</td>
              <td>{case["verified_projection_total"]}</td>
              <td>{html.escape(case["status"])}</td>
            </tr>
            """
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DriveAnswer Track A Annotated Review</title>

<style>
  :root {{
    --blue-dark: #17365d;
    --blue: #5b9bd5;
    --blue-light: #e8f1fb;
    --green-light: #e2f0d9;
    --yellow-light: #fff2cc;
    --red-light: #f8d7da;
    --border: #cbd5e1;
    --text: #1f2937;
  }}

  * {{
    box-sizing: border-box;
  }}

  body {{
    margin: 0;
    background: #f3f6f9;
    color: var(--text);
    font-family:
      -apple-system,
      BlinkMacSystemFont,
      "Segoe UI",
      Arial,
      sans-serif;
  }}

  .tabs {{
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    padding: 12px;
    background: var(--blue-dark);
  }}

  .tab-button {{
    border: none;
    border-radius: 5px;
    padding: 10px 14px;
    background: #dbeafe;
    color: var(--blue-dark);
    cursor: pointer;
    font-weight: 700;
  }}

  .tab-button.active {{
    background: white;
  }}

  .tab-content {{
    display: none;
    max-width: 1800px;
    margin: auto;
    padding: 24px;
  }}

  .tab-content.active {{
    display: block;
  }}

  .summary-grid {{
    display: grid;
    grid-template-columns:
      repeat(auto-fit, minmax(160px, 1fr));
    gap: 14px;
    margin: 20px 0;
  }}

  .summary-card {{
    padding: 18px;
    background: white;
    border: 1px solid var(--border);
    border-radius: 8px;
  }}

  .instruction-box {{
    margin-bottom: 24px;
    padding: 16px 20px;
    background: var(--blue-light);
    border-left: 5px solid #2f75b5;
    border-radius: 5px;
  }}

  .case-card {{
    margin-bottom: 28px;
    padding: 20px;
    background: white;
    border: 1px solid var(--border);
    border-radius: 10px;
    box-shadow: 0 2px 7px rgba(0, 0, 0, .08);
  }}

  .case-header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 20px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 14px;
  }}

  .case-header h2 {{
    margin: 0 0 8px 0;
    font-size: 21px;
    overflow-wrap: anywhere;
  }}

  .case-badges {{
    display: flex;
    flex-wrap: wrap;
    gap: 7px;
  }}

  .case-badges span {{
    padding: 5px 9px;
    border-radius: 999px;
    background: var(--green-light);
    font-size: 13px;
    font-weight: 700;
  }}

  .graph-link {{
    white-space: nowrap;
  }}

  .case-metadata {{
    display: grid;
    grid-template-columns:
      repeat(auto-fit, minmax(250px, 1fr));
    gap: 12px;
    margin: 16px 0;
  }}

  .case-metadata > div {{
    padding: 12px;
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 6px;
    overflow-wrap: anywhere;
  }}

  .image-grid {{
    display: grid;
    grid-template-columns:
      repeat(auto-fit, minmax(360px, 1fr));
    gap: 16px;
    margin: 20px 0;
  }}

  .image-card {{
    overflow: hidden;
    border: 2px solid var(--border);
    border-radius: 8px;
    background: #f8fafc;
  }}

  .image-card.projection-ok {{
    border-color: #5a9e55;
  }}

  .image-card.projection-missing {{
    border-color: #c74b50;
  }}

  .image-card img {{
    display: block;
    width: 100%;
    height: auto;
  }}

  .image-caption {{
    padding: 9px 12px 4px 12px;
  }}

  .secondary-link {{
    padding: 4px 12px 12px 12px;
    font-size: 14px;
  }}

  .annotation-grid {{
    display: grid;
    grid-template-columns:
      repeat(auto-fit, minmax(210px, 1fr));
    gap: 13px;
    padding-top: 18px;
    border-top: 1px solid var(--border);
  }}

  .annotation-field label {{
    display: block;
    margin-bottom: 5px;
    font-weight: 700;
  }}

  select,
  textarea {{
    width: 100%;
    padding: 8px;
    border: 1px solid #d6b656;
    border-radius: 4px;
    background: var(--yellow-light);
  }}

  textarea {{
    min-height: 90px;
    resize: vertical;
  }}

  a {{
    color: #0563c1;
  }}

  button.action-button {{
    margin-right: 8px;
    padding: 11px 16px;
    border: none;
    border-radius: 5px;
    color: white;
    background: #2f75b5;
    cursor: pointer;
    font-weight: 700;
  }}

  button.danger-button {{
    background: #a61b1b;
  }}

  .warning {{
    color: #a61b1b;
    font-weight: 700;
  }}

  .audit-table-wrapper {{
    overflow-x: auto;
    background: white;
    border: 1px solid var(--border);
  }}

  .audit-table {{
    width: 100%;
    border-collapse: collapse;
  }}

  .audit-table th,
  .audit-table td {{
    padding: 9px;
    border: 1px solid var(--border);
    text-align: left;
  }}

  .audit-table th {{
    background: var(--blue);
    color: white;
  }}

  .audit-pass td:last-child {{
    background: var(--green-light);
    font-weight: 700;
  }}

  .audit-check td:last-child {{
    background: var(--red-light);
    font-weight: 700;
  }}
</style>
</head>

<body>

<nav class="tabs">
  {''.join(tab_buttons)}
</nav>

<section id="README" class="tab-content active">
  <h1>DriveAnswer Track A Annotated Review</h1>

  <p>
    This notebook uses locally generated annotated overlays. Bounding boxes
    are drawn only when a verified graph projection can be matched to the
    exact image. Missing projections are explicitly marked and audited.
  </p>

  <div class="summary-grid">
    <div class="summary-card">
      <strong>Cases</strong><br>
      {audit["case_count"]}
    </div>

    <div class="summary-card">
      <strong>Images</strong><br>
      {audit["image_count"]}
    </div>

    <div class="summary-card">
      <strong>Images with projections</strong><br>
      {audit["images_with_projection"]}
    </div>

    <div class="summary-card">
      <strong>Cases requiring inspection</strong><br>
      {audit["check_case_count"]}
    </div>
  </div>

  <h2>Review workflow</h2>

  <ol>
    <li>Open a question-family tab.</li>
    <li>Read the endpoint identifiers and provisional target.</li>
    <li>Review every annotated overlay required by the case.</li>
    <li>Use the original-image link when necessary.</li>
    <li>Complete the yellow annotation fields.</li>
    <li>Export the completed annotations as CSV.</li>
  </ol>

  <button class="action-button"
          onclick="exportAnnotations()">
    Export annotations CSV
  </button>

  <button class="action-button danger-button"
          onclick="clearAnnotations()">
    Clear saved annotations
  </button>
</section>

<section id="AUDIT" class="tab-content">
  <h1>Overlay and Projection Audit</h1>

  <div class="audit-table-wrapper">
    <table class="audit-table">
      <thead>
        <tr>
          <th>Case ID</th>
          <th>Question family</th>
          <th>Role</th>
          <th>Endpoint status</th>
          <th>Images</th>
          <th>Images with projection</th>
          <th>Required projections</th>
          <th>Verified projections</th>
          <th>Status</th>
        </tr>
      </thead>

      <tbody>
        {''.join(audit_rows)}
      </tbody>
    </table>
  </div>
</section>

{''.join(family_sections)}

<script>
function openTab(event, tabId) {{
  document.querySelectorAll(".tab-content").forEach(element => {{
    element.classList.remove("active");
  }});

  document.querySelectorAll(".tab-button").forEach(element => {{
    element.classList.remove("active");
  }});

  document.getElementById(tabId).classList.add("active");
  event.currentTarget.classList.add("active");
}}

function loadAnnotations() {{
  document.querySelectorAll(".annotation-input").forEach(element => {{
    const key = "driveanswer::" + element.dataset.key;
    const saved = localStorage.getItem(key);

    if (saved !== null) {{
      element.value = saved;
    }}

    element.addEventListener("change", () => {{
      localStorage.setItem(key, element.value);
    }});

    element.addEventListener("input", () => {{
      localStorage.setItem(key, element.value);
    }});
  }});
}}

function csvEscape(value) {{
  const text = String(value ?? "");

  if (
    text.includes(",") ||
    text.includes('"') ||
    text.includes("\\n")
  ) {{
    return '"' + text.replaceAll('"', '""') + '"';
  }}

  return text;
}}

function exportAnnotations() {{
  const rows = [[
    "development_case_id",
    "field_name",
    "value"
  ]];

  document.querySelectorAll(".annotation-input").forEach(element => {{
    const parts = element.dataset.key.split("::");

    rows.push([
      parts[0],
      parts.slice(1).join("::"),
      element.value
    ]);
  }});

  const csv = rows
    .map(row => row.map(csvEscape).join(","))
    .join("\\n");

  const blob = new Blob(
    [csv],
    {{ type: "text/csv;charset=utf-8" }}
  );

  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");

  link.href = url;
  link.download = "track_a_annotated_review.csv";
  document.body.appendChild(link);
  link.click();
  link.remove();

  URL.revokeObjectURL(url);
}}

function clearAnnotations() {{
  const confirmed = window.confirm(
    "Delete all saved annotation selections and notes?"
  );

  if (!confirmed) {{
    return;
  }}

  Object.keys(localStorage)
    .filter(key => key.startsWith("driveanswer::"))
    .forEach(key => localStorage.removeItem(key));

  document.querySelectorAll(".annotation-input").forEach(element => {{
    element.value = "";
  }});
}}

loadAnnotations();
</script>

</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--development-dir",
        default="driveanswer_layer4_development_set",
    )

    parser.add_argument(
        "--nuscenes-root",
        default=str(
            Path.home()
            / "Desktop"
            / "nuscenes"
            / "v1.0-mini"
        ),
    )

    parser.add_argument(
        "--graph-dir",
        default=str(
            Path.home()
            / "Desktop"
            / "nuscenes"
            / "driveanswer_stage1_v2_world_truth_temporal"
            / "graphs"
        ),
    )

    parser.add_argument(
        "--project-root",
        default=str(
            Path.home()
            / "Desktop"
            / "nuscenes"
            / "driveanswer_world_truth_completion"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default="DriveAnswer_Track_A_Annotated_Review",
    )

    parser.add_argument(
        "--archive-old-package",
        action="store_true",
    )

    parser.add_argument(
        "--original-mode",
        choices=["copy", "symlink"],
        default="symlink",
    )

    args = parser.parse_args()

    development_dir = Path(
        args.development_dir
    ).expanduser().resolve()

    nuscenes_root = Path(
        args.nuscenes_root
    ).expanduser().resolve()

    graph_dir = Path(
        args.graph_dir
    ).expanduser().resolve()

    project_root = Path(
        args.project_root
    ).expanduser().resolve()

    output_dir = Path(
        args.output_dir
    ).expanduser().resolve()

    if args.archive_old_package:
        old_package = (
            project_root
            / "DriveAnswer_Track_A_Review_Package"
        )

        old_backup = (
            project_root
            / "DriveAnswer_Track_A_Review_Package_raw_backup"
        )

        if old_package.exists() and not old_backup.exists():
            old_package.rename(old_backup)

            print(
                f"Archived old package:\n{old_backup}"
            )

    if output_dir.exists():
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    review_files_dir = output_dir / "review_files"

    input_files = [
        development_dir
        / "layer4_primary_10_annotations_final.jsonl",
        development_dir
        / "layer4_backup_5_annotations_final.jsonl",
    ]

    records = []

    for input_file in input_files:
        if not input_file.exists():
            raise FileNotFoundError(
                f"Missing input JSONL:\n{input_file}"
            )

        records.extend(load_jsonl(input_file))

    cases = []
    audit_cases = []
    manifest_cases = []

    total_images = 0
    total_images_with_projection = 0

    family_rank = {
        family: index
        for index, family in enumerate(FAMILY_ORDER)
    }

    records.sort(
        key=lambda record: (
            family_rank.get(
                record.get("question_family"),
                999,
            ),
            0
            if "PRIMARY" in str(
                record.get("development_case_id", "")
            )
            else 1,
            str(record.get("development_case_id", "")),
        )
    )

    for record in records:
        case_id = record.get("development_case_id")
        family = record.get("question_family")

        if not case_id:
            raise RuntimeError(
                "A development record is missing development_case_id."
            )

        if family not in FAMILY_NAMES:
            raise RuntimeError(
                f"Unsupported family in {case_id}: {family}"
            )

        role_value = record.get("selection_role")

        if role_value is None or not str(role_value).strip():
            role = (
                "BACKUP"
                if "BACKUP" in case_id
                else "PRIMARY"
            )
        else:
            role = str(role_value)

        case_dir = review_files_dir / safe_name(case_id)
        originals_dir = case_dir / "originals"
        overlays_dir = case_dir / "overlays"

        case_dir.mkdir(parents=True, exist_ok=True)

        graph_path = find_graph_path(
            record,
            graph_dir,
            project_root,
        )

        graph = None
        graph_relative_path = None

        if graph_path and graph_path.exists():
            graph = load_json(graph_path)

            packaged_graph = case_dir / "graph.json"

            shutil.copy2(
                graph_path,
                packaged_graph,
            )

            graph_relative_path = str(
                packaged_graph.relative_to(output_dir)
            )

        endpoints = extract_case_endpoint_ids(record)

        nodes = {
            "Entity A": (
                find_graph_node(
                    graph,
                    endpoints.get("entity_a"),
                )
                if graph
                else None
            ),
            "Entity B": (
                find_graph_node(
                    graph,
                    endpoints.get("entity_b"),
                )
                if graph
                else None
            ),
            "Target": (
                find_graph_node(
                    graph,
                    endpoints.get("target"),
                )
                if graph
                else None
            ),
        }

        if family in [
            "QF_SPATIAL_RELATION",
            "QF_TEMPORAL_RELATION_CHANGE",
        ]:
            required_labels = ["Entity A", "Entity B"]
        else:
            required_labels = ["Target"]

        endpoint_status_parts = []

        for label in required_labels:
            endpoint_id = (
                endpoints.get("entity_a")
                if label == "Entity A"
                else endpoints.get("entity_b")
                if label == "Entity B"
                else endpoints.get("target")
            )

            if not endpoint_id:
                endpoint_status_parts.append(
                    f"{label}: ID MISSING"
                )
            elif nodes[label] is None:
                endpoint_status_parts.append(
                    f"{label}: NODE NOT FOUND"
                )
            else:
                endpoint_status_parts.append(
                    f"{label}: RESOLVED"
                )

        endpoint_status = " | ".join(
            endpoint_status_parts
        )

        provisional_label = first_nonempty(
            record,
            [
                ("provisional_target_label",),
                ("target_label",),
                ("answer",),
                ("source_candidate", "label"),
                ("source_candidate", "relation"),
                ("source_candidate", "motion_state"),
                ("source_candidate", "transition_label"),
            ],
        )

        semantic_signature = first_nonempty(
            record,
            [
                ("semantic_signature",),
                ("source_candidate", "semantic_signature"),
                ("source_candidate", "relation_signature"),
                ("question_instance", "semantic_signature"),
            ],
        )

        distance_bucket = first_nonempty(
            record,
            [
                ("distance_bucket",),
                ("source_candidate", "distance_bucket"),
                ("question_instance", "distance_bucket"),
            ],
        )

        evidence_route = first_nonempty(
            record,
            [
                ("evidence_route",),
                (
                    "source_candidate",
                    "development_evidence_route",
                ),
                (
                    "manual_review_material",
                    "spatial_evidence_policy",
                    "evidence_route",
                ),
                (
                    "manual_review_material",
                    "evidence_route",
                ),
            ],
        )

        image_records = collect_image_records(
            record,
            nuscenes_root,
        )

        case_images = []
        verified_projection_total = 0
        required_projection_total = 0
        images_with_projection = 0

        for image_index, image_record in enumerate(
            image_records,
            start=1,
        ):
            source_path = image_record["path"]

            if not source_path.exists():
                case_images.append(
                    {
                        "source_path": str(source_path),
                        "status": "SOURCE_IMAGE_MISSING",
                    }
                )

                continue

            suffix = source_path.suffix.lower() or ".jpg"

            original_destination = (
                originals_dir
                / f"original_{image_index:02d}{suffix}"
            )

            copy_or_symlink(
                source_path,
                original_destination,
                args.original_mode,
            )

            overlay_destination = (
                overlays_dir
                / f"overlay_{image_index:02d}.jpg"
            )

            projection_entries = []

            for label in required_labels:
                endpoint_id = (
                    endpoints.get("entity_a")
                    if label == "Entity A"
                    else endpoints.get("entity_b")
                    if label == "Entity B"
                    else endpoints.get("target")
                )

                projection = find_projection_from_case(
                    record,
                    endpoint_id,
                    image_record,
                )

                # Fall back to graph-node observations only when the
                # annotation-ready Layer-4 material has no matching record.
                if projection is None:
                    projection = find_projection_for_image(
                        nodes[label],
                        image_record,
                    )

                projection_entries.append(
                    {
                        "label": label,
                        "entity_id": endpoint_id,
                        "projection": projection,
                    }
                )

            required_count = len(required_labels)
            verified_count = sum(
                entry["projection"] is not None
                for entry in projection_entries
            )

            required_projection_total += required_count
            verified_projection_total += verified_count

            if verified_count > 0:
                images_with_projection += 1

            create_overlay(
                source_path=source_path,
                destination_path=overlay_destination,
                family=family,
                case_id=case_id,
                image_record=image_record,
                projection_entries=projection_entries,
                provisional_label=str(
                    provisional_label or ""
                ),
            )

            role = image_record.get("role")
            camera = (
                image_record.get("camera")
                or "UNKNOWN_CAMERA"
            )

            if role:
                link_label = (
                    f"{role} — {camera}"
                )
            else:
                link_label = (
                    f"Frame {image_index:02d} — {camera}"
                )

            case_images.append(
                {
                    "source_path": str(source_path),
                    "camera": camera,
                    "role": role,
                    "sequence_index": image_index,
                    "link_label": link_label,
                    "original_relative_path": str(
                        original_destination.relative_to(
                            output_dir
                        )
                    ),
                    "overlay_relative_path": str(
                        overlay_destination.relative_to(
                            output_dir
                        )
                    ),
                    "required_projection_count": (
                        required_count
                    ),
                    "verified_projection_count": (
                        verified_count
                    ),
                    "projection_entries": [
                        {
                            "label": entry["label"],
                            "entity_id": entry["entity_id"],
                            "found": (
                                entry["projection"] is not None
                            ),
                            "bbox": (
                                entry["projection"]["bbox"]
                                if entry["projection"]
                                else None
                            ),
                            "match_score": (
                                entry["projection"]["score"]
                                if entry["projection"]
                                else None
                            ),
                        }
                        for entry in projection_entries
                    ],
                    "status": (
                        "PASS"
                        if verified_count == required_count
                        else "CHECK"
                    ),
                }
            )

        total_images += len(
            [
                image
                for image in case_images
                if image.get("overlay_relative_path")
            ]
        )

        total_images_with_projection += images_with_projection

        endpoint_ok = all(
            "RESOLVED" in part
            for part in endpoint_status_parts
        )

        image_ok = (
            len(case_images) > 0
            and required_projection_total > 0
            and verified_projection_total
            == required_projection_total
        )

        case_status = (
            "PASS"
            if endpoint_ok and image_ok
            else "CHECK"
        )

        case_record = {
            "development_case_id": case_id,
            "question_family": family,
            "selection_role": str(role or ("BACKUP" if "BACKUP" in case_id else "PRIMARY")),
            "provisional_label": str(
                provisional_label or ""
            ),
            "semantic_signature": str(
                semantic_signature or ""
            ),
            "distance_bucket": str(
                distance_bucket or ""
            ),
            "evidence_route": str(
                evidence_route or ""
            ),
            "endpoints": endpoints,
            "endpoint_status": endpoint_status,
            "graph_source_path": (
                str(graph_path)
                if graph_path
                else None
            ),
            "graph_relative_path": graph_relative_path,
            "images": [
                image
                for image in case_images
                if image.get("overlay_relative_path")
            ],
            "status": case_status,
        }

        cases.append(case_record)

        audit_cases.append(
            {
                "development_case_id": case_id,
                "question_family": family,
                "selection_role": str(role or ("BACKUP" if "BACKUP" in case_id else "PRIMARY")),
                "endpoint_status": endpoint_status,
                "image_count": len(
                    case_record["images"]
                ),
                "images_with_projection": (
                    images_with_projection
                ),
                "required_projection_total": (
                    required_projection_total
                ),
                "verified_projection_total": (
                    verified_projection_total
                ),
                "status": case_status,
            }
        )

        manifest_cases.append(case_record)

    audit = {
        "package_root": str(output_dir),
        "case_count": len(cases),
        "image_count": total_images,
        "images_with_projection": (
            total_images_with_projection
        ),
        "check_case_count": sum(
            case["status"] != "PASS"
            for case in audit_cases
        ),
        "cases": audit_cases,
    }

    html_text = build_html(cases, audit)

    html_path = (
        output_dir
        / "DriveAnswer_Track_A_Annotated_Review.html"
    )

    html_path.write_text(
        html_text,
        encoding="utf-8",
    )

    manifest_path = (
        output_dir
        / "annotation_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            {
                "cases": manifest_cases,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    audit_json_path = (
        output_dir
        / "package_audit.json"
    )

    audit_json_path.write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    audit_csv_path = (
        output_dir
        / "package_audit.csv"
    )

    with audit_csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        fieldnames = [
            "development_case_id",
            "question_family",
            "selection_role",
            "endpoint_status",
            "image_count",
            "images_with_projection",
            "required_projection_total",
            "verified_projection_total",
            "status",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(audit_cases)

    print()
    print("Annotated review package created:")
    print(output_dir)

    print()
    print("Summary:")
    print(json.dumps(audit, indent=2))

    print()
    print("Open notebook:")
    print(f'open "{html_path}"')


if __name__ == "__main__":
    main()
