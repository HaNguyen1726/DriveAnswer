import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


FAMILIES = [
    "QF_SPATIAL_RELATION",
    "QF_MAP_RELATION",
    "QF_MOTION_STATE",
    "QF_TEMPORAL_RELATION_CHANGE",
    "QF_CROSS_VIEW_RECOVERY",
]

PRIMARY_PER_FAMILY = 2
BACKUP_PER_FAMILY = 1

SUPPORTED_WITHOUT_CYCLISTS = {
    "MOTOR_VEHICLE",
    "MOTORCYCLIST",
    "PEDESTRIAN",
}

SUPPORTED_WITH_CYCLISTS = {
    "MOTOR_VEHICLE",
    "MOTORCYCLIST",
    "PEDESTRIAN",
    "CYCLIST",
}

SPATIAL_PRIMARY_RELATIONS = {
    "near",
    "ahead_of",
    "behind",
    "left_of",
    "right_of",
    "in_ego_lane",
}

SPATIAL_BACKUP_RELATIONS = {
    "same_lane_as",
}

MAP_PRIMARY_PRIORITIES = {
    ("inside", "ped_crossing"): 10,
    ("inside", "walkway"): 9,
    ("inside", "lane"): 8,
    ("near_map_element", "ped_crossing"): 9,
    ("near_map_element", "walkway"): 8,
    ("assigned_to_lane", "lane"): 7,
    ("inside", "road_segment"): 4,
}

MOTION_PRIMARY_STATES = {
    "MOVING_TOWARD": 10,
    "MOVING_AWAY": 9,
    "STATIONARY": 7,
    "MOVING": 3,
}

TEMPORAL_PRIMARY_LABELS = {
    "ENTERED_NEAR": 10,
    "LEFT_NEAR": 10,
    "ENTERED_AHEAD_OF": 9,
    "LEFT_AHEAD_OF": 9,
    "ENTERED_BEHIND": 8,
    "LEFT_BEHIND": 8,
    "ENTERED_LEFT_OF": 8,
    "ENTERED_RIGHT_OF": 8,
    "LEFT_LEFT_OF": 7,
    "LEFT_RIGHT_OF": 7,
    "APPROACHING": 6,
    "SEPARATING": 6,
}


def load_json(path):
    with Path(path).open() as f:
        return json.load(f)


def load_jsonl(path):
    with Path(path).open() as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON on line {line_number} "
                    f"of {path}: {exc}"
                ) from exc


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w") as f:
        json.dump(data, f, indent=2)


def save_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def first_present(mapping, keys, default=None):
    if not isinstance(mapping, dict):
        return default

    for key in keys:
        value = mapping.get(key)

        if value is not None:
            return value

    return default


def node_id(node):
    return first_present(
        node,
        ["id", "node_id", "token"],
    )


def node_type(node):
    return first_present(
        node,
        ["node_type", "type"],
    )


def relation_of(edge):
    return first_present(
        edge,
        ["relation", "edge_type", "type", "label"],
    )


def source_of(edge):
    return first_present(
        edge,
        ["source", "src", "from"],
    )


def target_of(edge):
    return first_present(
        edge,
        ["target", "dst", "to"],
    )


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


def normalize_map_layer(value):
    value = str(value or "").lower().strip()

    aliases = {
        "pedestrian_crossing": "ped_crossing",
        "pedestrian crossing": "ped_crossing",
        "ped crossing": "ped_crossing",
        "road segment": "road_segment",
        "lane connector": "lane_connector",
    }

    return aliases.get(value, value)


def build_graph_index(graph_dir):
    result = {}

    for path in sorted(Path(graph_dir).glob("*.json")):
        graph = load_json(path)

        graph_id = str(
            graph.get("graph_id")
            or graph.get("id")
            or path.stem
        )

        result[graph_id] = path

    return result


def build_graph_indexes(graph):
    nodes = {}
    edges_by_id = {}
    observations_by_agent = defaultdict(list)
    frames_by_id = {}
    states_by_instance = defaultdict(list)

    for node in graph.get("nodes", []):
        identifier = node_id(node)

        if identifier is not None:
            nodes[str(identifier)] = node

        if node_type(node) == "CameraFrame":
            frames_by_id[str(identifier)] = node

        if node_type(node) == "AgentState":
            instance_token = node.get("instance_token")

            if instance_token:
                states_by_instance[
                    str(instance_token)
                ].append(node)

    for edge_index, edge in enumerate(
        graph.get("edges", [])
    ):
        edge_id = edge.get("id")

        if edge_id:
            edges_by_id[str(edge_id)] = edge

        relation = relation_of(edge)

        if relation in {
            "observed_in",
            "partially_observed_in",
            "cross_view_observed_in",
            "temporally_observed_in",
        }:
            source = str(source_of(edge))

            observations_by_agent[source].append(
                {
                    "edge_index": edge_index,
                    "edge": edge,
                }
            )

    return {
        "nodes": nodes,
        "edges_by_id": edges_by_id,
        "observations_by_agent":
            observations_by_agent,
        "frames_by_id": frames_by_id,
        "states_by_instance": states_by_instance,
    }


def candidate_label(record):
    family = record.get("question_family")
    fact = record.get("world_truth_fact", {})
    difficulty = record.get(
        "difficulty_attributes",
        {},
    )

    if family == "QF_CROSS_VIEW_RECOVERY":
        return "RECOVERABLE"

    return (
        fact.get("relation")
        or fact.get("motion_state")
        or fact.get("temporal_change_type")
        or difficulty.get("relation")
        or difficulty.get("motion_state")
        or "UNLABELED"
    )


def candidate_distance(record):
    difficulty = record.get(
        "difficulty_attributes",
        {},
    )
    refinement = record.get(
        "refinement_details",
        {},
    )

    values = []

    for source in [difficulty, refinement]:
        for key in [
            "distance_m",
            "distance_t0_m",
            "distance_t1_m",
        ]:
            value = source.get(key)

            if isinstance(value, (int, float)):
                values.append(float(value))

    if not values:
        return None

    return sum(values) / len(values)


def distance_bucket(distance):
    if distance is None:
        return "UNKNOWN"

    if distance < 10:
        return "NEAR"

    if distance < 20:
        return "MID"

    if distance < 30:
        return "FAR"

    return "VERY_FAR"


def candidate_semantic_groups(record):
    difficulty = record.get(
        "difficulty_attributes",
        {},
    )

    values = {
        difficulty.get("semantic_group"),
        difficulty.get("entity_group"),
        difficulty.get("endpoint_a_group"),
        difficulty.get("endpoint_b_group"),
    }

    return {
        value
        for value in values
        if value
    }


def candidate_semantic_signature(record):
    difficulty = record.get(
        "difficulty_attributes",
        {},
    )

    group_a = difficulty.get("endpoint_a_group")
    group_b = difficulty.get("endpoint_b_group")

    if group_a or group_b:
        return f"{group_a}->{group_b}"

    return (
        difficulty.get("semantic_group")
        or difficulty.get("entity_group")
        or difficulty.get("category")
        or "UNKNOWN"
    )


def references_cyclist(record):
    groups = candidate_semantic_groups(record)

    if "CYCLIST" in groups:
        return True

    difficulty = record.get(
        "difficulty_attributes",
        {},
    )

    categories = [
        difficulty.get("category"),
        record.get(
            "world_truth_fact",
            {},
        ).get("entity_category"),
    ]

    return any(
        category == "vehicle.bicycle"
        for category in categories
    )


def get_candidate_node_ids(record):
    candidate_ids = record.get(
        "candidate_ids",
        {},
    )

    result = []

    for field in [
        "source_node_id",
        "target_node_id",
        "entity_node_id",
        "map_node_id",
        "track_node_id",
        "agent_state_id",
        "endpoint_a_track_id",
        "endpoint_b_track_id",
        "observation_configuration_id",
    ]:
        value = candidate_ids.get(field)

        if value is not None:
            result.append(str(value))

    return result


def compact_node(node):
    if not node:
        return None

    output = {
        "id": node_id(node),
        "node_type": node_type(node),
    }

    for key in [
        "token",
        "sample_token",
        "instance_token",
        "category",
        "entity_role",
        "visibility_token",
        "visible_cameras",
        "outside_view_cameras",
        "ego_relative",
        "motion_state",
        "motion_metrics",
        "map_layer",
        "configuration_type",
        "frame_ids",
        "camera",
        "filename",
        "width",
        "height",
        "timestamp",
    ]:
        if key in node:
            output[key] = node[key]

    return output


def compact_observation(edge, frame_node=None):
    result = {
        "edge_id": edge.get("id"),
        "relation": relation_of(edge),
        "source": source_of(edge),
        "target": target_of(edge),
        "support_mechanism":
            edge.get("support_mechanism"),
        "observability":
            edge.get("observability"),
        "verification_status":
            edge.get("verification_status"),
    }

    for key in [
        "failure_cause",
        "bbox_2d",
        "bbox_2d_unclipped",
        "pixel_width",
        "pixel_height",
        "visible_fraction_estimate",
        "boundary_clipped",
        "clipped_sides",
        "supporting_frames",
        "supporting_state_ids",
    ]:
        if key in edge:
            result[key] = edge[key]

    if frame_node:
        result["camera"] = frame_node.get("camera")
        result["filename"] = frame_node.get("filename")
        result["frame_id"] = node_id(frame_node)
        result["frame_width"] = frame_node.get("width")
        result["frame_height"] = frame_node.get("height")

    return result


def collect_visual_review_context(
    record,
    graph,
    indexes,
):
    nodes = indexes["nodes"]
    frames = indexes["frames_by_id"]
    observations = indexes[
        "observations_by_agent"
    ]

    referenced_nodes = {}

    for identifier in get_candidate_node_ids(record):
        node = nodes.get(identifier)

        if node:
            referenced_nodes[identifier] = compact_node(
                node
            )

    observation_records = []
    image_files = set()
    camera_names = set()

    agent_state_ids = [
        identifier
        for identifier, node
        in referenced_nodes.items()
        if node.get("node_type") == "AgentState"
    ]

    candidate_ids = record.get(
        "candidate_ids",
        {},
    )

    explicit_agent = candidate_ids.get(
        "agent_state_id"
    )

    if explicit_agent:
        agent_state_ids.append(str(explicit_agent))

    for agent_id in sorted(set(agent_state_ids)):
        for observation in observations.get(
            agent_id,
            [],
        ):
            edge = observation["edge"]
            target_id = str(target_of(edge))
            frame_node = frames.get(target_id)

            compact = compact_observation(
                edge,
                frame_node,
            )

            observation_records.append(compact)

            if frame_node:
                filename = frame_node.get("filename")
                camera = frame_node.get("camera")

                if filename:
                    image_files.add(filename)

                if camera:
                    camera_names.add(camera)

            for supporting_frame_id in (
                edge.get("supporting_frames")
                or []
            ):
                supporting_frame = frames.get(
                    str(supporting_frame_id)
                )

                if supporting_frame:
                    filename = supporting_frame.get(
                        "filename"
                    )
                    camera = supporting_frame.get(
                        "camera"
                    )

                    if filename:
                        image_files.add(filename)

                    if camera:
                        camera_names.add(camera)

    explicit_supporting_frames = (
        candidate_ids.get("supporting_frame_ids")
        or []
    )

    for frame_id in explicit_supporting_frames:
        frame = frames.get(str(frame_id))

        if not frame:
            continue

        filename = frame.get("filename")
        camera = frame.get("camera")

        if filename:
            image_files.add(filename)

        if camera:
            camera_names.add(camera)

    return {
        "referenced_nodes": referenced_nodes,
        "observation_records":
            observation_records,
        "image_filenames": sorted(image_files),
        "camera_names": sorted(camera_names),
    }


def map_layer(record):
    fact = record.get("world_truth_fact", {})
    difficulty = record.get(
        "difficulty_attributes",
        {},
    )
    refinement = record.get(
        "refinement_details",
        {},
    )

    return normalize_map_layer(
        fact.get("map_layer")
        or difficulty.get("map_layer")
        or refinement.get("map_layer")
    )


def preliminary_quality_filter(
    record,
    include_cyclists,
):
    family = record.get("question_family")
    label = candidate_label(record)
    distance = candidate_distance(record)
    difficulty = record.get(
        "difficulty_attributes",
        {},
    )

    if not include_cyclists and references_cyclist(record):
        return False, "CYCLIST_EXCLUDED"

    if family == "QF_SPATIAL_RELATION":
        if label not in (
            SPATIAL_PRIMARY_RELATIONS
            | SPATIAL_BACKUP_RELATIONS
        ):
            return False, "UNSUPPORTED_SPATIAL_LABEL"

        if distance is not None and distance > 30:
            return False, "SPATIAL_TOO_DISTANT"

    elif family == "QF_MAP_RELATION":
        layer = map_layer(record)

        if layer in {"", "lane_connector"}:
            return False, "UNSUITABLE_MAP_LAYER"

    elif family == "QF_MOTION_STATE":
        if label not in MOTION_PRIMARY_STATES:
            return False, "UNSUPPORTED_MOTION_STATE"

    elif family == "QF_TEMPORAL_RELATION_CHANGE":
        if label not in TEMPORAL_PRIMARY_LABELS:
            return False, "UNSUPPORTED_TEMPORAL_LABEL"

        if distance is not None and distance > 35:
            return False, "TEMPORAL_TOO_DISTANT"

    elif family == "QF_CROSS_VIEW_RECOVERY":
        supporting_count = difficulty.get(
            "supporting_camera_count",
            0,
        )

        if supporting_count < 1:
            return False, "NO_SUPPORTING_CAMERA"

    return True, None


def base_quality_score(record):
    family = record["question_family"]
    label = candidate_label(record)
    distance = candidate_distance(record)
    difficulty = record.get(
        "difficulty_attributes",
        {},
    )

    score = 0.0
    reasons = []

    if family == "QF_SPATIAL_RELATION":
        if label in SPATIAL_PRIMARY_RELATIONS:
            score += 10
            reasons.append("clear spatial relation")
        elif label == "same_lane_as":
            score += 3
            reasons.append(
                "lane relation reserved as backup"
            )

        if label == "near":
            score += 2

        if distance is not None:
            if distance < 15:
                score += 5
                reasons.append("close spatial pair")
            elif distance < 25:
                score += 3
            else:
                score += 1

    elif family == "QF_MAP_RELATION":
        layer = map_layer(record)
        relation = record.get(
            "world_truth_fact",
            {},
        ).get("relation")

        priority = MAP_PRIMARY_PRIORITIES.get(
            (relation, layer),
            2,
        )

        score += priority
        reasons.append(
            f"{relation} relation with {layer}"
        )

        if layer == "ped_crossing":
            score += 4
            reasons.append(
                "decision-relevant crossing"
            )

        if (
            relation == "inside"
            and layer in {
                "ped_crossing",
                "walkway",
            }
        ):
            score += 3

    elif family == "QF_MOTION_STATE":
        score += MOTION_PRIMARY_STATES.get(
            label,
            0,
        )
        reasons.append(f"motion state {label}")

        duration = difficulty.get("duration_s")
        displacement = difficulty.get(
            "displacement_m"
        )

        if isinstance(duration, (int, float)):
            if duration >= 1.5:
                score += 2
                reasons.append(
                    "adequate temporal duration"
                )

        if isinstance(displacement, (int, float)):
            if label != "STATIONARY" and displacement >= 1:
                score += 2
                reasons.append(
                    "clear displacement"
                )

    elif family == "QF_TEMPORAL_RELATION_CHANGE":
        score += TEMPORAL_PRIMARY_LABELS.get(
            label,
            0,
        )
        reasons.append(
            f"temporal transition {label}"
        )

        if distance is not None:
            if distance < 15:
                score += 4
                reasons.append(
                    "close temporal interaction"
                )
            elif distance < 25:
                score += 3
            elif distance < 35:
                score += 1

        if label not in {
            "APPROACHING",
            "SEPARATING",
        }:
            score += 2
            reasons.append(
                "explicit entered/left transition"
            )

    elif family == "QF_CROSS_VIEW_RECOVERY":
        supporting_count = difficulty.get(
            "supporting_camera_count",
            0,
        )
        visibility_token = str(
            difficulty.get("visibility_token")
            or ""
        )
        anchor_camera = difficulty.get(
            "anchor_camera"
        )

        score += 8

        if supporting_count >= 2:
            score += 4
            reasons.append(
                "multiple supporting cameras"
            )

        if anchor_camera == "CAM_FRONT":
            score += 2
            reasons.append(
                "front-camera matched contrast"
            )

        if visibility_token in {"2", "3", "4"}:
            score += 2
            reasons.append(
                "reasonable dataset visibility"
            )

        if distance is not None:
            if distance < 25:
                score += 3
            elif distance < 35:
                score += 1

    semantic = candidate_semantic_signature(record)

    if "PEDESTRIAN" in semantic:
        score += 2
        reasons.append(
            "pedestrian-relevant example"
        )

    if record.get("review_required"):
        score -= 0.5

    return score, reasons


def choose_diverse_cases(
    records,
    primary_target,
    backup_target,
    rng,
):
    records = list(records)
    rng.shuffle(records)

    selected_primary = []
    selected_backup = []

    used_graphs = set()
    used_labels = set()
    used_semantics = set()

    while records and len(selected_primary) < primary_target:
        scored = []

        for record in records:
            score = record["_quality_score"]
            label = candidate_label(record)
            semantic = candidate_semantic_signature(
                record
            )
            graph_id = str(record.get("graph_id"))

            if graph_id not in used_graphs:
                score += 4

            if label not in used_labels:
                score += 3

            if semantic not in used_semantics:
                score += 2

            if (
                record["question_family"]
                == "QF_SPATIAL_RELATION"
                and label == "same_lane_as"
            ):
                score -= 8

            if (
                record["question_family"]
                == "QF_MOTION_STATE"
                and label == "MOVING"
            ):
                score -= 5

            scored.append(
                (
                    score,
                    rng.random(),
                    record,
                )
            )

        scored.sort(
            key=lambda item: (
                item[0],
                item[1],
            ),
            reverse=True,
        )

        selected = scored[0][2]
        records.remove(selected)
        selected_primary.append(selected)

        used_graphs.add(
            str(selected.get("graph_id"))
        )
        used_labels.add(
            candidate_label(selected)
        )
        used_semantics.add(
            candidate_semantic_signature(
                selected
            )
        )

    while records and len(selected_backup) < backup_target:
        records.sort(
            key=lambda item: item["_quality_score"],
            reverse=True,
        )

        selected_backup.append(records.pop(0))

    return selected_primary, selected_backup


def provisional_question(record):
    family = record["question_family"]
    label = candidate_label(record)
    fact = record.get("world_truth_fact", {})
    difficulty = record.get(
        "difficulty_attributes",
        {},
    )

    if family == "QF_SPATIAL_RELATION":
        return (
            "What is the spatial relation between "
            "the two grounded road users?"
        )

    if family == "QF_MAP_RELATION":
        layer = map_layer(record).replace(
            "_",
            " ",
        )

        return (
            "What is the relation between the "
            f"grounded road user and the {layer}?"
        )

    if family == "QF_MOTION_STATE":
        return (
            "What is the motion state of the "
            "grounded road user across the sequence?"
        )

    if family == "QF_TEMPORAL_RELATION_CHANGE":
        return (
            "How does the spatial relation between "
            "the two grounded road users change "
            "across the temporal interval?"
        )

    if family == "QF_CROSS_VIEW_RECOVERY":
        anchor = difficulty.get(
            "anchor_camera",
            "anchor camera",
        )

        return (
            "Can the grounded road user be recovered "
            "from synchronized alternative views when "
            f"it is unavailable in {anchor}?"
        )

    return "Write the benchmark question."


def required_evidence_units(record):
    family = record["question_family"]

    templates = {
        "QF_SPATIAL_RELATION": [
            "Ground the first road user.",
            "Ground the second road user.",
            "Establish their relative spatial arrangement.",
        ],
        "QF_MAP_RELATION": [
            "Ground the road user.",
            "Locate the relevant map element.",
            "Establish the road-user-to-map relation.",
        ],
        "QF_MOTION_STATE": [
            "Track the same road user across time.",
            "Observe enough temporal change or persistence "
            "to determine its motion state.",
        ],
        "QF_TEMPORAL_RELATION_CHANGE": [
            "Ground both road users at the first time point.",
            "Ground both road users at the second time point.",
            "Establish the relation at both times and "
            "determine how it changed.",
        ],
        "QF_CROSS_VIEW_RECOVERY": [
            "Confirm that the target is unsupported in "
            "the selected anchor camera.",
            "Ground the same target in an alternative "
            "synchronized camera.",
            "Verify cross-view identity correspondence.",
        ],
    }

    return [
        {
            "evidence_unit_id": f"REU_{index:02d}",
            "description": description,
            "mandatory": True,
            "support_state": None,
            "annotator_verified": False,
        }
        for index, description in enumerate(
            templates.get(family, []),
            start=1,
        )
    ]


def build_annotation_case(
    case_id,
    selection_role,
    record,
    graph_path,
    graph,
    indexes,
):
    review_context = collect_visual_review_context(
        record,
        graph,
        indexes,
    )

    label = candidate_label(record)
    distance = candidate_distance(record)

    source_candidate = {
        key: value
        for key, value in record.items()
        if not key.startswith("_")
    }

    return {
        "development_case_id": case_id,
        "selection_role": selection_role,
        "annotation_status": "UNANNOTATED",
        "question_family":
            record["question_family"],
        "provisional_target_label": label,
        "selection_quality": {
            "score": record["_quality_score"],
            "reasons":
                record["_quality_reasons"],
            "distance_m": distance,
            "distance_bucket":
                distance_bucket(distance),
            "semantic_signature":
                candidate_semantic_signature(record),
        },
        "source_candidate": source_candidate,
        "scene_context": {
            "graph_id": record.get("graph_id"),
            "graph_path": str(graph_path),
            "scene_token":
                graph.get("scene_token"),
            "scene_name":
                graph.get("scene_name"),
            "location":
                graph.get("location"),
            "anchor_sample_token":
                graph.get("anchor_sample_token"),
        },
        "manual_review_material": {
            **review_context,
            "review_instructions": [
                "Open the listed image files.",
                "Confirm that the grounded entities are "
                "visually identifiable.",
                "Confirm that the world-truth relation "
                "matches the visible evidence.",
                "For cross-view cases, verify that the "
                "target is absent from the anchor camera "
                "and recognizable in a supporting camera.",
                "Correct any provisional evidence or "
                "sufficiency labels.",
            ],
        },
        "layer4_annotation": {
            "question_text":
                provisional_question(record),
            "question_text_verified": False,
            "grounded_entity_ids": [],
            "grounded_relation_ids": [],
            "reference_answer": label,
            "reference_answer_verified": False,
            "required_evidence_units":
                required_evidence_units(record),
            "observation_configurations": [],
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

    parser.add_argument(
        "--candidate-file",
        default=(
            "driveanswer_question_family_eligibility/"
            "refined_five_family_candidates.jsonl"
        ),
    )

    parser.add_argument(
        "--graph-dir",
        default=(
            "../driveanswer_stage1_v2_world_truth_temporal/"
            "graphs"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=(
            "driveanswer_layer4_development_set"
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--include-cyclists",
        action="store_true",
        help=(
            "Include vehicle.bicycle candidates. "
            "Default behavior excludes them."
        ),
    )

    args = parser.parse_args()

    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graph_index = build_graph_index(
        args.graph_dir
    )

    candidates_by_family = defaultdict(list)
    filter_reasons = Counter()

    for record in load_jsonl(args.candidate_file):
        family = record.get("question_family")

        if family not in FAMILIES:
            continue

        keep, reason = preliminary_quality_filter(
            record,
            args.include_cyclists,
        )

        if not keep:
            filter_reasons[
                f"{family}:{reason}"
            ] += 1
            continue

        score, reasons = base_quality_score(record)

        record["_quality_score"] = score
        record["_quality_reasons"] = reasons

        candidates_by_family[family].append(record)

    primary_records = []
    backup_records = []

    for family in FAMILIES:
        available = candidates_by_family[family]

        if len(available) < (
            PRIMARY_PER_FAMILY
            + BACKUP_PER_FAMILY
        ):
            raise RuntimeError(
                f"Not enough candidates for {family}: "
                f"{len(available)} available."
            )

        primary, backup = choose_diverse_cases(
            records=available,
            primary_target=PRIMARY_PER_FAMILY,
            backup_target=BACKUP_PER_FAMILY,
            rng=rng,
        )

        primary_records.extend(primary)
        backup_records.extend(backup)

    annotation_cases = []
    manifest = []
    family_primary_counter = Counter()
    family_backup_counter = Counter()

    all_selected = [
        ("PRIMARY", record)
        for record in primary_records
    ] + [
        ("BACKUP", record)
        for record in backup_records
    ]

    for role, record in all_selected:
        family = record["question_family"]

        if role == "PRIMARY":
            family_primary_counter[family] += 1
            number = family_primary_counter[family]
            suffix = "PRIMARY"
        else:
            family_backup_counter[family] += 1
            number = family_backup_counter[family]
            suffix = "BACKUP"

        short_family = family.replace("QF_", "")

        case_id = (
            f"DEV_{short_family}_"
            f"{suffix}_{number:02d}"
        )

        graph_id = str(record.get("graph_id"))
        graph_path = graph_index.get(graph_id)

        if graph_path is None:
            raise RuntimeError(
                f"Graph not found: {graph_id}"
            )

        graph = load_json(graph_path)
        indexes = build_graph_indexes(graph)

        annotation_case = build_annotation_case(
            case_id=case_id,
            selection_role=role,
            record=record,
            graph_path=graph_path,
            graph=graph,
            indexes=indexes,
        )

        annotation_cases.append(annotation_case)

        manifest.append(
            {
                "development_case_id": case_id,
                "selection_role": role,
                "question_family": family,
                "graph_id": graph_id,
                "label": candidate_label(record),
                "semantic_signature":
                    candidate_semantic_signature(record),
                "distance_m":
                    candidate_distance(record),
                "distance_bucket":
                    distance_bucket(
                        candidate_distance(record)
                    ),
                "quality_score":
                    record["_quality_score"],
                "quality_reasons":
                    record["_quality_reasons"],
                "review_required":
                    record.get(
                        "review_required",
                        False,
                    ),
                "image_count": len(
                    annotation_case[
                        "manual_review_material"
                    ]["image_filenames"]
                ),
                "image_filenames":
                    annotation_case[
                        "manual_review_material"
                    ]["image_filenames"],
            }
        )

    annotation_cases.sort(
        key=lambda item: (
            0
            if item["selection_role"] == "PRIMARY"
            else 1,
            FAMILIES.index(
                item["question_family"]
            ),
            item["development_case_id"],
        )
    )

    manifest.sort(
        key=lambda item: (
            0
            if item["selection_role"] == "PRIMARY"
            else 1,
            FAMILIES.index(
                item["question_family"]
            ),
            item["development_case_id"],
        )
    )

    primary_cases = [
        record
        for record in annotation_cases
        if record["selection_role"] == "PRIMARY"
    ]

    backup_cases = [
        record
        for record in annotation_cases
        if record["selection_role"] == "BACKUP"
    ]

    save_jsonl(
        output_dir
        / "layer4_primary_10_annotations.jsonl",
        primary_cases,
    )

    save_jsonl(
        output_dir
        / "layer4_backup_5_annotations.jsonl",
        backup_cases,
    )

    save_jsonl(
        output_dir
        / "layer4_development_manifest.jsonl",
        manifest,
    )

    summary = {
        "seed": args.seed,
        "cyclists_included":
            args.include_cyclists,
        "primary_case_count":
            len(primary_cases),
        "backup_case_count":
            len(backup_cases),
        "primary_per_family":
            PRIMARY_PER_FAMILY,
        "backup_per_family":
            BACKUP_PER_FAMILY,
        "automatic_fixes": {
            "cross_view_provisional_label":
                "RECOVERABLE",
            "spatial_distance_source":
                "refinement_details.distance_m",
            "cyclist_policy": (
                "included"
                if args.include_cyclists
                else "excluded"
            ),
            "same_lane_policy":
                "deprioritized to backup",
            "generic_moving_policy":
                "deprioritized",
            "very_far_temporal_policy":
                "excluded above 35 meters",
        },
        "filter_reason_counts":
            dict(filter_reasons),
        "primary_label_distribution":
            dict(
                Counter(
                    case["provisional_target_label"]
                    for case in primary_cases
                )
            ),
        "output_files": {
            "primary_annotations": str(
                output_dir
                / "layer4_primary_10_annotations.jsonl"
            ),
            "backup_annotations": str(
                output_dir
                / "layer4_backup_5_annotations.jsonl"
            ),
            "manifest": str(
                output_dir
                / "layer4_development_manifest.jsonl"
            ),
        },
    }

    save_json(
        output_dir
        / "layer4_development_summary.json",
        summary,
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
