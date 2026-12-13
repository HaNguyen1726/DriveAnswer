import argparse
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path


SUPPORTED_ROAD_USERS = {
    "MOTOR_VEHICLE",
    "MOTORCYCLIST",
    "CYCLIST",
    "PEDESTRIAN",
}

ALLOWED_INSIDE_MAP_LAYERS = {
    "ped_crossing",
    "pedestrian_crossing",
    "walkway",
    "lane",
    "road_segment",
}

ALLOWED_NEAR_MAP_LAYERS = {
    "ped_crossing",
    "pedestrian_crossing",
    "walkway",
}

LANE_LAYERS = {
    "lane",
}

SPATIAL_MAX_DISTANCE_M = 30.0
NEAR_MAX_DISTANCE_M = 15.0


def load_json(path):
    with Path(path).open() as f:
        return json.load(f)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w") as f:
        json.dump(data, f, indent=2)


def write_jsonl_record(handle, record):
    handle.write(json.dumps(record) + "\n")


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
    value = str(value or "").strip().lower()

    replacements = {
        "pedestrian crossing": "pedestrian_crossing",
        "ped crossing": "ped_crossing",
        "lane connector": "lane_connector",
        "road segment": "road_segment",
    }

    return replacements.get(value, value)


def source_identity(node):
    return str(
        first_present(
            node,
            [
                "token",
                "sample_annotation_token",
                "instance_token",
                "source_token",
                "id",
            ],
            "",
        )
    )


def track_identity(node):
    return str(
        first_present(
            node,
            [
                "instance_token",
                "track_id",
                "track_token",
                "token",
                "id",
            ],
            "",
        )
    )


def is_agent_state(node):
    return node_type(node) == "AgentState"


def is_ego_state(node):
    return node_type(node) == "EgoState"


def visible_cameras(node):
    return list(node.get("visible_cameras") or [])


def is_visually_available_candidate(node):
    if not is_agent_state(node):
        return False

    return len(visible_cameras(node)) > 0


def euclidean_distance(a, b):
    if not a or not b:
        return None

    if len(a) < 2 or len(b) < 2:
        return None

    dimensions = min(len(a), len(b), 3)

    return math.sqrt(
        sum(
            (float(a[i]) - float(b[i])) ** 2
            for i in range(dimensions)
        )
    )


def pair_distance_m(source_node, target_node):
    if is_ego_state(source_node) and is_agent_state(target_node):
        return first_present(
            target_node.get("ego_relative", {}),
            ["distance_m"],
        )

    if is_agent_state(source_node) and is_ego_state(target_node):
        return first_present(
            source_node.get("ego_relative", {}),
            ["distance_m"],
        )

    return euclidean_distance(
        source_node.get("translation_global"),
        target_node.get("translation_global"),
    )


def at_anchor_sample(node, anchor_sample_token):
    if not is_agent_state(node):
        return True

    sample_token = node.get("sample_token")

    return (
        sample_token is not None
        and str(sample_token) == str(anchor_sample_token)
    )


def build_graph_path_index(graph_dir):
    index = {}

    for path in sorted(Path(graph_dir).glob("*.json")):
        try:
            graph = load_json(path)
        except Exception:
            continue

        graph_id = str(
            graph.get("graph_id")
            or graph.get("id")
            or path.stem
        )

        index[graph_id] = path

    return index


def build_node_index(graph):
    result = {}

    for node in graph.get("nodes", []):
        identifier = node_id(node)

        if identifier is not None:
            result[str(identifier)] = node

    return result


def infer_map_layer(record, map_node):
    difficulty = record.get("difficulty_attributes", {})
    fact = record.get("world_truth_fact", {})

    value = first_present(
        difficulty,
        ["map_layer", "lane_kind"],
    )

    if value is None:
        value = first_present(
            fact,
            ["map_layer", "lane_kind"],
        )

    if value is None:
        value = first_present(
            map_node,
            [
                "map_layer",
                "layer_name",
                "category",
                "region_type",
                "type",
            ],
        )

    return normalize_map_layer(value)


def rejection(record, reason, details=None):
    output = dict(record)
    output["refinement_status"] = "REJECTED"
    output["refinement_reason"] = reason

    if details:
        output["refinement_details"] = details

    return output


def acceptance(record, dedup_key, details=None):
    output = dict(record)
    output["refinement_status"] = "ACCEPTED"
    output["deduplication_key"] = list(dedup_key)

    if details:
        output["refinement_details"] = details

    return output


def refine_spatial(record, graph, nodes):
    candidate_ids = record.get("candidate_ids", {})

    source_id = str(
        candidate_ids.get("source_node_id", "")
    )
    target_id = str(
        candidate_ids.get("target_node_id", "")
    )

    source_node = nodes.get(source_id)
    target_node = nodes.get(target_id)

    if source_node is None or target_node is None:
        return None, rejection(
            record,
            "MISSING_ENDPOINT_NODE",
        )

    anchor_sample = graph.get("anchor_sample_token")

    if not at_anchor_sample(source_node, anchor_sample):
        return None, rejection(
            record,
            "SOURCE_NOT_AT_ANCHOR_SAMPLE",
        )

    if not at_anchor_sample(target_node, anchor_sample):
        return None, rejection(
            record,
            "TARGET_NOT_AT_ANCHOR_SAMPLE",
        )

    difficulty = record.get("difficulty_attributes", {})
    fact = record.get("world_truth_fact", {})

    relation = (
        difficulty.get("relation")
        or fact.get("relation")
    )

    if difficulty.get("intersection_sensitive"):
        return None, rejection(
            record,
            "INTERSECTION_SENSITIVE",
        )

    if normalize_map_layer(
        difficulty.get("lane_kind")
    ) == "lane_connector":
        return None, rejection(
            record,
            "LANE_CONNECTOR_EXCLUDED",
        )

    visible_agent_count = sum(
        [
            is_visually_available_candidate(source_node),
            is_visually_available_candidate(target_node),
        ]
    )

    if visible_agent_count == 0:
        return None, rejection(
            record,
            "NO_VISIBLE_AGENT_ENDPOINT",
        )

    distance_m = pair_distance_m(
        source_node,
        target_node,
    )

    if distance_m is not None:
        if relation == "near" and distance_m > NEAR_MAX_DISTANCE_M:
            return None, rejection(
                record,
                "NEAR_DISTANCE_EXCEEDS_THRESHOLD",
                {
                    "distance_m": distance_m,
                    "threshold_m": NEAR_MAX_DISTANCE_M,
                },
            )

        if (
            relation != "near"
            and distance_m > SPATIAL_MAX_DISTANCE_M
        ):
            return None, rejection(
                record,
                "SPATIAL_DISTANCE_EXCEEDS_THRESHOLD",
                {
                    "distance_m": distance_m,
                    "threshold_m": SPATIAL_MAX_DISTANCE_M,
                },
            )

    symmetric = relation in {
        "near",
        "same_lane_as",
    }

    source_identity_value = source_identity(source_node)
    target_identity_value = source_identity(target_node)

    if symmetric:
        endpoint_key = tuple(
            sorted(
                [
                    source_identity_value,
                    target_identity_value,
                ]
            )
        )
    else:
        endpoint_key = (
            source_identity_value,
            target_identity_value,
        )

    dedup_key = (
        "QF_SPATIAL_RELATION",
        str(anchor_sample),
        str(relation),
        *endpoint_key,
    )

    accepted = acceptance(
        record,
        dedup_key,
        {
            "anchor_sample_token": anchor_sample,
            "distance_m": distance_m,
            "visible_agent_endpoint_count":
                visible_agent_count,
        },
    )

    return dedup_key, accepted


def refine_map(record, graph, nodes):
    candidate_ids = record.get("candidate_ids", {})

    entity_id = str(
        candidate_ids.get("entity_node_id", "")
    )
    map_id = str(
        candidate_ids.get("map_node_id", "")
    )

    entity_node = nodes.get(entity_id)
    map_node = nodes.get(map_id)

    if entity_node is None or map_node is None:
        return None, rejection(
            record,
            "MISSING_ENTITY_OR_MAP_NODE",
        )

    anchor_sample = graph.get("anchor_sample_token")

    if not at_anchor_sample(entity_node, anchor_sample):
        return None, rejection(
            record,
            "ENTITY_NOT_AT_ANCHOR_SAMPLE",
        )

    if (
        is_agent_state(entity_node)
        and not is_visually_available_candidate(entity_node)
    ):
        return None, rejection(
            record,
            "ENTITY_NOT_VISIBLE_IN_ANY_CAMERA",
        )

    difficulty = record.get("difficulty_attributes", {})
    fact = record.get("world_truth_fact", {})

    relation = fact.get("relation")
    map_layer = infer_map_layer(record, map_node)

    if difficulty.get("intersection_sensitive"):
        return None, rejection(
            record,
            "INTERSECTION_SENSITIVE",
        )

    if map_layer == "lane_connector":
        return None, rejection(
            record,
            "LANE_CONNECTOR_EXCLUDED",
        )

    if relation == "inside":
        if map_layer not in ALLOWED_INSIDE_MAP_LAYERS:
            return None, rejection(
                record,
                "MAP_LAYER_NOT_ALLOWED_FOR_INSIDE",
                {"map_layer": map_layer},
            )

    elif relation == "near_map_element":
        if map_layer not in ALLOWED_NEAR_MAP_LAYERS:
            return None, rejection(
                record,
                "MAP_LAYER_NOT_ALLOWED_FOR_NEAR",
                {"map_layer": map_layer},
            )

    elif relation == "assigned_to_lane":
        if map_layer not in LANE_LAYERS:
            return None, rejection(
                record,
                "ASSIGNMENT_NOT_TO_ORDINARY_LANE",
                {"map_layer": map_layer},
            )

        association_type = normalize_map_layer(
            difficulty.get("association_type")
        )

        if association_type and association_type not in {
            "inside",
            "associated",
        }:
            return None, rejection(
                record,
                "NON_INSIDE_LANE_ASSOCIATION",
                {
                    "association_type":
                        association_type,
                },
            )

    else:
        return None, rejection(
            record,
            "UNSUPPORTED_MAP_RELATION",
        )

    dedup_key = (
        "QF_MAP_RELATION",
        str(anchor_sample),
        str(relation),
        source_identity(entity_node),
        source_identity(map_node),
    )

    accepted = acceptance(
        record,
        dedup_key,
        {
            "anchor_sample_token": anchor_sample,
            "map_layer": map_layer,
        },
    )

    return dedup_key, accepted


def refine_motion(record, graph, nodes):
    candidate_ids = record.get("candidate_ids", {})
    track_node_id = str(
        candidate_ids.get("track_node_id", "")
    )

    track_node = nodes.get(track_node_id)

    if track_node is None:
        return None, rejection(
            record,
            "MISSING_TRACK_NODE",
        )

    fact = record.get("world_truth_fact", {})
    motion_state = fact.get("motion_state")

    identity = track_identity(track_node)

    if not identity:
        return None, rejection(
            record,
            "MISSING_SOURCE_TRACK_IDENTITY",
        )

    dedup_key = (
        "QF_MOTION_STATE",
        identity,
        str(motion_state),
    )

    accepted = acceptance(
        record,
        dedup_key,
        {
            "source_track_identity": identity,
            "representative_graph_id":
                record.get("graph_id"),
            "motion_state": motion_state,
        },
    )

    return dedup_key, accepted


def clean_track_id(value):
    value = str(value or "")

    if value.startswith("track:"):
        return value.split("track:", 1)[1]

    return value


def refine_temporal_relation(record):
    candidate_ids = record.get("candidate_ids", {})
    fact = record.get("world_truth_fact", {})

    endpoint_a = clean_track_id(
        candidate_ids.get("endpoint_a_track_id")
    )
    endpoint_b = clean_track_id(
        candidate_ids.get("endpoint_b_track_id")
    )

    label = fact.get("temporal_change_type")
    sample_t0 = candidate_ids.get("sample_t0")
    sample_t1 = candidate_ids.get("sample_t1")

    if not all(
        [
            endpoint_a,
            endpoint_b,
            label,
            sample_t0,
            sample_t1,
        ]
    ):
        return None, rejection(
            record,
            "INCOMPLETE_TEMPORAL_IDENTITY",
        )

    symmetric = label in {
        "APPROACHING",
        "SEPARATING",
    }

    if symmetric:
        endpoint_a, endpoint_b = sorted(
            [endpoint_a, endpoint_b]
        )

    dedup_key = (
        "QF_TEMPORAL_RELATION_CHANGE",
        endpoint_a,
        endpoint_b,
        str(sample_t0),
        str(sample_t1),
        str(label),
    )

    accepted = acceptance(
        record,
        dedup_key,
        {
            "symmetric_relation": symmetric,
        },
    )

    return dedup_key, accepted


def refine_cross_view(record, graph, nodes):
    candidate_ids = record.get("candidate_ids", {})

    agent_state_id = str(
        candidate_ids.get("agent_state_id", "")
    )

    agent_node = nodes.get(agent_state_id)

    if agent_node is None:
        return None, rejection(
            record,
            "MISSING_AGENT_STATE_NODE",
        )

    category = agent_node.get("category")
    group = semantic_group(category)

    if group not in SUPPORTED_ROAD_USERS:
        return None, rejection(
            record,
            "UNSUPPORTED_ROAD_USER_CATEGORY",
            {
                "category": category,
                "semantic_group": group,
            },
        )

    difficulty = record.get("difficulty_attributes", {})

    anchor_camera = difficulty.get("anchor_camera")
    supporting_cameras = sorted(
        set(
            difficulty.get("supporting_cameras")
            or []
        )
    )
    outside_cameras = set(
        difficulty.get("outside_view_cameras")
        or []
    )

    if not anchor_camera:
        return None, rejection(
            record,
            "MISSING_ANCHOR_CAMERA",
        )

    if not supporting_cameras:
        return None, rejection(
            record,
            "NO_SUPPORTING_CAMERA",
        )

    if anchor_camera in supporting_cameras:
        return None, rejection(
            record,
            "ANCHOR_CAMERA_ALSO_MARKED_SUPPORTING",
        )

    if anchor_camera not in outside_cameras:
        return None, rejection(
            record,
            "ANCHOR_CAMERA_NOT_OUTSIDE_VIEW",
        )

    sample_token = (
        agent_node.get("sample_token")
        or graph.get("anchor_sample_token")
    )

    annotation_token = source_identity(agent_node)

    dedup_key = (
        "QF_CROSS_VIEW_RECOVERY",
        annotation_token,
        str(sample_token),
        str(anchor_camera),
        *supporting_cameras,
    )

    accepted = acceptance(
        record,
        dedup_key,
        {
            "annotation_token": annotation_token,
            "sample_token": sample_token,
            "anchor_camera": anchor_camera,
            "supporting_cameras":
                supporting_cameras,
            "automation_status":
                "GEOMETRIC_CANDIDATE",
            "human_review_policy":
                "FULL_IN_GOLD_PILOT_SELECTIVE_AT_SCALE",
        },
    )

    accepted["review_required"] = True

    return dedup_key, accepted


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--candidate-file",
        default=(
            "driveanswer_question_family_eligibility/"
            "initial_five_family_candidates.jsonl"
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
        default="driveanswer_question_family_eligibility",
    )

    args = parser.parse_args()

    candidate_file = Path(args.candidate_file)
    graph_dir = Path(args.graph_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    refined_path = (
        output_dir
        / "refined_five_family_candidates.jsonl"
    )
    rejected_path = (
        output_dir
        / "rejected_five_family_candidates.jsonl"
    )
    summary_path = (
        output_dir
        / "refined_five_family_summary.json"
    )

    graph_paths = build_graph_path_index(graph_dir)

    @lru_cache(maxsize=16)
    def get_graph_bundle(graph_id):
        path = graph_paths.get(str(graph_id))

        if path is None:
            return None, None

        graph = load_json(path)
        nodes = build_node_index(graph)

        return graph, nodes

    seen_keys = set()

    input_counts = Counter()
    accepted_counts = Counter()
    rejected_counts = Counter()
    duplicate_counts = Counter()
    rejection_reasons = defaultdict(Counter)
    accepted_graphs = defaultdict(set)
    accepted_relation_counts = defaultdict(Counter)
    review_counts = Counter()

    with (
        candidate_file.open() as source_file,
        refined_path.open("w") as refined_file,
        rejected_path.open("w") as rejected_file,
    ):
        for line_number, line in enumerate(
            source_file,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                malformed = {
                    "line_number": line_number,
                    "refinement_status": "REJECTED",
                    "refinement_reason": "INVALID_JSON",
                }

                write_jsonl_record(
                    rejected_file,
                    malformed,
                )

                rejected_counts["UNKNOWN"] += 1
                rejection_reasons["UNKNOWN"][
                    "INVALID_JSON"
                ] += 1
                continue

            family = record.get(
                "question_family",
                "UNKNOWN",
            )

            input_counts[family] += 1

            graph_id = str(record.get("graph_id", ""))
            graph = None
            nodes = None

            if family in {
                "QF_SPATIAL_RELATION",
                "QF_MAP_RELATION",
                "QF_MOTION_STATE",
                "QF_CROSS_VIEW_RECOVERY",
            }:
                graph, nodes = get_graph_bundle(graph_id)

                if graph is None:
                    rejected_record = rejection(
                        record,
                        "GRAPH_NOT_FOUND",
                    )

                    write_jsonl_record(
                        rejected_file,
                        rejected_record,
                    )

                    rejected_counts[family] += 1
                    rejection_reasons[family][
                        "GRAPH_NOT_FOUND"
                    ] += 1
                    continue

            if family == "QF_SPATIAL_RELATION":
                dedup_key, result = refine_spatial(
                    record,
                    graph,
                    nodes,
                )

            elif family == "QF_MAP_RELATION":
                dedup_key, result = refine_map(
                    record,
                    graph,
                    nodes,
                )

            elif family == "QF_MOTION_STATE":
                dedup_key, result = refine_motion(
                    record,
                    graph,
                    nodes,
                )

            elif family == "QF_TEMPORAL_RELATION_CHANGE":
                dedup_key, result = (
                    refine_temporal_relation(record)
                )

            elif family == "QF_CROSS_VIEW_RECOVERY":
                dedup_key, result = refine_cross_view(
                    record,
                    graph,
                    nodes,
                )

            else:
                dedup_key = None
                result = rejection(
                    record,
                    "UNSUPPORTED_FAMILY",
                )

            if dedup_key is None:
                write_jsonl_record(
                    rejected_file,
                    result,
                )

                reason = result.get(
                    "refinement_reason",
                    "UNKNOWN",
                )

                rejected_counts[family] += 1
                rejection_reasons[family][reason] += 1
                continue

            if dedup_key in seen_keys:
                duplicate_record = rejection(
                    record,
                    "DUPLICATE_SOURCE_CANDIDATE",
                    {
                        "deduplication_key":
                            list(dedup_key),
                    },
                )

                write_jsonl_record(
                    rejected_file,
                    duplicate_record,
                )

                rejected_counts[family] += 1
                duplicate_counts[family] += 1
                rejection_reasons[family][
                    "DUPLICATE_SOURCE_CANDIDATE"
                ] += 1
                continue

            seen_keys.add(dedup_key)

            write_jsonl_record(
                refined_file,
                result,
            )

            accepted_counts[family] += 1
            accepted_graphs[family].add(graph_id)

            if result.get("review_required"):
                review_counts[family] += 1

            fact = result.get(
                "world_truth_fact",
                {},
            )
            difficulty = result.get(
                "difficulty_attributes",
                {},
            )

            label = (
                fact.get("relation")
                or fact.get("motion_state")
                or fact.get("temporal_change_type")
                or difficulty.get("relation")
            )

            if label:
                accepted_relation_counts[family][
                    str(label)
                ] += 1

    all_families = [
        "QF_SPATIAL_RELATION",
        "QF_MAP_RELATION",
        "QF_MOTION_STATE",
        "QF_TEMPORAL_RELATION_CHANGE",
        "QF_CROSS_VIEW_RECOVERY",
    ]

    family_summary = {}

    for family in all_families:
        input_count = input_counts[family]
        accepted_count = accepted_counts[family]
        rejected_count = rejected_counts[family]

        family_summary[family] = {
            "input_candidate_count": input_count,
            "accepted_candidate_count":
                accepted_count,
            "rejected_candidate_count":
                rejected_count,
            "retention_rate": (
                accepted_count / input_count
                if input_count
                else 0
            ),
            "eligible_graph_count":
                len(accepted_graphs[family]),
            "duplicate_count":
                duplicate_counts[family],
            "review_required_count":
                review_counts[family],
            "review_required_share": (
                review_counts[family]
                / accepted_count
                if accepted_count
                else 0
            ),
            "accepted_relation_or_state_distribution":
                dict(
                    accepted_relation_counts[
                        family
                    ].most_common()
                ),
            "rejection_reason_distribution":
                dict(
                    rejection_reasons[
                        family
                    ].most_common()
                ),
        }

    summary = {
        "input_candidate_file": str(candidate_file),
        "graph_directory": str(graph_dir),
        "refined_candidate_file":
            str(refined_path),
        "rejected_candidate_file":
            str(rejected_path),
        "policies": {
            "spatial_max_distance_m":
                SPATIAL_MAX_DISTANCE_M,
            "near_max_distance_m":
                NEAR_MAX_DISTANCE_M,
            "cross_view_review": (
                "Full review for the gold pilot; "
                "threshold-based acceptance plus uncertain-case "
                "and random quality-control review at scale."
            ),
        },
        "family_summary": family_summary,
    }

    write_json(summary_path, summary)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
