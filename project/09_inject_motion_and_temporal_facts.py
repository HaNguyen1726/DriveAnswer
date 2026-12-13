import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


ROAD_USER_GROUPS = {
    "MOTOR_VEHICLE",
    "MOTORCYCLIST",
    "CYCLIST",
    "PEDESTRIAN",
}

ALLOWED_TEMPORAL_STATES = {
    "APPROACHING",
    "SEPARATING",
    "CHANGED",
    "ENTERED_AHEAD_OF",
    "LEFT_AHEAD_OF",
    "ENTERED_BEHIND",
    "LEFT_BEHIND",
    "ENTERED_LEFT_OF",
    "LEFT_LEFT_OF",
    "ENTERED_RIGHT_OF",
    "LEFT_RIGHT_OF",
    "ENTERED_NEAR",
    "LEFT_NEAR",
}

ALLOWED_MOTION_STATES = {
    "STATIONARY",
    "MOVING",
    "MOVING_TOWARD",
    "MOVING_AWAY",
}


def load_json(path):
    with Path(path).open() as f:
        return json.load(f)


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w") as f:
        json.dump(data, f, indent=2)


def load_jsonl(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    with path.open() as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}"
                ) from error


def first_present(row, names, default=None):
    for name in names:
        value = row.get(name)

        if value is not None:
            return value

    return default


def normalize_label(value):
    if value is None:
        return None

    return str(value).strip().upper()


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


def node_identifier(node):
    return first_present(
        node,
        ["id", "node_id", "token"],
    )


def node_type(node):
    return first_present(
        node,
        ["node_type", "type"],
    )


def track_identifier(node):
    return first_present(
        node,
        [
            "instance_token",
            "track_id",
            "track_token",
            "token",
            "id",
        ],
    )


def graph_identifier(path, graph):
    return (
        graph.get("graph_id")
        or graph.get("id")
        or path.stem
    )


def detect_edge_keys(edges):
    if not edges:
        return "source", "target", "edge_type"

    example = edges[0]

    source_key = next(
        (key for key in ["source", "src", "from"] if key in example),
        "source",
    )

    target_key = next(
        (key for key in ["target", "dst", "to"] if key in example),
        "target",
    )

    type_key = next(
        (
            key
            for key in ["edge_type", "relation", "type", "label"]
            if key in example
        ),
        "edge_type",
    )

    return source_key, target_key, type_key


def rename_endpoint_fields(edge):
    if "subject_semantic_group" in edge:
        edge["endpoint_a_semantic_group"] = edge.pop(
            "subject_semantic_group"
        )

    if "object_semantic_group" in edge:
        edge["endpoint_b_semantic_group"] = edge.pop(
            "object_semantic_group"
        )

    if "subject_category" in edge:
        edge["endpoint_a_category"] = edge.pop(
            "subject_category"
        )

    if "object_category" in edge:
        edge["endpoint_b_category"] = edge.pop(
            "object_category"
        )


def index_motion_records(path):
    indexed = defaultdict(list)
    counts = Counter()

    for row in load_jsonl(path):
        graph_id = first_present(
            row,
            ["graph_id", "scene_graph_id"],
        )

        track_id = first_present(
            row,
            [
                "track_id",
                "instance_token",
                "agent_track_id",
                "track_token",
            ],
        )

        state = normalize_label(
            first_present(
                row,
                [
                    "motion_state",
                    "state",
                    "label",
                    "motion_label",
                ],
            )
        )

        if not graph_id:
            counts["missing_graph_id"] += 1
            continue

        if not track_id:
            counts["missing_track_id"] += 1
            continue

        if state not in ALLOWED_MOTION_STATES:
            counts[f"unsupported_state:{state}"] += 1
            continue

        record = dict(row)
        record["_normalized_motion_state"] = state

        indexed[str(graph_id)].append(record)
        counts["accepted"] += 1

    return indexed, counts


def temporal_relation_label(row):
    return normalize_label(
        first_present(
            row,
            [
                "temporal_relation",
                "change_type",
                "transition_type",
                "relation_change",
                "label",
                "state",
            ],
        )
    )


def temporal_endpoint_ids(row):
    endpoint_a = first_present(
        row,
        [
            "subject_track_id",
            "source_track_id",
            "track_a_id",
            "track_id_a",
            "agent_a_track_id",
            "first_track_id",
        ],
    )

    endpoint_b = first_present(
        row,
        [
            "object_track_id",
            "target_track_id",
            "track_b_id",
            "track_id_b",
            "agent_b_track_id",
            "second_track_id",
        ],
    )

    return endpoint_a, endpoint_b


def temporal_categories(row):
    category_a = first_present(
        row,
        [
            "subject_category",
            "source_category",
            "category_a",
            "endpoint_a_category",
        ],
    )

    category_b = first_present(
        row,
        [
            "object_category",
            "target_category",
            "category_b",
            "endpoint_b_category",
        ],
    )

    return category_a, category_b


def temporal_distance(row):
    value = first_present(
        row,
        [
            "pair_distance_m",
            "distance_m",
            "current_distance_m",
            "minimum_distance_m",
            "min_distance_m",
            "end_distance_m",
        ],
    )

    if value is None:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def temporal_has_common_view(row):
    value = first_present(
        row,
        [
            "common_view",
            "has_common_view",
            "co_visible",
            "shared_camera_visibility",
        ],
    )

    if value is None:
        # Do not reject when the derivation file does not contain
        # observation-level visibility fields.
        return None

    if isinstance(value, bool):
        return value

    return str(value).lower() in {
        "true",
        "1",
        "yes",
        "shared",
        "common",
    }


def index_temporal_records(path, max_distance_m):
    indexed = defaultdict(list)
    counts = Counter()

    for row in load_jsonl(path):
        graph_id = first_present(
            row,
            ["graph_id", "scene_graph_id"],
        )

        relation = temporal_relation_label(row)
        endpoint_a, endpoint_b = temporal_endpoint_ids(row)

        if not graph_id:
            counts["missing_graph_id"] += 1
            continue

        if not endpoint_a or not endpoint_b:
            counts["missing_track_endpoint"] += 1
            continue

        if str(endpoint_a) == str(endpoint_b):
            counts["self_pair"] += 1
            continue

        if relation not in ALLOWED_TEMPORAL_STATES:
            counts[f"filtered_relation:{relation}"] += 1
            continue

        distance = temporal_distance(row)

        if distance is not None and distance > max_distance_m:
            counts["filtered_distance"] += 1
            continue

        category_a, category_b = temporal_categories(row)

        group_a = semantic_group(category_a)
        group_b = semantic_group(category_b)

        # Apply category filtering only when categories are present.
        if category_a and group_a not in ROAD_USER_GROUPS:
            counts["filtered_endpoint_a_category"] += 1
            continue

        if category_b and group_b not in ROAD_USER_GROUPS:
            counts["filtered_endpoint_b_category"] += 1
            continue

        common_view = temporal_has_common_view(row)

        if common_view is False:
            counts["filtered_no_common_view"] += 1
            continue

        record = dict(row)
        record["_normalized_relation"] = relation
        record["_endpoint_a"] = str(endpoint_a)
        record["_endpoint_b"] = str(endpoint_b)
        record["_distance_m"] = distance
        record["_group_a"] = group_a
        record["_group_b"] = group_b
        record["_category_a"] = category_a
        record["_category_b"] = category_b

        indexed[str(graph_id)].append(record)
        counts["accepted"] += 1

    return indexed, counts


def motion_metrics(row):
    excluded = {
        "_normalized_motion_state",
        "graph_id",
        "scene_graph_id",
        "track_id",
        "instance_token",
        "agent_track_id",
        "track_token",
        "motion_state",
        "state",
        "label",
        "motion_label",
    }

    return {
        key: value
        for key, value in row.items()
        if key not in excluded
    }


def build_track_indexes(nodes):
    by_track_id = {}
    by_node_id = {}

    for node in nodes:
        if node_type(node) != "AgentTrack":
            continue

        node_id = node_identifier(node)
        track_id = track_identifier(node)

        if node_id is not None:
            by_node_id[str(node_id)] = node

        if track_id is not None:
            by_track_id[str(track_id)] = node

    return by_track_id, by_node_id


def find_track_node(track_id, by_track_id, by_node_id):
    track_id = str(track_id)

    return (
        by_track_id.get(track_id)
        or by_node_id.get(track_id)
    )


def canonical_pair(a, b):
    return tuple(sorted([str(a), str(b)]))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        default="../driveanswer_stage1_v2_lane_canonical/graphs",
    )

    parser.add_argument(
        "--motion-file",
        default=(
            "driveanswer_world_truth_output/"
            "motion_states.jsonl"
        ),
    )

    parser.add_argument(
        "--temporal-file",
        default=(
            "driveanswer_world_truth_output/"
            "temporal_relation_changes.jsonl"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=(
            "../driveanswer_stage1_v2_world_truth_complete/"
            "graphs"
        ),
    )

    parser.add_argument(
        "--max-temporal-distance-m",
        type=float,
        default=40.0,
    )

    args = parser.parse_args()

    motion_by_graph, motion_input_counts = (
        index_motion_records(args.motion_file)
    )

    temporal_by_graph, temporal_input_counts = (
        index_temporal_records(
            args.temporal_file,
            args.max_temporal_distance_m,
        )
    )

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    totals = Counter()
    motion_distribution = Counter()
    temporal_distribution = Counter()
    temporal_semantic_pairs = Counter()

    for graph_path in sorted(input_dir.glob("*.json")):
        graph = load_json(graph_path)
        graph_id = str(graph_identifier(graph_path, graph))

        nodes = graph.get("nodes", [])
        edges = graph.get("edges", [])

        source_key, target_key, type_key = detect_edge_keys(edges)

        # Rename semantic endpoint fields on existing edges.
        for edge in edges:
            before = (
                "subject_semantic_group" in edge
                or "object_semantic_group" in edge
            )

            rename_endpoint_fields(edge)

            if before:
                totals["renamed_existing_edge_fields"] += 1

        by_track_id, by_node_id = build_track_indexes(nodes)

        # Inject motion state into AgentTrack nodes.
        for row in motion_by_graph.get(graph_id, []):
            track_id = first_present(
                row,
                [
                    "track_id",
                    "instance_token",
                    "agent_track_id",
                    "track_token",
                ],
            )

            track_node = find_track_node(
                track_id,
                by_track_id,
                by_node_id,
            )

            if track_node is None:
                totals["motion_track_not_found"] += 1
                continue

            state = row["_normalized_motion_state"]

            track_node["motion_state"] = state
            track_node["motion_metrics"] = motion_metrics(row)
            track_node["motion_verification_status"] = (
                "DERIVED_VALIDATED"
            )
            track_node["motion_derivation_version"] = (
                "motion_state_v1"
            )

            track_node["motion_question_eligible"] = (
                state
                in {
                    "MOVING",
                    "MOVING_TOWARD",
                    "MOVING_AWAY",
                    "STATIONARY",
                }
            )

            totals["motion_state_injected"] += 1
            motion_distribution[state] += 1

        existing_temporal = set()

        for edge in edges:
            relation = edge.get(type_key)

            if relation != "temporal_relation_change":
                continue

            existing_temporal.add(
                (
                    str(edge.get(source_key)),
                    str(edge.get(target_key)),
                    edge.get("temporal_change_type"),
                )
            )

        # Inject filtered temporal relations.
        for row in temporal_by_graph.get(graph_id, []):
            track_a = find_track_node(
                row["_endpoint_a"],
                by_track_id,
                by_node_id,
            )

            track_b = find_track_node(
                row["_endpoint_b"],
                by_track_id,
                by_node_id,
            )

            if track_a is None or track_b is None:
                totals["temporal_track_not_found"] += 1
                continue

            node_a_id = str(node_identifier(track_a))
            node_b_id = str(node_identifier(track_b))

            canonical_a, canonical_b = canonical_pair(
                node_a_id,
                node_b_id,
            )

            relation = row["_normalized_relation"]

            key = (
                canonical_a,
                canonical_b,
                relation,
            )

            if key in existing_temporal:
                totals["temporal_duplicate_skipped"] += 1
                continue

            edge = {
                source_key: canonical_a,
                target_key: canonical_b,
                type_key: "temporal_relation_change",
                "temporal_change_type": relation,
                "symmetric_pair": relation
                in {"APPROACHING", "SEPARATING"},
                "endpoint_a_category": row["_category_a"],
                "endpoint_b_category": row["_category_b"],
                "endpoint_a_semantic_group": row["_group_a"],
                "endpoint_b_semantic_group": row["_group_b"],
                "pair_distance_m": row["_distance_m"],
                "common_view_verified": temporal_has_common_view(
                    row
                ),
                "verification_status": "DERIVED_VALIDATED",
                "benchmark_eligible": True,
                "source_type": "deterministic_derivation",
                "derivation_version": (
                    "temporal_relation_change_v1"
                ),
            }

            for key_name in [
                "start_relation",
                "end_relation",
                "initial_relation",
                "final_relation",
                "start_sample_id",
                "end_sample_id",
                "start_timestamp",
                "end_timestamp",
                "distance_change_m",
                "duration_s",
            ]:
                if row.get(key_name) is not None:
                    edge[key_name] = row[key_name]

            edges.append(edge)
            existing_temporal.add(key)

            totals["temporal_relation_injected"] += 1
            temporal_distribution[relation] += 1
            temporal_semantic_pairs[
                (row["_group_a"], row["_group_b"])
            ] += 1

        graph["edges"] = edges

        graph.setdefault("parameters", {})

        graph["parameters"][
            "world_truth_completion"
        ] = {
            "version": "world_truth_completion_v1",
            "motion_policy": (
                "validated motion state attached to AgentTrack"
            ),
            "temporal_policy": {
                "allowed_changes": sorted(
                    ALLOWED_TEMPORAL_STATES
                ),
                "maximum_pair_distance_m": (
                    args.max_temporal_distance_m
                ),
                "common_view_required_when_available": True,
                "road_user_categories_only_when_available": True,
            },
            "semantic_endpoint_field_policy": (
                "endpoint_a and endpoint_b naming used for "
                "symmetric or canonicalized relations"
            ),
        }

        save_json(output_dir / graph_path.name, graph)
        totals["graphs_written"] += 1

    summary = {
        "input_motion_filter_counts": dict(
            motion_input_counts
        ),
        "input_temporal_filter_counts": dict(
            temporal_input_counts
        ),
        "injection_counts": dict(totals),
        "motion_state_distribution": dict(
            motion_distribution
        ),
        "temporal_relation_distribution": dict(
            temporal_distribution
        ),
        "temporal_semantic_pair_distribution": {
            f"{a} -> {b}": count
            for (a, b), count
            in temporal_semantic_pairs.items()
        },
        "output_dir": str(output_dir),
    }

    save_json(
        output_dir.parent
        / "world_truth_completion_summary.json",
        summary,
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
