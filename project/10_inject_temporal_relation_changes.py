import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


LABEL_NORMALIZATION = {
    "APPROACHING": "APPROACHING",
    "SEPARATING": "SEPARATING",

    "CHANGED_TO_AHEAD_OF": "ENTERED_AHEAD_OF",
    "CHANGED_TO_BEHIND": "ENTERED_BEHIND",
    "CHANGED_TO_LEFT_OF": "ENTERED_LEFT_OF",
    "CHANGED_TO_RIGHT_OF": "ENTERED_RIGHT_OF",
    "CHANGED_TO_NEAR": "ENTERED_NEAR",

    "LEAVING_AHEAD_OF": "LEFT_AHEAD_OF",
    "LEAVING_BEHIND": "LEFT_BEHIND",
    "LEAVING_LEFT_OF": "LEFT_LEFT_OF",
    "LEAVING_RIGHT_OF": "LEFT_RIGHT_OF",
    "LEAVING_NEAR": "LEFT_NEAR",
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
    with Path(path).open() as f:
        for line in f:
            line = line.strip()

            if line:
                yield json.loads(line)


def detect_edge_keys(edges):
    if not edges:
        return "source", "target", "edge_type"

    example = edges[0]

    source_key = next(
        (
            key
            for key in ["source", "src", "from"]
            if key in example
        ),
        "source",
    )

    target_key = next(
        (
            key
            for key in ["target", "dst", "to"]
            if key in example
        ),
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


def node_id(node):
    return (
        node.get("id")
        or node.get("node_id")
        or node.get("token")
    )


def node_type(node):
    return (
        node.get("node_type")
        or node.get("type")
    )


def track_source_id(node):
    return (
        node.get("instance_token")
        or node.get("track_id")
        or node.get("track_token")
        or node.get("token")
        or node.get("id")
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


def canonical_pair(a, b):
    return tuple(sorted([str(a), str(b)]))


def build_track_index(nodes):
    by_source_track = {}
    by_node_id = {}
    category_by_instance = {}

    for node in nodes:
        if node_type(node) != "AgentState":
            continue

        instance_id = (
            node.get("instance_token")
            or node.get("track_id")
        )

        category = node.get("category")

        if instance_id and category:
            category_by_instance[str(instance_id)] = category

    for node in nodes:
        if node_type(node) != "AgentTrack":
            continue

        graph_node_id = node_id(node)
        source_track_id = track_source_id(node)

        if source_track_id is not None:
            source_track_id = str(source_track_id)

            if not node.get("category"):
                node["category"] = category_by_instance.get(
                    source_track_id
                )

            by_source_track[source_track_id] = node

        if graph_node_id is not None:
            by_node_id[str(graph_node_id)] = node

    return by_source_track, by_node_id


def find_track(track_id, by_source_track, by_node_id):
    track_id = str(track_id)

    return (
        by_source_track.get(track_id)
        or by_node_id.get(track_id)
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        default=(
            "../driveanswer_stage1_v2_world_truth_complete/"
            "graphs"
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
            "../driveanswer_stage1_v2_world_truth_temporal/"
            "graphs"
        ),
    )

    parser.add_argument(
        "--max-distance-m",
        type=float,
        default=40.0,
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    temporal_by_graph = defaultdict(list)
    input_counts = Counter()
    raw_label_counts = Counter()

    for row in load_jsonl(args.temporal_file):
        graph_id = row.get("graph_id")

        if not graph_id:
            input_counts["missing_graph_id"] += 1
            continue

        labels = row.get("change_labels") or []

        if isinstance(labels, str):
            labels = [labels]

        labels = [
            str(label).upper()
            for label in labels
        ]

        for label in labels:
            raw_label_counts[label] += 1

        informative = [
            LABEL_NORMALIZATION[label]
            for label in labels
            if label in LABEL_NORMALIZATION
        ]

        if not informative:
            input_counts["no_informative_change"] += 1
            continue

        subject_track_id = row.get("subject_track_id")
        object_track_id = row.get("object_track_id")

        if not subject_track_id or not object_track_id:
            input_counts["missing_track_id"] += 1
            continue

        distance_t0 = row.get("distance_t0_m")
        distance_t1 = row.get("distance_t1_m")

        distances = [
            float(distance)
            for distance in [distance_t0, distance_t1]
            if distance is not None
        ]

        if distances and max(distances) > args.max_distance_m:
            input_counts["filtered_distance"] += 1
            continue

        row["_informative_labels"] = informative
        temporal_by_graph[str(graph_id)].append(row)
        input_counts["candidate_records"] += 1

    totals = Counter()
    injected_labels = Counter()
    semantic_pairs = Counter()

    for graph_path in sorted(input_dir.glob("*.json")):
        graph = load_json(graph_path)

        graph_id = str(
            graph.get("graph_id")
            or graph.get("id")
            or graph_path.stem
        )

        nodes = graph.get("nodes", [])
        edges = graph.get("edges", [])

        source_key, target_key, type_key = detect_edge_keys(edges)

        by_source_track, by_node_id = build_track_index(nodes)

        existing = set()

        for edge in edges:
            relation = edge.get(type_key)

            if relation != "temporal_relation_change":
                continue

            existing.add(
                (
                    str(edge.get(source_key)),
                    str(edge.get(target_key)),
                    edge.get("temporal_change_type"),
                    edge.get("sample_t0"),
                    edge.get("sample_t1"),
                )
            )

        for row in temporal_by_graph.get(graph_id, []):
            track_a = find_track(
                row["subject_track_id"],
                by_source_track,
                by_node_id,
            )

            track_b = find_track(
                row["object_track_id"],
                by_source_track,
                by_node_id,
            )

            if track_a is None or track_b is None:
                totals["track_not_found"] += 1
                continue

            node_a = str(node_id(track_a))
            node_b = str(node_id(track_b))

            category_a = track_a.get("category")
            category_b = track_b.get("category")

            group_a = semantic_group(category_a)
            group_b = semantic_group(category_b)

            for label in row["_informative_labels"]:
                if label in {"APPROACHING", "SEPARATING"}:
                    edge_a, edge_b = canonical_pair(
                        node_a,
                        node_b,
                    )
                    endpoint_order_semantics = (
                        "CANONICAL_UNORDERED"
                    )
                else:
                    edge_a = node_a
                    edge_b = node_b
                    endpoint_order_semantics = (
                        "SUBJECT_TO_OBJECT"
                    )

                key = (
                    edge_a,
                    edge_b,
                    label,
                    row.get("sample_t0"),
                    row.get("sample_t1"),
                )

                if key in existing:
                    totals["duplicate_skipped"] += 1
                    continue

                edge = {
                    source_key: edge_a,
                    target_key: edge_b,
                    type_key: "temporal_relation_change",

                    "temporal_change_type": label,

                    "sample_t0": row.get("sample_t0"),
                    "sample_t1": row.get("sample_t1"),

                    "relation_t0": row.get("relation_t0"),
                    "relation_t1": row.get("relation_t1"),

                    "distance_t0_m": row.get(
                        "distance_t0_m"
                    ),
                    "distance_t1_m": row.get(
                        "distance_t1_m"
                    ),
                    "distance_change_m": row.get(
                        "distance_change_m"
                    ),

                    "endpoint_a_category": category_a,
                    "endpoint_b_category": category_b,

                    "endpoint_a_semantic_group": group_a,
                    "endpoint_b_semantic_group": group_b,

                    "endpoint_order_semantics":
                        endpoint_order_semantics,

                    "verification_status":
                        "DERIVED_VALIDATED",

                    "source_type":
                        "deterministic_derivation",

                    "benchmark_eligible":
                        "PENDING_FAMILY_FILTER",

                    "symmetric_pair": label in {
                        "APPROACHING",
                        "SEPARATING",
                    },

                    "derivation_version":
                        "temporal_relation_v3",
                }

                edges.append(edge)
                existing.add(key)

                totals["injected"] += 1
                injected_labels[label] += 1
                semantic_pairs[(group_a, group_b)] += 1

        graph["edges"] = edges

        graph.setdefault("parameters", {})
        graph["parameters"][
            "temporal_relation_completion"
        ] = {
            "version": "temporal_relation_v3",
            "max_distance_m": args.max_distance_m,
            "unchanged_only_records_injected": False,
            "directional_relations_preserve_order": True,
            "symmetric_relations_are_canonicalized": True,
            "layer2_policy": (
                "store validated temporal world truth broadly; "
                "apply semantic and observation eligibility "
                "during Layer-4 candidate selection"
            ),
        }

        save_json(
            output_dir / graph_path.name,
            graph,
        )

        totals["graphs_written"] += 1

    summary = {
        "raw_change_label_counts": dict(
            raw_label_counts
        ),
        "input_filter_counts": dict(
            input_counts
        ),
        "injection_counts": dict(
            totals
        ),
        "injected_label_distribution": dict(
            injected_labels
        ),
        "semantic_pair_distribution": {
            f"{a} -> {b}": count
            for (a, b), count in semantic_pairs.items()
        },
        "output_dir": str(output_dir),
    }

    save_json(
        output_dir.parent
        / "temporal_relation_injection_summary.json",
        summary,
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
