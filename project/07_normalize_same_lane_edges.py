import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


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


def graph_id_from_graph(path, graph):
    return (
        graph.get("graph_id")
        or graph.get("id")
        or path.stem
    )


def build_lane_lookup(path):
    """
    Returns:
        lookup[graph_id][agent_state_id] = validated lane row
    """

    lookup = defaultdict(dict)

    for row in load_jsonl(path):
        valid = (
            row.get("association_type") == "INSIDE"
            and row.get("confidence") == "HIGH"
            and row.get("lane_id")
            and row.get("agent_state_id")
        )

        if not valid:
            continue

        graph_id = row.get("graph_id")
        agent_id = row.get("agent_state_id")

        lookup[graph_id][agent_id] = row

    return lookup


def normalize_edge(
    edge,
    graph_id,
    lane_lookup,
    source_key,
    target_key,
):
    source = edge.get(source_key)
    target = edge.get(target_key)

    source_lane = lane_lookup.get(graph_id, {}).get(source)
    target_lane = lane_lookup.get(graph_id, {}).get(target)

    # Both endpoints must have validated INSIDE assignments.
    if source_lane is None or target_lane is None:
        edge["verification_status"] = "LEGACY_UNVERIFIED"
        edge["validation_reason"] = (
            "one_or_both_endpoints_lack_validated_inside_lane_assignment"
        )
        edge["benchmark_eligible"] = False
        return "LEGACY_UNVERIFIED"

    source_lane_id = source_lane.get("lane_id")
    target_lane_id = target_lane.get("lane_id")

    # A same-lane edge is valid only when both lane IDs match.
    if source_lane_id != target_lane_id:
        edge["verification_status"] = "LEGACY_UNVERIFIED"
        edge["validation_reason"] = (
            "endpoint_lane_assignments_do_not_match"
        )
        edge["source_lane_id"] = source_lane_id
        edge["target_lane_id"] = target_lane_id
        edge["benchmark_eligible"] = False
        return "LEGACY_UNVERIFIED"

    lane_kind = source_lane.get("lane_kind")

    edge["lane_id"] = source_lane_id
    edge["lane_kind"] = lane_kind
    edge["confidence"] = "HIGH"
    edge["source_type"] = "deterministic_derivation"
    edge["verification_status"] = "DERIVED_VALIDATED"
    edge["validation_reason"] = (
        "both_endpoints_have_matching_high_confidence_inside_lane_assignment"
    )

    edge["subject_category"] = source_lane.get("category")
    edge["object_category"] = target_lane.get("category")

    edge["subject_semantic_group"] = semantic_group(
        source_lane.get("category")
    )
    edge["object_semantic_group"] = semantic_group(
        target_lane.get("category")
    )

    edge["intersection_sensitive"] = (
        lane_kind == "LANE_CONNECTOR"
    )

    # Initial Layer-4 eligibility:
    # preserve connectors as valid world truth, but do not automatically
    # use them for clean same-lane question generation.
    edge["benchmark_eligible"] = (
        lane_kind == "LANE"
    )

    edge["derivation_version"] = "same_lane_normalization_v1"

    return "DERIVED_VALIDATED"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        default="../driveanswer_stage1_v2_lane_enriched/graphs",
    )

    parser.add_argument(
        "--lane-associations",
        default=(
            "driveanswer_world_truth_output/"
            "lane_associations.jsonl"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=(
            "../driveanswer_stage1_v2_lane_normalized/graphs"
        ),
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    lane_lookup = build_lane_lookup(args.lane_associations)

    totals = Counter()
    lane_kinds = Counter()
    semantic_pairs = Counter()

    graph_count = 0

    for graph_path in sorted(input_dir.glob("*.json")):
        graph = load_json(graph_path)
        graph_id = graph_id_from_graph(graph_path, graph)

        edges = graph.get("edges", [])
        source_key, target_key, type_key = detect_edge_keys(edges)

        graph_counts = Counter()

        for edge in edges:
            relation = edge.get(type_key)

            if relation != "same_lane_as":
                continue

            result = normalize_edge(
                edge=edge,
                graph_id=graph_id,
                lane_lookup=lane_lookup,
                source_key=source_key,
                target_key=target_key,
            )

            totals[result] += 1
            graph_counts[result] += 1

            if result == "DERIVED_VALIDATED":
                lane_kinds[edge.get("lane_kind")] += 1

                semantic_pairs[
                    (
                        edge.get("subject_semantic_group"),
                        edge.get("object_semantic_group"),
                    )
                ] += 1

        graph.setdefault("parameters", {})

        graph["parameters"]["same_lane_normalization"] = {
            "version": "same_lane_normalization_v1",
            "validated_edge_count": graph_counts[
                "DERIVED_VALIDATED"
            ],
            "legacy_unverified_edge_count": graph_counts[
                "LEGACY_UNVERIFIED"
            ],
            "validation_policy": (
                "both endpoints must have matching HIGH-confidence "
                "INSIDE lane assignments"
            ),
            "initial_question_policy": (
                "lane edges eligible automatically; "
                "lane-connector edges retained but intersection-sensitive"
            ),
        }

        save_json(output_dir / graph_path.name, graph)
        graph_count += 1

    summary = {
        "graphs_written": graph_count,
        "same_lane_status_counts": dict(totals),
        "validated_lane_kind_counts": dict(lane_kinds),
        "validated_semantic_pair_counts": {
            f"{a} -> {b}": count
            for (a, b), count in semantic_pairs.items()
        },
        "output_dir": str(output_dir),
    }

    summary_path = (
        output_dir.parent
        / "same_lane_normalization_summary.json"
    )

    save_json(summary_path, summary)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
