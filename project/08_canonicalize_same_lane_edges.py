import argparse
import json
from collections import Counter
from pathlib import Path


ALLOWED_QUESTION_GROUPS = {
    "MOTOR_VEHICLE",
    "MOTORCYCLIST",
    "CYCLIST",
}


def load_json(path):
    with Path(path).open() as f:
        return json.load(f)


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w") as f:
        json.dump(data, f, indent=2)


def detect_edge_keys(edges):
    if not edges:
        return "source", "target", "edge_type"

    example = edges[0]

    source_key = next(
        (k for k in ["source", "src", "from"] if k in example),
        "source",
    )
    target_key = next(
        (k for k in ["target", "dst", "to"] if k in example),
        "target",
    )
    type_key = next(
        (
            k
            for k in ["edge_type", "relation", "type", "label"]
            if k in example
        ),
        "edge_type",
    )

    return source_key, target_key, type_key


def relation_of(edge, type_key):
    return edge.get(type_key)


def question_eligibility(edge):
    if edge.get("verification_status") != "DERIVED_VALIDATED":
        return False, "not_derived_validated"

    if edge.get("lane_kind") != "LANE":
        return False, "intersection_sensitive_lane_connector"

    subject_group = edge.get("subject_semantic_group")
    object_group = edge.get("object_semantic_group")

    if subject_group not in ALLOWED_QUESTION_GROUPS:
        return False, "subject_not_supported_road_user"

    if object_group not in ALLOWED_QUESTION_GROUPS:
        return False, "object_not_supported_road_user"

    return True, "eligible_ordinary_lane_pair"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        default="../driveanswer_stage1_v2_lane_normalized/graphs",
    )
    parser.add_argument(
        "--output-dir",
        default="../driveanswer_stage1_v2_lane_canonical/graphs",
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    totals = Counter()
    eligibility_counts = Counter()
    semantic_pairs = Counter()

    graph_count = 0

    for graph_path in sorted(input_dir.glob("*.json")):
        graph = load_json(graph_path)
        edges = graph.get("edges", [])

        source_key, target_key, type_key = detect_edge_keys(edges)

        kept_edges = []
        seen_same_lane_pairs = set()

        for edge in edges:
            if relation_of(edge, type_key) != "same_lane_as":
                kept_edges.append(edge)
                continue

            source = str(edge.get(source_key))
            target = str(edge.get(target_key))

            canonical_source, canonical_target = sorted(
                [source, target]
            )

            pair_key = (
                canonical_source,
                canonical_target,
                edge.get("lane_id"),
            )

            if pair_key in seen_same_lane_pairs:
                totals["removed_symmetric_duplicate"] += 1
                continue

            seen_same_lane_pairs.add(pair_key)

            edge[source_key] = canonical_source
            edge[target_key] = canonical_target
            edge["symmetric_relation"] = True
            edge["canonicalized"] = True
            edge["canonicalization_version"] = (
                "same_lane_canonical_v1"
            )

            eligible, reason = question_eligibility(edge)
            edge["benchmark_eligible"] = eligible
            edge["eligibility_reason"] = reason

            eligibility_counts[reason] += 1

            if edge.get("verification_status") == "DERIVED_VALIDATED":
                semantic_pairs[
                    (
                        edge.get("subject_semantic_group"),
                        edge.get("object_semantic_group"),
                    )
                ] += 1

            totals["kept_same_lane_edge"] += 1
            kept_edges.append(edge)

        graph["edges"] = kept_edges

        graph.setdefault("parameters", {})
        graph["parameters"]["same_lane_canonicalization"] = {
            "version": "same_lane_canonical_v1",
            "relation_is_symmetric": True,
            "one_edge_per_unordered_pair": True,
            "ordinary_question_groups": sorted(
                ALLOWED_QUESTION_GROUPS
            ),
            "pedestrian_policy": (
                "retain as Layer-2 geometry but exclude from "
                "ordinary same-lane questions"
            ),
            "connector_policy": (
                "retain as world truth but mark ineligible for "
                "automatic ordinary-lane questions"
            ),
        }

        save_json(output_dir / graph_path.name, graph)
        graph_count += 1

    summary = {
        "graphs_written": graph_count,
        "counts": dict(totals),
        "eligibility_counts": dict(eligibility_counts),
        "validated_semantic_pairs": {
            f"{a} -> {b}": count
            for (a, b), count in semantic_pairs.items()
        },
        "output_dir": str(output_dir),
    }

    save_json(
        output_dir.parent / "same_lane_canonical_summary.json",
        summary,
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
