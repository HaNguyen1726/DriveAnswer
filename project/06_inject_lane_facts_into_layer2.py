import argparse
import json
from collections import defaultdict
from pathlib import Path

from common import *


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


def make_edge(
    source,
    target,
    relation,
    source_key,
    target_key,
    type_key,
    **attributes,
):
    edge = {
        source_key: source,
        target_key: target,
        type_key: relation,
        "source_type": "deterministic_derivation",
        "verification_status": "derived_validated",
        "derivation_version": "lane_facts_v1",
    }
    edge.update(attributes)
    return edge


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--lane-associations",
        default=(
            "driveanswer_world_truth_output/"
            "lane_associations.jsonl"
        ),
    )
    parser.add_argument(
        "--ego-lane-associations",
        default=(
            "driveanswer_world_truth_output/"
            "ego_lane_associations.jsonl"
        ),
    )
    parser.add_argument(
        "--vehicle-lane-relations",
        default=(
            "driveanswer_world_truth_output/"
            "vehicle_lane_relations.jsonl"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="../driveanswer_stage1_v2_lane_enriched/graphs",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    agent_lane_by_graph = defaultdict(list)
    ego_lane_by_graph = defaultdict(list)
    relation_by_graph = defaultdict(list)

    # High-confidence INSIDE associations only.
    for row in load_jsonl(args.lane_associations):
        if (
            row.get("association_type") == "INSIDE"
            and row.get("confidence") == "HIGH"
            and row.get("lane_id")
        ):
            agent_lane_by_graph[row["graph_id"]].append(row)

    for row in load_jsonl(args.ego_lane_associations):
        if (
            row.get("association_type") == "INSIDE"
            and row.get("confidence") == "HIGH"
            and row.get("lane_id")
        ):
            ego_lane_by_graph[row["graph_id"]].append(row)

    for row in load_jsonl(args.vehicle_lane_relations):
        if (
            row.get("world_truth_confidence") == "HIGH"
            and (
                row.get("ego_lane_relation") == "IN_EGO_LANE"
                or row.get("relation") == "SAME_LANE_AS"
            )
        ):
            relation_by_graph[row["graph_id"]].append(row)

    written = 0
    edge_counts = defaultdict(int)

    for graph_path in sorted(
        Path(".").glob(cfg["graph_glob"])
    ):
        graph = load_graph(graph_path)
        graph_id = infer_graph_id(graph_path, graph)

        nodes = get_nodes(graph)
        edges = get_edges(graph)
        node_ids = {node_id(n, cfg) for n in nodes}

        source_key, target_key, type_key = detect_edge_keys(edges)

        existing = {
            (
                str(e.get(source_key)),
                str(e.get(target_key)),
                str(e.get(type_key)),
            )
            for e in edges
        }

        new_edges = []

        # AgentState -> MapRegion
        for row in agent_lane_by_graph.get(graph_id, []):
            source = row["agent_state_id"]
            target = row["lane_id"]

            if source not in node_ids or target not in node_ids:
                continue

            key = (source, target, "assigned_to_lane")
            if key in existing:
                continue

            new_edges.append(
                make_edge(
                    source,
                    target,
                    "assigned_to_lane",
                    source_key,
                    target_key,
                    type_key,
                    lane_kind=row.get("lane_kind"),
                    association_type="INSIDE",
                    confidence="HIGH",
                    semantic_group=semantic_group(
                        row.get("category")
                    ),
                )
            )
            existing.add(key)
            edge_counts["assigned_to_lane_agent"] += 1

        # EgoState -> MapRegion
        ego_by_sample = {}

        for row in ego_lane_by_graph.get(graph_id, []):
            source = row["ego_state_id"]
            target = row["lane_id"]

            if source not in node_ids or target not in node_ids:
                continue

            ego_by_sample[row["sample_id"]] = source

            key = (source, target, "assigned_to_lane")
            if key not in existing:
                new_edges.append(
                    make_edge(
                        source,
                        target,
                        "assigned_to_lane",
                        source_key,
                        target_key,
                        type_key,
                        lane_kind=row.get("lane_kind"),
                        association_type="INSIDE",
                        confidence="HIGH",
                    )
                )
                existing.add(key)
                edge_counts["assigned_to_lane_ego"] += 1

        # AgentState -> EgoState and AgentState -> AgentState
        for row in relation_by_graph.get(graph_id, []):
            if row.get("ego_lane_relation") == "IN_EGO_LANE":
                source = row["agent_state_id"]
                target = ego_by_sample.get(row["sample_id"])

                if not target:
                    continue

                relation = "in_ego_lane"
                attributes = {
                    "agent_lane_id": row.get("agent_lane_id"),
                    "ego_lane_id": row.get("ego_lane_id"),
                    "lane_kind": row.get("agent_lane_kind"),
                    "semantic_group": semantic_group(
                        row.get("category")
                    ),
                }

            elif row.get("relation") == "SAME_LANE_AS":
                # Keep connector cases, but mark them explicitly so
                # Layer-4 selection can exclude or separately sample them.
                source = row["subject_agent_state_id"]
                target = row["object_agent_state_id"]
                relation = "same_lane_as"
                attributes = {
                    "lane_id": row.get("lane_id"),
                    "lane_kind": row.get("lane_kind"),
                    "intersection_sensitive": (
                        row.get("lane_kind") == "LANE_CONNECTOR"
                    ),
                }

            else:
                continue

            if source not in node_ids or target not in node_ids:
                continue

            key = (source, target, relation)
            if key in existing:
                continue

            new_edges.append(
                make_edge(
                    source,
                    target,
                    relation,
                    source_key,
                    target_key,
                    type_key,
                    confidence="HIGH",
                    **attributes,
                )
            )
            existing.add(key)
            edge_counts[relation] += 1

        graph["edges"] = edges + new_edges

        graph.setdefault("parameters", {})
        graph["parameters"]["lane_fact_enrichment"] = {
            "version": "lane_facts_v1",
            "agent_lane_policy": (
                "INSIDE + HIGH confidence only"
            ),
            "cyclist_policy": (
                "vehicle.bicycle represented as CYCLIST"
            ),
            "connector_policy": (
                "retained with intersection_sensitive=true"
            ),
        }

        output_path = output_dir / graph_path.name
        save_json(output_path, graph)
        written += 1

    summary = {
        "graphs_written": written,
        "edge_counts": dict(edge_counts),
        "output_dir": str(output_dir),
    }

    save_json(
        output_dir.parent / "lane_enrichment_summary.json",
        summary,
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
