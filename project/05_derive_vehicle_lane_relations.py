import argparse
import json
from collections import defaultdict
from pathlib import Path

from common import *


def load_agent_associations(path):
    by_graph_sample = defaultdict(dict)

    with Path(path).open() as f:
        for line in f:
            row = json.loads(line)

            category = str(row.get("category", ""))
            valid = (
                category.startswith("vehicle.")
                and row.get("association_type") == "INSIDE"
                and row.get("confidence") == "HIGH"
                and row.get("lane_id")
            )

            if not valid:
                continue

            key = (
                row["graph_id"],
                row.get("sample_id"),
            )
            by_graph_sample[key][row["agent_state_id"]] = row

    return by_graph_sample


def get_lane_candidates(graph, cfg):
    candidates = []

    for node in get_nodes(graph):
        if node_type(node, cfg) != "MapRegion":
            continue

        map_layer = str(node.get("map_layer", "")).lower()
        if map_layer not in {"lane", "lane_connector"}:
            continue

        polygon = polygon_from_node(node)
        if not polygon:
            continue

        candidates.append({
            "node": node,
            "polygon": polygon,
            "lane_id": node_id(node, cfg),
            "lane_kind": (
                "LANE_CONNECTOR"
                if map_layer == "lane_connector"
                else "LANE"
            ),
        })

    return candidates


def associate_ego_state(ego_state, lane_candidates, cfg):
    position = vector3(ego_state)
    if position is None:
        return None

    point = (position[0], position[1])
    ego_yaw = yaw_radians(ego_state)

    matches = []

    for candidate in lane_candidates:
        polygon = candidate["polygon"]

        if not point_in_polygon(point, polygon):
            continue

        lane_yaw = yaw_radians(candidate["node"])
        heading_difference = None

        if ego_yaw is not None and lane_yaw is not None:
            heading_difference = angular_difference_deg(
                ego_yaw,
                lane_yaw,
            )

            if (
                heading_difference
                > cfg["lane_heading_threshold_deg"]
            ):
                continue

        score = (
            heading_difference
            if heading_difference is not None
            else 999.0
        )

        matches.append((score, candidate, heading_difference))

    if not matches:
        return None

    matches.sort(key=lambda item: item[0])
    _, best, heading_difference = matches[0]

    return {
        "ego_state_id": node_id(ego_state, cfg),
        "sample_id": get_sample_id(ego_state),
        "lane_id": best["lane_id"],
        "lane_kind": best["lane_kind"],
        "association_type": "INSIDE",
        "heading_difference_deg": heading_difference,
        "confidence": "HIGH",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--lane-associations",
        default="driveanswer_world_truth_output/lane_associations.jsonl",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    ego_output = output_dir / "ego_lane_associations.jsonl"
    relation_output = output_dir / "vehicle_lane_relations.jsonl"

    ego_output.unlink(missing_ok=True)
    relation_output.unlink(missing_ok=True)

    agent_associations = load_agent_associations(
        args.lane_associations
    )

    ego_count = 0
    relation_count = 0

    for graph_path in sorted(
        Path(".").glob(cfg["graph_glob"])
    ):
        graph = load_graph(graph_path)
        graph_id = infer_graph_id(graph_path, graph)

        lane_candidates = get_lane_candidates(graph, cfg)

        ego_by_sample = {}

        for node in get_nodes(graph):
            if node_type(node, cfg) != "EgoState":
                continue

            association = associate_ego_state(
                node,
                lane_candidates,
                cfg,
            )

            if association is None:
                continue

            association["graph_id"] = graph_id
            association["derivation_version"] = "ego_lane_v1"

            ego_by_sample[association["sample_id"]] = association
            append_jsonl(ego_output, [association])
            ego_count += 1

        for sample_id, ego_assoc in ego_by_sample.items():
            key = (graph_id, sample_id)
            vehicle_rows = agent_associations.get(key, {})

            vehicles_by_lane = defaultdict(list)

            for agent_state_id, row in vehicle_rows.items():
                vehicles_by_lane[row["lane_id"]].append(row)

                relation = (
                    "IN_EGO_LANE"
                    if row["lane_id"] == ego_assoc["lane_id"]
                    else "DIFFERENT_LANE"
                )

                record = {
                    "graph_id": graph_id,
                    "sample_id": sample_id,
                    "agent_state_id": agent_state_id,
                    "track_id": row.get("track_id"),
                    "category": row.get("category"),
                    "agent_lane_id": row["lane_id"],
                    "agent_lane_kind": row.get("lane_kind"),
                    "ego_lane_id": ego_assoc["lane_id"],
                    "ego_lane_kind": ego_assoc["lane_kind"],
                    "ego_lane_relation": relation,
                    "world_truth_confidence": "HIGH",
                    "derivation_version":
                        "vehicle_lane_relation_v1",
                }

                append_jsonl(relation_output, [record])
                relation_count += 1

            for lane_id, vehicles in vehicles_by_lane.items():
                if len(vehicles) < 2:
                    continue

                for i in range(len(vehicles)):
                    for j in range(i + 1, len(vehicles)):
                        a = vehicles[i]
                        b = vehicles[j]

                        pair_record = {
                            "graph_id": graph_id,
                            "sample_id": sample_id,
                            "subject_agent_state_id":
                                a["agent_state_id"],
                            "object_agent_state_id":
                                b["agent_state_id"],
                            "subject_track_id": a.get("track_id"),
                            "object_track_id": b.get("track_id"),
                            "lane_id": lane_id,
                            "lane_kind": a.get("lane_kind"),
                            "relation": "SAME_LANE_AS",
                            "world_truth_confidence": "HIGH",
                            "derivation_version":
                                "same_lane_pair_v1",
                        }

                        append_jsonl(
                            relation_output,
                            [pair_record],
                        )
                        relation_count += 1

    print(f"Wrote {ego_count} ego-lane associations")
    print(f"Wrote {relation_count} vehicle-lane relations")
    print("Outputs:")
    print(" ", ego_output)
    print(" ", relation_output)


if __name__ == "__main__":
    main()
