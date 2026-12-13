import argparse
from pathlib import Path

from common import *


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

        lane_kind = (
            "LANE_CONNECTOR"
            if map_layer == "lane_connector"
            else "LANE"
        )

        candidates.append((node, polygon, lane_kind))

    return candidates


def choose_lane(agent, candidates, cfg):
    position = vector3(agent)
    if position is None:
        return None

    point = (position[0], position[1])
    agent_yaw = yaw_radians(agent)
    scored = []

    for lane, polygon, lane_kind in candidates:
        inside = point_in_polygon(point, polygon)
        distance = point_polygon_distance(point, polygon)

        if not inside and distance > cfg["lane_nearest_threshold_m"]:
            continue

        lane_yaw = yaw_radians(lane)
        heading_difference = None

        if agent_yaw is not None and lane_yaw is not None:
            heading_difference = angular_difference_deg(
                agent_yaw,
                lane_yaw,
            )

            if (
                heading_difference
                > cfg["lane_heading_threshold_deg"]
            ):
                continue

        score = (
            0 if inside else 1,
            distance,
            heading_difference
            if heading_difference is not None
            else 999.0,
        )

        scored.append(
            (
                score,
                lane,
                lane_kind,
                inside,
                distance,
                heading_difference,
            )
        )

    if not scored:
        return {
            "association_status": "NO_LANE_ASSOCIATION",
            "lane_id": None,
            "lane_kind": None,
            "association_type": None,
            "distance_to_lane_m": None,
            "heading_difference_deg": None,
            "confidence": "NONE",
        }

    scored.sort(key=lambda item: item[0])

    (
        _,
        lane,
        lane_kind,
        inside,
        distance,
        heading_difference,
    ) = scored[0]

    confidence = (
        "HIGH"
        if inside
        and (
            heading_difference is None
            or heading_difference <= 20.0
        )
        else "MEDIUM"
    )

    return {
        "association_status": "ASSOCIATED",
        "lane_id": node_id(lane, cfg),
        "lane_kind": lane_kind,
        "association_type": (
            "INSIDE"
            if inside
            else "NEAREST_COMPATIBLE"
        ),
        "distance_to_lane_m": distance,
        "heading_difference_deg": heading_difference,
        "confidence": confidence,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_path = (
        Path(cfg["output_dir"]) / "lane_associations.jsonl"
    )
    output_path.unlink(missing_ok=True)

    total = 0

    for graph_path in sorted(
        Path(".").glob(cfg["graph_glob"])
    ):
        graph = load_graph(graph_path)
        graph_id = infer_graph_id(graph_path, graph)
        candidates = get_lane_candidates(graph, cfg)

        records = []

        for node in get_nodes(graph):
            if node_type(node, cfg) != "AgentState":
                continue

            result = choose_lane(node, candidates, cfg)
            if result is None:
                continue

            records.append({
                "graph_id": graph_id,
                "agent_state_id": node_id(node, cfg),
                "track_id": get_track_id(node),
                "sample_id": get_sample_id(node),
                "category": get_category(node),
                **result,
                "derivation_version": "lane_assoc_v2",
            })

        append_jsonl(output_path, records)
        total += len(records)

    print(f"Wrote {total} records to {output_path}")


if __name__ == "__main__":
    main()
