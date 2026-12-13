import argparse
from common import *
import csv
import json


def audit_graph(path: Path, cfg: dict) -> dict:
    graph = load_graph(path)
    nodes = get_nodes(graph)
    edges = get_edges(graph)

    samples = [
        n for n in nodes
        if node_type(n, cfg) == "Sample"
    ]
    camera_frames = [
        n for n in nodes
        if node_type(n, cfg) == "CameraFrame"
    ]
    agent_states = [
        n for n in nodes
        if node_type(n, cfg) == "AgentState"
    ]
    ego_states = [
        n for n in nodes
        if node_type(n, cfg) == "EgoState"
    ]
    agent_tracks = [
        n for n in nodes
        if node_type(n, cfg) == "AgentTrack"
    ]
    map_regions = [
        n for n in nodes
        if node_type(n, cfg) == "MapRegion"
    ]

    lanes = [
        n for n in map_regions
        if str(n.get("map_layer", "")).lower() == "lane"
    ]
    lane_connectors = [
        n for n in map_regions
        if str(n.get("map_layer", "")).lower()
        in {"lane_connector", "lane connector"}
    ]

    traffic_lights = [
        n for n in nodes
        if (
            node_type(n, cfg) == "TrafficLight"
            or "traffic_light" in str(n.get("map_layer", "")).lower()
            or "traffic_light" in str(n.get("category", "")).lower()
        )
    ]

    next_edges = [
        e for e in edges
        if edge_type(e, cfg) == "next_state"
    ]
    inside_edges = [
        e for e in edges
        if edge_type(e, cfg) == "inside"
    ]

    annotated_light_states = sum(
        first_present(
            n,
            ["state", "traffic_light_state", "color"]
        ) is not None
        for n in traffic_lights
    )

    return {
        "graph_id": infer_graph_id(path, graph),
        "path": str(path),

        "sample_count": len(samples),
        "camera_frame_count": len(camera_frames),
        "agent_state_count": len(agent_states),
        "agent_track_count": len(agent_tracks),
        "ego_state_count": len(ego_states),

        "lane_count": len(lanes),
        "lane_connector_count": len(lane_connectors),
        "inside_edge_count": len(inside_edges),
        "next_state_edge_count": len(next_edges),

        "traffic_light_count": len(traffic_lights),
        "annotated_traffic_light_state_count":
            annotated_light_states,

        "has_agent_tracks":
            bool(agent_tracks or next_edges),

        "has_timestamps":
            any(n.get("timestamp") is not None for n in samples)
            or any(
                n.get("timestamp") is not None
                for n in camera_frames
            ),

        "has_ego_poses":
            any(vector3(n) is not None for n in ego_states),

        "has_lane_polygons":
            any(polygon_from_node(n) is not None for n in lanes),

        "has_lane_connectors":
            bool(lane_connectors),

        "has_agent_heading":
            any(
                yaw_radians(n) is not None
                for n in agent_states
            ),

        "has_traffic_light_objects":
            bool(traffic_lights),

        "has_visible_traffic_lights":
            any(get_bbox_2d(n) is not None for n in traffic_lights),

        "has_traffic_light_state":
            annotated_light_states > 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = sorted(Path(".").glob(cfg["graph_glob"]))
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    records = [audit_graph(path, cfg) for path in paths]

    csv_path = output_dir / "world_truth_gap_audit.csv"
    if records:
        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(records[0].keys())
            )
            writer.writeheader()
            writer.writerows(records)

    coverage_fields = [
        "has_agent_tracks",
        "has_timestamps",
        "has_ego_poses",
        "has_lane_polygons",
        "has_lane_connectors",
        "has_agent_heading",
        "has_traffic_light_objects",
        "has_visible_traffic_lights",
        "has_traffic_light_state",
    ]

    summary = {
        "graph_count": len(records),
        "coverage": {
            field: sum(bool(r[field]) for r in records)
            for field in coverage_fields
        },
        "totals": {
            "samples": sum(r["sample_count"] for r in records),
            "camera_frames":
                sum(r["camera_frame_count"] for r in records),
            "agent_states":
                sum(r["agent_state_count"] for r in records),
            "agent_tracks":
                sum(r["agent_track_count"] for r in records),
            "lanes": sum(r["lane_count"] for r in records),
            "lane_connectors":
                sum(r["lane_connector_count"] for r in records),
            "traffic_lights":
                sum(r["traffic_light_count"] for r in records),
        },
    }

    save_json(
        output_dir / "world_truth_gap_summary.json",
        summary
    )

    print(json.dumps(summary, indent=2))
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
