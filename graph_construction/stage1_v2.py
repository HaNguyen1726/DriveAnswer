#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
from pyquaternion import Quaternion
from shapely.geometry import Point, Polygon
from nuscenes.nuscenes import NuScenes
from nuscenes.map_expansion.map_api import NuScenesMap
from nuscenes.utils.geometry_utils import BoxVisibility

SCHEMA_VERSION = "driveanswer-stage1-v2"
MAP_LAYERS = ["lane", "road_segment", "walkway", "ped_crossing", "lane_connector"]
DYNAMIC_PREFIXES = (
    "vehicle.car", "vehicle.truck", "vehicle.bus", "vehicle.trailer",
    "vehicle.construction", "vehicle.motorcycle", "vehicle.bicycle",
    "human.pedestrian",
)


def save_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def yaw(rotation: Sequence[float]) -> float:
    return float(Quaternion(rotation).yaw_pitch_roll[0])


def dist_xy(a: Sequence[float], b: Sequence[float]) -> float:
    return float(np.linalg.norm(np.asarray(a[:2], float) - np.asarray(b[:2], float)))


def global_to_ego(xy: Sequence[float], ego_xy: Sequence[float], ego_yaw: float) -> Tuple[float, float]:
    dx = float(xy[0]) - float(ego_xy[0])
    dy = float(xy[1]) - float(ego_xy[1])
    return (
        math.cos(ego_yaw) * dx + math.sin(ego_yaw) * dy,
        -math.sin(ego_yaw) * dx + math.cos(ego_yaw) * dy,
    )


def directional_relation(subject_xy, reference_xy, ego_xy, ego_yaw) -> str:
    sf, sl = global_to_ego(subject_xy, ego_xy, ego_yaw)
    rf, rl = global_to_ego(reference_xy, ego_xy, ego_yaw)
    df, dl = sf - rf, sl - rl
    if abs(dl) > abs(df) + 0.5:
        return "left_of" if dl > 0 else "right_of"
    return "ahead_of" if df > 0 else "behind"


def entity_role(category: str) -> str:
    return "DYNAMIC_AGENT" if category.startswith(DYNAMIC_PREFIXES) else "STATIC_OR_MOVABLE_OBJECT"


def make_node(node_id: str, node_type: str, source_type: str, **attrs: Any) -> Dict[str, Any]:
    return {
        "id": node_id,
        "node_type": node_type,
        "source_type": source_type,
        "verification_status": "source_record" if source_type.startswith("dataset") else "pending",
        **attrs,
    }


def make_edge(source: str, target: str, relation: str, layer: str, source_type: str, **attrs: Any) -> Dict[str, Any]:
    return {
        "source": source,
        "target": target,
        "relation": relation,
        "layer": layer,
        "source_type": source_type,
        "verification_status": "pending",
        **attrs,
    }


def sample_window(nusc: NuScenes, anchor: Mapping[str, Any], history: int, future: int):
    before, after = [], []
    tok = anchor.get("prev")
    for _ in range(history):
        if not tok:
            break
        item = nusc.get("sample", tok)
        before.append(item)
        tok = item.get("prev")
    before.reverse()
    tok = anchor.get("next")
    for _ in range(future):
        if not tok:
            break
        item = nusc.get("sample", tok)
        after.append(item)
        tok = item.get("next")
    return before + [anchor] + after


def map_polygon(nmap: NuScenesMap, layer: str, token: str):
    try:
        record = nmap.get(layer, token)
        polygon_token = record.get("polygon_token")
        if not polygon_token:
            return None
        poly = nmap.extract_polygon(polygon_token)
        if poly.is_empty:
            return None
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda p: p.area)
        return [[float(x), float(y)] for x, y in poly.exterior.coords]
    except Exception:
        return None


def project_ann(nusc: NuScenes, ann: Mapping[str, Any], sd_token: str):
    try:
        _, boxes, intrinsic = nusc.get_sample_data(
            sd_token,
            selected_anntokens=[ann["token"]],
            box_vis_level=BoxVisibility.ANY,
        )
    except Exception:
        return None
    if not boxes:
        return None
    corners = boxes[0].corners()
    pts = intrinsic @ corners
    valid = pts[2, :] > 0
    if not valid.any():
        return None
    pts[:2, valid] /= pts[2:3, valid]
    sd = nusc.get("sample_data", sd_token)
    width, height = float(sd["width"]), float(sd["height"])
    xs, ys = pts[0, valid], pts[1, valid]
    rx1, rx2 = float(xs.min()), float(xs.max())
    ry1, ry2 = float(ys.min()), float(ys.max())
    raw_area = max(0.0, rx2-rx1) * max(0.0, ry2-ry1)
    if raw_area <= 0:
        return None
    x1, x2 = max(0.0, rx1), min(width, rx2)
    y1, y2 = max(0.0, ry1), min(height, ry2)
    clipped_area = max(0.0, x2-x1) * max(0.0, y2-y1)
    if clipped_area <= 0:
        return None
    sides = []
    if rx1 < 0: sides.append("left")
    if ry1 < 0: sides.append("top")
    if rx2 > width: sides.append("right")
    if ry2 > height: sides.append("bottom")
    return {
        "bbox_2d": [x1, y1, x2, y2],
        "bbox_2d_unclipped": [rx1, ry1, rx2, ry2],
        "pixel_width": x2-x1,
        "pixel_height": y2-y1,
        "visible_fraction_estimate": clipped_area/raw_area,
        "boundary_clipped": bool(sides),
        "clipped_sides": sides,
        "width": int(width),
        "height": int(height),
    }


def build_one(nusc: NuScenes, nmap: NuScenesMap, anchor: Mapping[str, Any], args) -> Dict[str, Any]:
    scene = nusc.get("scene", anchor["scene_token"])
    log = nusc.get("log", scene["log_token"])
    window = sample_window(nusc, anchor, args.history, args.future)
    order = {s["token"]: i for i, s in enumerate(window)}

    nodes: Dict[str, Dict[str, Any]] = {}
    edges: List[Dict[str, Any]] = []
    track_states = defaultdict(list)
    positive_obs_by_state = defaultdict(list)
    anchor_state_ids = set()

    scene_id = f"scene:{scene['token']}"
    nodes[scene_id] = make_node(scene_id, "Scene", "dataset", token=scene["token"], name=scene["name"], location=log["location"])

    for sample in window:
        sample_id = f"sample:{sample['token']}"
        nodes[sample_id] = make_node(sample_id, "Sample", "dataset", token=sample["token"], timestamp=sample["timestamp"], sequence_index=order[sample["token"]], is_anchor=sample["token"] == anchor["token"])
        edges.append(make_edge(scene_id, sample_id, "contains_sample", "L1", "dataset"))

        cam_front = sample["data"].get("CAM_FRONT")
        ego_id = f"ego:{sample['token']}"
        ego_xy, ego_yaw = None, 0.0
        if cam_front:
            sd = nusc.get("sample_data", cam_front)
            pose = nusc.get("ego_pose", sd["ego_pose_token"])
            nodes[ego_id] = make_node(ego_id, "EgoState", "dataset", sample_token=sample["token"], translation=pose["translation"], rotation=pose["rotation"])
            edges.append(make_edge(sample_id, ego_id, "has_ego_state", "L1", "dataset"))
            ego_xy = pose["translation"][:2]
            ego_yaw = yaw(pose["rotation"])

        for channel, sd_token in sample["data"].items():
            if not channel.startswith("CAM_"):
                continue
            sd = nusc.get("sample_data", sd_token)
            frame_id = f"frame:{sd_token}"
            nodes[frame_id] = make_node(frame_id, "CameraFrame", "dataset", token=sd_token, sample_token=sample["token"], camera=channel, timestamp=sd["timestamp"], filename=sd["filename"], width=sd["width"], height=sd["height"])
            edges.append(make_edge(sample_id, frame_id, "has_frame", "L1", "dataset"))

        state_ids, dynamic_state_ids = [], []
        for ann_token in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_token)
            if ego_xy is not None and dist_xy(ann["translation"], ego_xy) > args.agent_radius_m:
                continue
            inst = nusc.get("instance", ann["instance_token"])
            category = nusc.get("category", inst["category_token"])["name"]
            role = entity_role(category)
            track_id = f"track:{ann['instance_token']}"
            if track_id not in nodes:
                nodes[track_id] = make_node(track_id, "AgentTrack", "dataset", token=ann["instance_token"], category=category, entity_role=role)
            state_id = f"agent:{ann_token}"
            nodes[state_id] = make_node(state_id, "AgentState", "dataset", token=ann_token, sample_token=sample["token"], instance_token=ann["instance_token"], category=category, entity_role=role, translation_global=ann["translation"], size=ann["size"], rotation=ann["rotation"], visibility_token=ann["visibility_token"], num_lidar_pts=ann["num_lidar_pts"], num_radar_pts=ann["num_radar_pts"])
            if ego_xy is not None:
                fwd, left = global_to_ego(ann["translation"][:2], ego_xy, ego_yaw)
                nodes[state_id]["ego_relative"] = {"forward_m": fwd, "left_m": left, "distance_m": math.hypot(fwd, left)}
            state_ids.append(state_id)
            if role == "DYNAMIC_AGENT":
                dynamic_state_ids.append(state_id)
            if sample["token"] == anchor["token"]:
                anchor_state_ids.add(state_id)
            track_states[track_id].append((order[sample["token"]], state_id))
            edges.append(make_edge(sample_id, state_id, "has_agent_state", "L1", "dataset"))
            edges.append(make_edge(state_id, track_id, "state_of", "L1", "dataset"))

            visible_cameras = []
            for channel, sd_token in sample["data"].items():
                if not channel.startswith("CAM_"):
                    continue
                frame_id = f"frame:{sd_token}"
                proj = project_ann(nusc, ann, sd_token)
                if proj is None:
                    continue
                visible_cameras.append(channel)
                if proj["visible_fraction_estimate"] < args.partial_visible_fraction:
                    rel, obs, cause = "partially_observed_in", "PARTIALLY_OBSERVABLE", "BOUNDARY_CLIPPED"
                elif proj["pixel_height"] < args.min_pixel_height:
                    rel, obs, cause = "partially_observed_in", "PARTIALLY_OBSERVABLE", "TOO_SMALL"
                else:
                    rel, obs, cause = "observed_in", "OBSERVABLE", None
                e = make_edge(state_id, frame_id, rel, "L3", "deterministic", support_mechanism="DIRECT", observability=obs, failure_cause=cause, **proj)
                edges.append(e)
                positive_obs_by_state[state_id].append(e)
            nodes[state_id]["visible_cameras"] = visible_cameras
            nodes[state_id]["outside_view_cameras"] = [c for c in args.camera_channels if c not in visible_cameras]

        if ego_xy is not None:
            nearby = nmap.get_records_in_radius(ego_xy[0], ego_xy[1], args.map_radius_m, [l for l in MAP_LAYERS if hasattr(nmap, l)])
            for layer, tokens in nearby.items():
                for token in tokens:
                    map_id = f"map:{layer}:{token}"
                    if map_id not in nodes:
                        nodes[map_id] = make_node(map_id, "MapRegion", "dataset_map", token=token, map_layer=layer, polygon_global=map_polygon(nmap, layer, token))

            for state_id in state_ids:
                point = Point(nodes[state_id]["translation_global"][:2])
                for map_id, map_node in list(nodes.items()):
                    if map_node.get("node_type") != "MapRegion" or not map_node.get("polygon_global"):
                        continue
                    poly = Polygon(map_node["polygon_global"])
                    if poly.contains(point):
                        edges.append(make_edge(state_id, map_id, "inside", "L2B", "deterministic"))
                    elif poly.distance(point) <= args.near_map_m:
                        edges.append(make_edge(state_id, map_id, "near_map_element", "L2B", "deterministic", distance_m=float(poly.distance(point))))

            ego_point = Point(ego_xy)
            for map_id, map_node in list(nodes.items()):
                if map_node.get("node_type") == "MapRegion" and map_node.get("polygon_global"):
                    poly = Polygon(map_node["polygon_global"])
                    if poly.contains(ego_point):
                        edges.append(make_edge(ego_id, map_id, "inside", "L2B", "deterministic"))

            for state_id in dynamic_state_ids:
                rel = directional_relation(nodes[state_id]["translation_global"][:2], ego_xy, ego_xy, ego_yaw)
                edges.append(make_edge(state_id, ego_id, rel, "L2A", "deterministic"))

            for i, a in enumerate(dynamic_state_ids):
                for b in dynamic_state_ids[i+1:]:
                    d = dist_xy(nodes[a]["translation_global"], nodes[b]["translation_global"])
                    if d > args.agent_pair_radius_m:
                        continue
                    edges.append(make_edge(a, b, "near", "L2A", "deterministic", distance_m=d))
                    edges.append(make_edge(b, a, "near", "L2A", "deterministic", distance_m=d))
                    rel = directional_relation(nodes[a]["translation_global"][:2], nodes[b]["translation_global"][:2], ego_xy, ego_yaw)
                    reverse = {"left_of":"right_of","right_of":"left_of","ahead_of":"behind","behind":"ahead_of"}[rel]
                    edges.append(make_edge(a, b, rel, "L2A", "deterministic"))
                    edges.append(make_edge(b, a, reverse, "L2A", "deterministic"))

    for track_id, ordered in track_states.items():
        ordered.sort()
        for (_, a), (_, b) in zip(ordered, ordered[1:]):
            edges.append(make_edge(a, b, "next_state", "L1", "dataset"))

    lane_members = defaultdict(set)
    for e in edges:
        if e["relation"] == "inside" and str(e["target"]).startswith("map:lane:"):
            lane_members[e["target"]].add(e["source"])
    for lane_id, members in lane_members.items():
        members = [m for m in members if m.startswith("ego:") or (m in nodes and nodes[m].get("entity_role") == "DYNAMIC_AGENT")]
        for i, a in enumerate(members):
            for b in members[i+1:]:
                edges.append(make_edge(a, b, "same_lane_as", "L2A", "deterministic", lane_id=lane_id))
                edges.append(make_edge(b, a, "same_lane_as", "L2A", "deterministic", lane_id=lane_id))

    anchor_frames = [n for n in nodes.values() if n.get("node_type") == "CameraFrame" and n.get("sample_token") == anchor["token"]]
    config_id = f"obsconfig:{anchor['token']}:all_cameras"
    nodes[config_id] = make_node(config_id, "ObservationConfiguration", "deterministic", sample_token=anchor["token"], configuration_type="ALL_CAMERAS", frame_ids=[f["id"] for f in anchor_frames])
    for state_id in anchor_state_ids:
        anchor_obs = [e for e in positive_obs_by_state.get(state_id, []) if nodes[e["target"]].get("sample_token") == anchor["token"]]
        if len(anchor_obs) >= 2:
            edges.append(make_edge(state_id, config_id, "cross_view_observed_in", "L3", "deterministic", support_mechanism="CROSS_VIEW", observability="OBSERVABLE", supporting_frames=[e["target"] for e in anchor_obs]))

    state_to_track = {state_id: track_id for track_id, ordered in track_states.items() for _, state_id in ordered}
    for state_id in anchor_state_ids:
        direct = [e for e in positive_obs_by_state.get(state_id, []) if nodes[e["target"]].get("sample_token") == anchor["token"] and e["relation"] == "observed_in"]
        if direct:
            continue
        track_id = state_to_track.get(state_id)
        if not track_id:
            continue
        support_frames = set()
        supporting_states = set()
        for _, other_state in track_states[track_id]:
            if other_state == state_id:
                continue
            for e in positive_obs_by_state.get(other_state, []):
                if nodes[e["target"]].get("sample_token") != anchor["token"]:
                    support_frames.add(e["target"])
                    supporting_states.add(other_state)
        for frame_id in sorted(support_frames):
            edges.append(make_edge(state_id, frame_id, "temporally_observed_in", "L3", "deterministic", support_mechanism="TEMPORAL", observability="OBSERVABLE", supporting_state_ids=sorted(supporting_states)))

    referenced = {x for e in edges for x in (e["source"], e["target"])}
    nodes = {nid:n for nid,n in nodes.items() if n.get("node_type") != "MapRegion" or nid in referenced}
    for i, e in enumerate(edges):
        e["id"] = f"edge:{i:06d}"

    return {
        "schema_version": SCHEMA_VERSION,
        "graph_id": f"graph:{anchor['token']}",
        "anchor_sample_token": anchor["token"],
        "scene_token": scene["token"],
        "scene_name": scene["name"],
        "location": log["location"],
        "window_sample_tokens": [s["token"] for s in window],
        "nodes": list(nodes.values()),
        "edges": edges,
        "parameters": {
            "history": args.history,
            "future": args.future,
            "agent_radius_m": args.agent_radius_m,
            "agent_pair_radius_m": args.agent_pair_radius_m,
            "map_radius_m": args.map_radius_m,
            "near_map_m": args.near_map_m,
            "min_pixel_height": args.min_pixel_height,
            "partial_visible_fraction": args.partial_visible_fraction,
            "camera_channels": list(args.camera_channels),
        },
    }


def cmd_build(args):
    args.camera_channels = ["CAM_FRONT","CAM_FRONT_RIGHT","CAM_BACK_RIGHT","CAM_BACK","CAM_BACK_LEFT","CAM_FRONT_LEFT"]
    nusc = NuScenes(version=args.version, dataroot=str(args.dataroot), verbose=True)
    cache = {}
    anchors = list(nusc.sample)
    if args.max_samples:
        anchors = anchors[:args.max_samples]
    manifest = []
    for i, sample in enumerate(anchors):
        scene = nusc.get("scene", sample["scene_token"])
        log = nusc.get("log", scene["log_token"])
        loc = log["location"]
        if loc not in cache:
            cache[loc] = NuScenesMap(dataroot=str(args.dataroot), map_name=loc)
        graph = build_one(nusc, cache[loc], sample, args)
        out = args.output / "graphs" / f"{sample['token']}.json"
        save_json(out, graph)
        manifest.append({"graph_id": graph["graph_id"], "sample_token": sample["token"], "scene_name": graph["scene_name"], "location": graph["location"], "path": str(out), "node_count": len(graph["nodes"]), "edge_count": len(graph["edges"])})
        print(f"[{i+1}/{len(anchors)}] {sample['token']}")
    save_jsonl(args.output / "manifest.jsonl", manifest)
    save_json(args.output / "build_summary.json", {"graphs_built": len(manifest), "schema_version": SCHEMA_VERSION})


def cmd_diagnose(args):
    paths = sorted(args.graphs_dir.glob("*.json"))
    node_totals, edge_totals = Counter(), Counter()
    graphs_with_node, graphs_with_edge = Counter(), Counter()
    locations, cameras, categories, isolated_by_type = Counter(), Counter(), Counter(), Counter()
    invalid_refs = 0
    graph_local_occurrences = 0
    unique_agent_tokens, unique_track_tokens, unique_sample_tokens, unique_frame_tokens = set(), set(), set(), set()
    anchor_projected = anchor_unprojected = 0
    with_vehicle = with_pedestrian = with_crossing = 0
    per_graph = []

    for path in paths:
        g = load_json(path)
        nodes = {n["id"]: n for n in g["nodes"]}
        edges = g["edges"]
        locations[g.get("location", "UNKNOWN")] += 1
        nt = Counter(n.get("node_type", "UNKNOWN") for n in nodes.values())
        et = Counter(e.get("relation", "UNKNOWN") for e in edges)
        node_totals.update(nt); edge_totals.update(et)
        graphs_with_node.update(nt.keys()); graphs_with_edge.update(et.keys())
        unique_sample_tokens.update(g.get("window_sample_tokens", []))
        cats = []
        for n in nodes.values():
            if n.get("node_type") == "AgentState":
                graph_local_occurrences += 1; unique_agent_tokens.add(n.get("token")); cats.append(str(n.get("category", "")))
            elif n.get("node_type") == "AgentTrack":
                unique_track_tokens.add(n.get("token"))
            elif n.get("node_type") == "CameraFrame":
                unique_frame_tokens.add(n.get("token")); cameras[n.get("camera")] += 1
        categories.update(cats)
        with_vehicle += int(any(c.startswith("vehicle.") for c in cats))
        with_pedestrian += int(any(c.startswith("human.pedestrian") for c in cats))
        with_crossing += int(any(n.get("node_type") == "MapRegion" and n.get("map_layer") == "ped_crossing" for n in nodes.values()))
        degree = Counter(); graph_invalid = 0
        for e in edges:
            s, t = e.get("source"), e.get("target")
            if s not in nodes or t not in nodes:
                invalid_refs += 1; graph_invalid += 1
            else:
                degree[s] += 1; degree[t] += 1
        for nid, n in nodes.items():
            if degree[nid] == 0:
                isolated_by_type[n.get("node_type", "UNKNOWN")] += 1
        anchor = g["anchor_sample_token"]
        anchor_states = [nid for nid,n in nodes.items() if n.get("node_type") == "AgentState" and n.get("sample_token") == anchor]
        observed = {e["source"] for e in edges if e.get("relation") in {"observed_in","partially_observed_in"} and e.get("source") in anchor_states and nodes[e["target"]].get("sample_token") == anchor}
        anchor_projected += len(observed); anchor_unprojected += len(set(anchor_states)-observed)
        per_graph.append({"graph_id": g["graph_id"], "scene_name": g["scene_name"], "location": g["location"], "node_count": len(nodes), "edge_count": len(edges), "invalid_references": graph_invalid, "isolated_nodes": sum(1 for nid in nodes if degree[nid] == 0)})

    result = {
        "graphs_processed": len(paths),
        "graphs_with_vehicles": with_vehicle,
        "graphs_with_pedestrians": with_pedestrian,
        "graphs_with_crossings": with_crossing,
        "anchor_agent_states_projected": anchor_projected,
        "anchor_agent_states_not_projected": anchor_unprojected,
        "invalid_references": invalid_refs,
        "isolated_nodes_by_type": dict(isolated_by_type),
        "graph_local_agent_state_occurrences": graph_local_occurrences,
        "unique_agent_state_tokens": len(unique_agent_tokens),
        "unique_agent_track_tokens": len(unique_track_tokens),
        "unique_sample_tokens": len(unique_sample_tokens),
        "unique_frame_tokens": len(unique_frame_tokens),
        "node_totals": dict(node_totals),
        "edge_totals": dict(edge_totals),
        "graphs_containing_node_type": dict(graphs_with_node),
        "graphs_containing_edge_type": dict(graphs_with_edge),
        "distribution_by_location": dict(locations),
        "distribution_by_camera": dict(cameras),
        "distribution_by_agent_category": dict(categories),
        "per_graph": per_graph,
    }
    save_json(args.output, result)
    print(json.dumps(result, indent=2))


def anchor_complexity(g):
    anchor = g["anchor_sample_token"]
    nodes = [n for n in g["nodes"] if n.get("node_type") == "AgentState" and n.get("sample_token") == anchor and n.get("entity_role") == "DYNAMIC_AGENT"]
    return {
        "anchor_dynamic_agents": len(nodes),
        "anchor_vehicles": sum(str(n.get("category", "")).startswith("vehicle.") for n in nodes),
        "anchor_pedestrians": sum(str(n.get("category", "")).startswith("human.pedestrian") for n in nodes),
    }


def cmd_sample_audit(args):
    random.seed(args.seed)
    rows = []
    for path in sorted(args.graphs_dir.glob("*.json")):
        g = load_json(path)
        c = anchor_complexity(g)
        rows.append({"graph_id": g["graph_id"], "scene_name": g["scene_name"], "sample_token": g["anchor_sample_token"], "location": g["location"], "path": str(path), **c, "has_crossing": any(n.get("node_type") == "MapRegion" and n.get("map_layer") == "ped_crossing" for n in g["nodes"]), "partial_count": sum(e.get("relation") == "partially_observed_in" for e in g["edges"]), "temporal_count": sum(e.get("relation") == "temporally_observed_in" for e in g["edges"]), "cross_view_count": sum(e.get("relation") == "cross_view_observed_in" for e in g["edges"])})
    buckets = {
        "simple": [r for r in rows if r["anchor_dynamic_agents"] <= 5],
        "moderate": [r for r in rows if 6 <= r["anchor_dynamic_agents"] <= 12],
        "crowded": [r for r in rows if r["anchor_dynamic_agents"] > 12],
        "pedestrian_heavy": [r for r in rows if r["anchor_pedestrians"] >= 4],
        "intersection": [r for r in rows if r["has_crossing"]],
        "difficult_visibility": [r for r in rows if r["partial_count"] > 0 or r["temporal_count"] > 0],
    }
    selected = []
    for name, candidates in buckets.items():
        random.shuffle(candidates)
        selected.extend({"audit_bucket": name, **r} for r in candidates[:args.per_bucket])
    save_jsonl(args.output / "audit_manifest.jsonl", selected)
    save_json(args.output / "audit_summary.json", {"requested_per_bucket": args.per_bucket, "available_counts": {k:len(v) for k,v in buckets.items()}, "selected_counts": dict(Counter(r["audit_bucket"] for r in selected)), "total_selected": len(selected)})
    template = []
    for r in selected:
        template.append({**r, "selected_agents_complete": None, "boxes_correct": None, "map_membership_sensible": None, "relative_relations_correct": None, "cross_view_links_consistent": None, "temporal_links_consistent": None, "graph_density_appropriate": None, "reviewer_notes": "", "review_status": "PENDING"})
    save_jsonl(args.output / "human_review_template.jsonl", template)


def cmd_triage(args):
    rows = []
    for path in sorted(args.graphs_dir.glob("*.json")):
        g = load_json(path)
        nodes = {n["id"]: n for n in g["nodes"]}
        anchor = g["anchor_sample_token"]
        direct, temporal, cross = defaultdict(list), defaultdict(list), defaultdict(list)
        for e in g["edges"]:
            if e.get("relation") in {"observed_in","partially_observed_in"} and nodes[e["target"]].get("sample_token") == anchor:
                direct[e["source"]].append(e)
            elif e.get("relation") == "temporally_observed_in":
                temporal[e["source"]].append(e)
            elif e.get("relation") == "cross_view_observed_in":
                cross[e["source"]].append(e)
        for nid, n in nodes.items():
            if n.get("node_type") != "AgentState" or n.get("sample_token") != anchor:
                continue
            d, t, c = direct.get(nid, []), temporal.get(nid, []), cross.get(nid, [])
            if d:
                worst_fraction = min(float(e.get("visible_fraction_estimate", 1.0)) for e in d)
                min_height = min(float(e.get("pixel_height", 0.0)) for e in d)
                if worst_fraction < args.expert_visible_fraction:
                    route, reason = "OBSERVATION_EXPERT", "SUBSTANTIAL_BOUNDARY_CLIPPING"
                elif min_height < args.small_pixel_height:
                    route, reason = "OBSERVATION_EXPERT", "TOO_SMALL"
                elif c:
                    route, reason = "AUTO_CROSS_VIEW", "MULTI_CAMERA_SUPPORT"
                else:
                    route, reason = "AUTO_DIRECT", "CLEAR_SINGLE_VIEW"
            elif t:
                route, reason = "AUTO_TEMPORAL", "VISIBLE_IN_OTHER_TIME"
            else:
                route, reason = "AUTO_UNAVAILABLE", "OUTSIDE_ALL_SELECTED_VIEWS"
            rows.append({"graph_id": g["graph_id"], "scene_name": g["scene_name"], "sample_token": anchor, "agent_state_id": nid, "category": n.get("category"), "entity_role": n.get("entity_role"), "route": route, "reason": reason, "direct_observations": len(d), "temporal_support_edges": len(t), "cross_view_support_edges": len(c), "requires_expert": route == "OBSERVATION_EXPERT", "expert_observability": None, "expert_failure_cause": None, "expert_confidence": None, "human_verification_status": "PENDING", "human_notes": ""})
    save_jsonl(args.output, rows)
    print(json.dumps({"triage_records": len(rows), "routes": dict(Counter(r["route"] for r in rows)), "reasons": dict(Counter(r["reason"] for r in rows)), "output": str(args.output)}, indent=2))


def parser():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--dataroot", type=Path, required=True)
    b.add_argument("--version", default="v1.0-mini")
    b.add_argument("--output", type=Path, required=True)
    b.add_argument("--history", type=int, default=2)
    b.add_argument("--future", type=int, default=2)
    b.add_argument("--agent-radius-m", type=float, default=45.0)
    b.add_argument("--agent-pair-radius-m", type=float, default=15.0)
    b.add_argument("--map-radius-m", type=float, default=45.0)
    b.add_argument("--near-map-m", type=float, default=6.0)
    b.add_argument("--min-pixel-height", type=float, default=8.0)
    b.add_argument("--partial-visible-fraction", type=float, default=0.40)
    b.add_argument("--max-samples", type=int)
    b.set_defaults(func=cmd_build)
    d = sub.add_parser("diagnose")
    d.add_argument("--graphs-dir", type=Path, required=True)
    d.add_argument("--output", type=Path, required=True)
    d.set_defaults(func=cmd_diagnose)
    a = sub.add_parser("sample-audit")
    a.add_argument("--graphs-dir", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--per-bucket", type=int, default=20)
    a.add_argument("--seed", type=int, default=7)
    a.set_defaults(func=cmd_sample_audit)
    t = sub.add_parser("triage")
    t.add_argument("--graphs-dir", type=Path, required=True)
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--small-pixel-height", type=float, default=14.0)
    t.add_argument("--expert-visible-fraction", type=float, default=0.40)
    t.set_defaults(func=cmd_triage)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    args.func(args)
