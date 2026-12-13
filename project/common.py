from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import yaml


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_graph(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def append_jsonl(path, records: Iterable[dict]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def first_present(d, keys: Sequence[str], default=None):
    for key in keys:
        if key in d:
            return d[key]
    return default


def get_nodes(graph):
    nodes = graph.get("nodes", [])
    return list(nodes.values()) if isinstance(nodes, dict) else list(nodes)


def get_edges(graph):
    edges = graph.get("edges", [])
    return list(edges.values()) if isinstance(edges, dict) else list(edges)


def node_type(node, cfg):
    return str(first_present(node, cfg["schema"]["node_type_keys"], ""))


def node_id(node, cfg):
    return str(first_present(node, cfg["schema"]["node_id_keys"], ""))


def edge_type(edge, cfg):
    return str(first_present(edge, cfg["schema"]["edge_type_keys"], ""))


def edge_source(edge, cfg):
    return str(first_present(edge, cfg["schema"]["source_keys"], ""))


def edge_target(edge, cfg):
    return str(first_present(edge, cfg["schema"]["target_keys"], ""))


def type_matches(value, allowed):
    return any(str(value).lower() == str(x).lower() for x in allowed)


def relation_matches(value, allowed):
    return any(str(value).lower() == str(x).lower() for x in allowed)


def vector3(obj, keys=("translation_global", "translation", "position", "center")):
    for key in keys:
        value = obj.get(key)
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            return (
                float(value[0]),
                float(value[1]),
                float(value[2]) if len(value) > 2 else 0.0,
            )
        if isinstance(value, dict) and "x" in value and "y" in value:
            return (
                float(value["x"]),
                float(value["y"]),
                float(value.get("z", 0.0)),
            )
    return None


def build_sample_timestamp_index(graph):
    return {
        str(n["token"]): float(n["timestamp"]) / 1e6
        for n in get_nodes(graph)
        if n.get("node_type") == "Sample"
        and n.get("token") is not None
        and n.get("timestamp") is not None
    }


def timestamp_seconds(node, sample_timestamp_index=None):
    value = first_present(node, ["timestamp", "time", "timestamp_us"])
    if value is not None:
        value = float(value)
        return value / 1e6 if value > 1e12 else value

    if sample_timestamp_index is not None:
        sample_token = node.get("sample_token")
        if sample_token in sample_timestamp_index:
            return sample_timestamp_index[sample_token]

    return None


def yaw_radians(node):
    if "yaw" in node:
        return float(node["yaw"])
    if "heading" in node:
        return float(node["heading"])

    q = node.get("rotation")
    if isinstance(q, (list, tuple)) and len(q) == 4:
        w, x, y, z = map(float, q)
        siny = 2.0 * (w * z + x * y)
        cosy = 1.0 - 2.0 * (y * y + z * z)
        return math.atan2(siny, cosy)

    return None


def ground_distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def infer_graph_id(path, graph):
    return str(
        graph.get("graph_id")
        or graph.get("anchor_sample_token")
        or Path(path).stem
    )


def get_track_id(node):
    return first_present(
        node,
        ["instance_token", "track_id", "instance_id", "track_token"],
    )


def get_sample_id(node):
    return first_present(node, ["sample_token", "sample_id", "frame_id"])


def get_category(node):
    return first_present(
        node,
        ["category", "category_name", "class_name", "object_type"],
    )


def get_bbox_2d(node):
    return first_present(node, ["bbox_2d", "box_2d", "bbox"])


def polygon_from_node(node):
    value = first_present(
        node,
        ["polygon_global", "polygon", "vertices", "exterior"],
    )
    if isinstance(value, list) and len(value) >= 3:
        return [
            (
                float(p["x"]) if isinstance(p, dict) else float(p[0]),
                float(p["y"]) if isinstance(p, dict) else float(p[1]),
            )
            for p in value
        ]
    return None


def point_in_polygon(point, polygon):
    x, y = point
    inside = False
    j = len(polygon) - 1

    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i

    return inside


def point_segment_distance(p, a, b):
    px, py = p
    ax, ay = a
    bx, by = b

    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay

    denom = vx * vx + vy * vy
    if denom <= 1e-12:
        return math.hypot(px - ax, py - ay)

    t = max(0.0, min(1.0, (wx * vx + wy * vy) / denom))
    qx, qy = ax + t * vx, ay + t * vy
    return math.hypot(px - qx, py - qy)


def point_polygon_distance(point, polygon):
    if point_in_polygon(point, polygon):
        return 0.0

    return min(
        point_segment_distance(
            point,
            polygon[i],
            polygon[(i + 1) % len(polygon)],
        )
        for i in range(len(polygon))
    )


def angular_difference_deg(a, b):
    d = abs((a - b + math.pi) % (2 * math.pi) - math.pi)
    return math.degrees(d)
