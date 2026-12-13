#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


OBSERVATION_RELATIONS = {
    "observed_in",
    "partially_observed_in",
}


def load_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def first_present(mapping, keys, default=None):
    if not isinstance(mapping, dict):
        return default

    for key in keys:
        value = mapping.get(key)

        if value is not None:
            return value

    return default


def node_id(node):
    return first_present(
        node,
        ["id", "node_id", "token"],
    )


def node_type(node):
    return first_present(
        node,
        ["node_type", "type"],
    )


def edge_relation(edge):
    return first_present(
        edge,
        ["relation", "edge_type", "type", "label"],
    )


def edge_source(edge):
    return first_present(
        edge,
        ["source", "src", "from"],
    )


def edge_target(edge):
    return first_present(
        edge,
        ["target", "dst", "to"],
    )


def state_sort_key(state):
    timestamp = state.get("timestamp")

    return (
        timestamp is None,
        timestamp or 0,
        str(state.get("sample_token") or ""),
        str(node_id(state) or ""),
    )


def build_indexes(graph):
    states = {}
    tracks = {}
    frames = {}

    states_by_track = defaultdict(list)
    track_by_instance = {}
    cameras_by_state = defaultdict(set)

    for node in graph.get("nodes", []):
        identifier = node_id(node)

        if identifier is None:
            continue

        identifier = str(identifier)
        ntype = node_type(node)

        if ntype == "AgentState":
            states[identifier] = node

        elif ntype == "AgentTrack":
            tracks[identifier] = node

            for field in [
                "token",
                "instance_token",
                "track_id",
                "track_token",
            ]:
                value = node.get(field)

                if value is not None:
                    track_by_instance[str(value)] = identifier

        elif ntype == "CameraFrame":
            frames[identifier] = node

    for edge in graph.get("edges", []):
        relation = edge_relation(edge)
        source = edge_source(edge)
        target = edge_target(edge)

        source = str(source) if source is not None else None
        target = str(target) if target is not None else None

        if relation == "state_of":
            if source in states and target in tracks:
                states_by_track[target].append(source)

        elif relation in OBSERVATION_RELATIONS:
            if source not in states or target not in frames:
                continue

            camera = frames[target].get("camera")

            if camera:
                cameras_by_state[source].add(str(camera))

    # Fallback using instance_token.
    for state_id, state in states.items():
        instance_token = state.get("instance_token")

        if instance_token is None:
            continue

        track_id = track_by_instance.get(
            str(instance_token)
        )

        if (
            track_id
            and state_id not in states_by_track[track_id]
        ):
            states_by_track[track_id].append(state_id)

    for track_id, state_ids in states_by_track.items():
        state_ids = list(dict.fromkeys(state_ids))

        state_ids.sort(
            key=lambda state_id: state_sort_key(
                states[state_id]
            )
        )

        states_by_track[track_id] = state_ids

    return {
        "states": states,
        "tracks": tracks,
        "frames": frames,
        "states_by_track": states_by_track,
        "cameras_by_state": cameras_by_state,
    }


def longest_same_camera_run(track_id, indexes):
    state_ids = indexes["states_by_track"].get(
        track_id,
        [],
    )

    cameras = set()

    for state_id in state_ids:
        cameras.update(
            indexes["cameras_by_state"].get(
                state_id,
                set(),
            )
        )

    best_camera = None
    best_run = []
    runs_by_camera = {}

    for camera in sorted(cameras):
        camera_runs = []
        current = []

        for state_id in state_ids:
            visible = camera in indexes[
                "cameras_by_state"
            ].get(state_id, set())

            if visible:
                current.append(state_id)
            else:
                if current:
                    camera_runs.append(current)
                    current = []

        if current:
            camera_runs.append(current)

        longest = max(
            camera_runs,
            key=len,
            default=[],
        )

        runs_by_camera[camera] = len(longest)

        if len(longest) > len(best_run):
            best_camera = camera
            best_run = longest

    return {
        "track_id": track_id,
        "track_state_count": len(state_ids),
        "best_camera": best_camera,
        "best_run_length": len(best_run),
        "best_run_state_ids": best_run,
        "run_lengths_by_camera": runs_by_camera,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--graph-dir",
        default=(
            "../driveanswer_stage1_v2_world_truth_temporal/"
            "graphs"
        ),
    )

    parser.add_argument(
        "--output",
        default="same_camera_temporal_capacity.json",
    )

    args = parser.parse_args()

    graph_dir = Path(args.graph_dir)
    rows = []

    state_count_distribution = Counter()
    run_length_distribution = Counter()
    graph_parameter_values = Counter()

    for graph_path in sorted(graph_dir.glob("*.json")):
        graph = load_json(graph_path)
        graph_id = str(
            graph.get("graph_id")
            or graph.get("id")
            or graph_path.stem
        )

        parameters = graph.get("parameters", {})

        for key in [
            "history_states",
            "min_history",
            "temporal_window_size",
            "window_size",
        ]:
            value = parameters.get(key)

            if value is not None:
                graph_parameter_values[
                    f"{key}={value}"
                ] += 1

        indexes = build_indexes(graph)

        for track_id in indexes["tracks"]:
            result = longest_same_camera_run(
                track_id,
                indexes,
            )

            result["graph_id"] = graph_id
            rows.append(result)

            state_count_distribution[
                result["track_state_count"]
            ] += 1

            run_length_distribution[
                result["best_run_length"]
            ] += 1

    rows.sort(
        key=lambda row: (
            row["best_run_length"],
            row["track_state_count"],
        ),
        reverse=True,
    )

    summary = {
        "graph_directory": str(graph_dir),
        "graph_count": len(
            list(graph_dir.glob("*.json"))
        ),
        "track_count": len(rows),
        "maximum_track_state_count": max(
            (
                row["track_state_count"]
                for row in rows
            ),
            default=0,
        ),
        "maximum_same_camera_run": max(
            (
                row["best_run_length"]
                for row in rows
            ),
            default=0,
        ),
        "tracks_with_run_at_least_5": sum(
            row["best_run_length"] >= 5
            for row in rows
        ),
        "tracks_with_run_at_least_6": sum(
            row["best_run_length"] >= 6
            for row in rows
        ),
        "track_state_count_distribution": dict(
            sorted(state_count_distribution.items())
        ),
        "same_camera_run_length_distribution": dict(
            sorted(run_length_distribution.items())
        ),
        "graph_parameter_values": dict(
            graph_parameter_values
        ),
        "top_tracks": rows[:50],
    }

    Path(args.output).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(
        {
            "maximum_track_state_count":
                summary["maximum_track_state_count"],
            "maximum_same_camera_run":
                summary["maximum_same_camera_run"],
            "tracks_with_run_at_least_5":
                summary["tracks_with_run_at_least_5"],
            "tracks_with_run_at_least_6":
                summary["tracks_with_run_at_least_6"],
            "graph_parameter_values":
                summary["graph_parameter_values"],
            "output": str(
                Path(args.output).resolve()
            ),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
