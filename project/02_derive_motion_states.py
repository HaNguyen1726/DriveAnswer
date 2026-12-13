import argparse
from collections import defaultdict
from pathlib import Path

from common import *


def group_tracks(graph, cfg):
    sample_times = build_sample_timestamp_index(graph)

    tracks = defaultdict(list)
    for node in get_nodes(graph):
        if node_type(node, cfg) != "AgentState":
            continue

        track_id = get_track_id(node)
        sample_id = get_sample_id(node)

        if not track_id or sample_id not in sample_times:
            continue
        if vector3(node) is None:
            continue

        tracks[str(track_id)].append(node)

    for track_id, states in tracks.items():
        states.sort(
            key=lambda node: sample_times[get_sample_id(node)]
        )

    return tracks, sample_times


def derive_track_windows(
    graph_id,
    track_id,
    states,
    sample_times,
    cfg,
):
    window_length = int(cfg["window_length"])
    records = []

    if len(states) < window_length:
        return records

    for start in range(len(states) - window_length + 1):
        window = states[start:start + window_length]

        p0 = vector3(window[0])
        p1 = vector3(window[-1])
        t0 = sample_times[get_sample_id(window[0])]
        t1 = sample_times[get_sample_id(window[-1])]

        if p0 is None or p1 is None or t1 <= t0:
            continue

        displacement_m = ground_distance(p0, p1)
        duration_s = t1 - t0
        speed_mps = displacement_m / duration_s

        ego_distance_0 = window[0].get("ego_relative", {}).get(
            "distance_m"
        )
        ego_distance_1 = window[-1].get("ego_relative", {}).get(
            "distance_m"
        )

        distance_change_to_ego_m = None
        if ego_distance_0 is not None and ego_distance_1 is not None:
            distance_change_to_ego_m = (
                float(ego_distance_1) - float(ego_distance_0)
            )

        if (
            displacement_m < cfg["minimum_displacement_m"]
            or speed_mps < cfg["stationary_speed_mps"]
        ):
            motion_state = "STATIONARY"
        elif (
            distance_change_to_ego_m is not None
            and distance_change_to_ego_m
            <= cfg["toward_distance_change_m"]
        ):
            motion_state = "MOVING_TOWARD"
        elif (
            distance_change_to_ego_m is not None
            and distance_change_to_ego_m
            >= cfg["away_distance_change_m"]
        ):
            motion_state = "MOVING_AWAY"
        else:
            motion_state = "MOVING"

        records.append({
            "graph_id": graph_id,
            "track_id": track_id,
            "category": get_category(window[0]),
            "window_state_ids": [
                node_id(node, cfg) for node in window
            ],
            "window_sample_ids": [
                get_sample_id(node) for node in window
            ],
            "window_start_time_s": t0,
            "window_end_time_s": t1,
            "duration_s": duration_s,
            "displacement_m": displacement_m,
            "speed_mps": speed_mps,
            "distance_change_to_ego_m":
                distance_change_to_ego_m,
            "motion_state": motion_state,
            "derivation_version": "motion_v2",
        })

    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_path = (
        Path(cfg["output_dir"]) / "motion_states.jsonl"
    )

    if output_path.exists():
        output_path.unlink()

    total_records = 0
    total_tracks = 0
    eligible_tracks = 0

    for graph_path in sorted(
        Path(".").glob(cfg["graph_glob"])
    ):
        graph = load_graph(graph_path)
        graph_id = infer_graph_id(graph_path, graph)

        tracks, sample_times = group_tracks(graph, cfg)
        total_tracks += len(tracks)

        batch = []
        for track_id, states in tracks.items():
            if len(states) >= int(cfg["window_length"]):
                eligible_tracks += 1

            batch.extend(
                derive_track_windows(
                    graph_id,
                    track_id,
                    states,
                    sample_times,
                    cfg,
                )
            )

        append_jsonl(output_path, batch)
        total_records += len(batch)

    print("Total tracks:", total_tracks)
    print("Tracks with at least 5 states:", eligible_tracks)
    print(
        f"Wrote {total_records} records to {output_path}"
    )


if __name__ == "__main__":
    main()
