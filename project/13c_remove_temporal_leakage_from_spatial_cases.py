import argparse
import json
from collections import defaultdict
from pathlib import Path


SPATIAL_FAMILY = "QF_SPATIAL_RELATION"

OBSERVATION_RELATIONS = {
    "observed_in",
    "partially_observed_in",
}


def load_json(path):
    with Path(path).open() as f:
        return json.load(f)


def load_jsonl(path):
    records = []

    with Path(path).open() as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON on line {line_number} "
                    f"of {path}: {exc}"
                ) from exc

    return records


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w") as f:
        json.dump(data, f, indent=2)


def save_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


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


def build_graph_index(graph_dir):
    result = {}

    for path in sorted(Path(graph_dir).glob("*.json")):
        graph = load_json(path)

        graph_id = str(
            graph.get("graph_id")
            or graph.get("id")
            or path.stem
        )

        result[graph_id] = path

    return result


def build_indexes(graph):
    nodes = {}
    frames = {}
    tracks = {}
    states = {}

    state_ids_by_track_id = defaultdict(list)
    track_id_by_instance_token = {}
    observations_by_state_id = defaultdict(list)

    for node in graph.get("nodes", []):
        identifier = node_id(node)

        if identifier is None:
            continue

        identifier = str(identifier)
        nodes[identifier] = node

        ntype = node_type(node)

        if ntype == "CameraFrame":
            frames[identifier] = node

        elif ntype == "AgentTrack":
            tracks[identifier] = node

            token = node.get("token")

            if token:
                track_id_by_instance_token[
                    str(token)
                ] = identifier

        elif ntype == "AgentState":
            states[identifier] = node

    for edge in graph.get("edges", []):
        relation = edge_relation(edge)
        source = edge_source(edge)
        target = edge_target(edge)

        source = str(source) if source is not None else None
        target = str(target) if target is not None else None

        if relation == "state_of":
            if source in states and target in tracks:
                state_ids_by_track_id[target].append(source)

        elif relation in OBSERVATION_RELATIONS:
            if source in states:
                observations_by_state_id[source].append(edge)

    return {
        "nodes": nodes,
        "frames": frames,
        "tracks": tracks,
        "states": states,
        "state_ids_by_track_id":
            state_ids_by_track_id,
        "track_id_by_instance_token":
            track_id_by_instance_token,
        "observations_by_state_id":
            observations_by_state_id,
    }


def get_candidate_ids(record):
    return (
        record.get("source_candidate", {})
        .get("candidate_ids", {})
        or {}
    )


def resolve_endpoint_track_ids(record, indexes):
    candidate_ids = get_candidate_ids(record)
    track_ids = []

    possible_track_fields = [
        "source_track_id",
        "target_track_id",
        "endpoint_a_track_id",
        "endpoint_b_track_id",
        "source_node_id",
        "target_node_id",
    ]

    for field in possible_track_fields:
        value = candidate_ids.get(field)

        if value is None:
            continue

        value = str(value)

        if value in indexes["tracks"]:
            track_ids.append(value)
            continue

        node = indexes["nodes"].get(value)

        if not node:
            continue

        if node_type(node) == "AgentState":
            instance_token = node.get("instance_token")

            track_id = indexes[
                "track_id_by_instance_token"
            ].get(str(instance_token))

            if track_id:
                track_ids.append(track_id)

    unique = []

    for track_id in track_ids:
        if track_id not in unique:
            unique.append(track_id)

    return unique[:2]


def resolve_anchor_state_ids(
    track_ids,
    anchor_sample_token,
    indexes,
):
    anchor_state_ids = []

    for track_id in track_ids:
        matching = []

        for state_id in indexes[
            "state_ids_by_track_id"
        ].get(track_id, []):
            state = indexes["states"].get(state_id)

            if not state:
                continue

            if str(state.get("sample_token")) == str(
                anchor_sample_token
            ):
                matching.append(state_id)

        if matching:
            anchor_state_ids.append(matching[0])

    return anchor_state_ids


def compact_observation(state_id, edge, indexes):
    state = indexes["states"][state_id]
    frame_id = str(edge_target(edge))
    frame = indexes["frames"].get(frame_id)

    return {
        "state_id": state_id,
        "state_sample_token":
            state.get("sample_token"),
        "instance_token":
            state.get("instance_token"),
        "category":
            state.get("category"),
        "visibility_token":
            state.get("visibility_token"),
        "relation":
            edge_relation(edge),
        "edge_id":
            edge.get("id"),
        "support_mechanism":
            edge.get("support_mechanism"),
        "observability":
            edge.get("observability"),
        "frame_id":
            frame_id,
        "camera":
            frame.get("camera") if frame else None,
        "filename":
            frame.get("filename") if frame else None,
        "frame_sample_token":
            frame.get("sample_token") if frame else None,
        "bbox_2d":
            edge.get("bbox_2d"),
        "bbox_2d_unclipped":
            edge.get("bbox_2d_unclipped"),
        "pixel_width":
            edge.get("pixel_width"),
        "pixel_height":
            edge.get("pixel_height"),
        "visible_fraction_estimate":
            edge.get("visible_fraction_estimate"),
        "boundary_clipped":
            edge.get("boundary_clipped"),
        "clipped_sides":
            edge.get("clipped_sides"),
        "failure_cause":
            edge.get("failure_cause"),
    }


def observation_quality(obs):
    score = 0.0

    if obs.get("relation") == "observed_in":
        score += 10
    else:
        score += 5

    pixel_height = obs.get("pixel_height")

    if isinstance(pixel_height, (int, float)):
        score += min(float(pixel_height) / 20.0, 5.0)

    visible_fraction = obs.get(
        "visible_fraction_estimate"
    )

    if isinstance(visible_fraction, (int, float)):
        score += 3.0 * float(visible_fraction)

    if not obs.get("boundary_clipped"):
        score += 1.0

    return score


def choose_spatial_review_views(
    anchor_state_ids,
    indexes,
):
    observations_by_state = {}

    for state_id in anchor_state_ids:
        observations = []

        for edge in indexes[
            "observations_by_state_id"
        ].get(state_id, []):
            observations.append(
                compact_observation(
                    state_id,
                    edge,
                    indexes,
                )
            )

        observations.sort(
            key=observation_quality,
            reverse=True,
        )

        observations_by_state[state_id] = observations

    cameras_by_state = {}

    for state_id, observations in (
        observations_by_state.items()
    ):
        cameras_by_state[state_id] = {
            obs.get("camera")
            for obs in observations
            if obs.get("camera")
        }

    shared_cameras = set()

    if len(anchor_state_ids) == 2:
        shared_cameras = (
            cameras_by_state.get(
                anchor_state_ids[0],
                set(),
            )
            & cameras_by_state.get(
                anchor_state_ids[1],
                set(),
            )
        )

    selected = []
    evidence_route = None

    if shared_cameras:
        ranked_shared = []

        for camera in shared_cameras:
            camera_observations = []

            for state_id in anchor_state_ids:
                matching = [
                    obs
                    for obs in observations_by_state[
                        state_id
                    ]
                    if obs.get("camera") == camera
                ]

                if not matching:
                    break

                camera_observations.append(
                    max(
                        matching,
                        key=observation_quality,
                    )
                )

            if len(camera_observations) == len(
                anchor_state_ids
            ):
                total_score = sum(
                    observation_quality(obs)
                    for obs in camera_observations
                )

                ranked_shared.append(
                    (
                        total_score,
                        camera,
                        camera_observations,
                    )
                )

        ranked_shared.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        if ranked_shared:
            selected = ranked_shared[0][2]
            evidence_route = "DIRECT_SINGLE_VIEW"

    if not selected:
        for state_id in anchor_state_ids:
            observations = observations_by_state.get(
                state_id,
                [],
            )

            if observations:
                selected.append(observations[0])

        evidence_route = "DIRECT_MULTI_VIEW"

    image_filenames = sorted(
        {
            obs.get("filename")
            for obs in selected
            if obs.get("filename")
        }
    )

    camera_names = sorted(
        {
            obs.get("camera")
            for obs in selected
            if obs.get("camera")
        }
    )

    return {
        "selected_observations": selected,
        "image_filenames": image_filenames,
        "camera_names": camera_names,
        "evidence_route": evidence_route,
        "shared_camera_available":
            bool(shared_cameras),
    }


def clean_spatial_case(record, graph, indexes):
    anchor_sample_token = (
        record.get("scene_context", {})
        .get("anchor_sample_token")
        or graph.get("anchor_sample_token")
    )

    track_ids = resolve_endpoint_track_ids(
        record,
        indexes,
    )

    anchor_state_ids = resolve_anchor_state_ids(
        track_ids,
        anchor_sample_token,
        indexes,
    )

    if len(anchor_state_ids) != 2:
        return record, {
            "status": "FAILED",
            "reason": (
                "Could not resolve exactly two endpoint "
                "states at the anchor sample."
            ),
            "resolved_track_ids": track_ids,
            "resolved_anchor_state_ids":
                anchor_state_ids,
        }

    views = choose_spatial_review_views(
        anchor_state_ids,
        indexes,
    )

    material = record.setdefault(
        "manual_review_material",
        {},
    )

    material["image_filenames"] = (
        views["image_filenames"]
    )
    material["camera_names"] = (
        views["camera_names"]
    )
    material["image_count"] = len(
        views["image_filenames"]
    )

    material["temporal_trace"] = {
        "resolved_track_ids": track_ids,
        "resolved_state_ids":
            anchor_state_ids,
        "resolved_sample_tokens": [
            anchor_sample_token
        ],
        "observation_records":
            views["selected_observations"],
    }

    material["spatial_evidence_policy"] = {
        "anchor_sample_only": True,
        "anchor_sample_token":
            anchor_sample_token,
        "evidence_route":
            views["evidence_route"],
        "shared_camera_available":
            views["shared_camera_available"],
        "temporal_context_excluded": True,
    }

    material["review_instructions"] = [
        "Review only the designated anchor sample.",
        "Confirm both grounded entities are identifiable.",
        "Confirm the spatial relation at this timestamp.",
        "Do not use earlier or later frames.",
        "Mark the case ambiguous if the relation cannot "
        "be established from the selected synchronized view.",
    ]

    source_candidate = record.setdefault(
        "source_candidate",
        {},
    )

    source_candidate["development_evidence_route"] = (
        views["evidence_route"]
    )

    return record, {
        "status": "CLEANED",
        "resolved_track_ids": track_ids,
        "resolved_anchor_state_ids":
            anchor_state_ids,
        "image_count":
            len(views["image_filenames"]),
        "evidence_route":
            views["evidence_route"],
        "shared_camera_available":
            views["shared_camera_available"],
    }


def process_file(
    input_path,
    output_path,
    graph_index,
):
    input_records = load_jsonl(input_path)

    output_records = []
    audit_rows = []

    for record in input_records:
        if record.get(
            "question_family"
        ) != SPATIAL_FAMILY:
            output_records.append(record)

            audit_rows.append(
                {
                    "development_case_id":
                        record.get(
                            "development_case_id"
                        ),
                    "status": "UNCHANGED",
                    "question_family":
                        record.get(
                            "question_family"
                        ),
                }
            )
            continue

        graph_id = str(
            record.get("scene_context", {})
            .get("graph_id")
        )

        graph_path = graph_index.get(graph_id)

        if graph_path is None:
            raise RuntimeError(
                f"Graph not found for {graph_id}"
            )

        graph = load_json(graph_path)
        indexes = build_indexes(graph)

        cleaned_record, audit = clean_spatial_case(
            record,
            graph,
            indexes,
        )

        output_records.append(cleaned_record)

        audit_rows.append(
            {
                "development_case_id":
                    cleaned_record.get(
                        "development_case_id"
                    ),
                "question_family":
                    cleaned_record.get(
                        "question_family"
                    ),
                **audit,
            }
        )

    save_jsonl(output_path, output_records)

    return output_records, audit_rows


def rebuild_manifest(
    annotation_files,
    manifest_path,
):
    rows = []

    for path in annotation_files:
        for record in load_jsonl(path):
            material = record.get(
                "manual_review_material",
                {},
            )

            spatial_policy = material.get(
                "spatial_evidence_policy",
                {},
            )

            rows.append(
                {
                    "development_case_id":
                        record.get(
                            "development_case_id"
                        ),
                    "selection_role":
                        record.get(
                            "selection_role"
                        ),
                    "question_family":
                        record.get(
                            "question_family"
                        ),
                    "graph_id":
                        record.get(
                            "scene_context",
                            {},
                        ).get("graph_id"),
                    "label":
                        record.get(
                            "provisional_target_label"
                        ),
                    "image_count":
                        len(
                            material.get(
                                "image_filenames",
                                [],
                            )
                        ),
                    "image_filenames":
                        material.get(
                            "image_filenames",
                            [],
                        ),
                    "resolved_state_count":
                        len(
                            material.get(
                                "temporal_trace",
                                {},
                            ).get(
                                "resolved_state_ids",
                                [],
                            )
                        ),
                    "resolved_sample_count":
                        len(
                            material.get(
                                "temporal_trace",
                                {},
                            ).get(
                                "resolved_sample_tokens",
                                [],
                            )
                        ),
                    "development_evidence_route":
                        spatial_policy.get(
                            "evidence_route"
                        ),
                    "temporal_context_excluded":
                        spatial_policy.get(
                            "temporal_context_excluded"
                        ),
                }
            )

    rows.sort(
        key=lambda row: (
            0
            if row["selection_role"] == "PRIMARY"
            else 1,
            str(row["question_family"]),
            str(row["development_case_id"]),
        )
    )

    save_jsonl(manifest_path, rows)

    return rows


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--development-dir",
        default=(
            "driveanswer_layer4_development_set"
        ),
    )

    parser.add_argument(
        "--graph-dir",
        default=(
            "../driveanswer_stage1_v2_world_truth_temporal/"
            "graphs"
        ),
    )

    args = parser.parse_args()

    development_dir = Path(args.development_dir)
    graph_index = build_graph_index(args.graph_dir)

    primary_input = (
        development_dir
        / "layer4_primary_10_annotations_enriched.jsonl"
    )

    backup_input = (
        development_dir
        / "layer4_backup_5_annotations_enriched.jsonl"
    )

    primary_output = (
        development_dir
        / "layer4_primary_10_annotations_final.jsonl"
    )

    backup_output = (
        development_dir
        / "layer4_backup_5_annotations_final.jsonl"
    )

    _, primary_audit = process_file(
        primary_input,
        primary_output,
        graph_index,
    )

    _, backup_audit = process_file(
        backup_input,
        backup_output,
        graph_index,
    )

    manifest_path = (
        development_dir
        / "layer4_development_manifest_final.jsonl"
    )

    manifest = rebuild_manifest(
        [
            primary_output,
            backup_output,
        ],
        manifest_path,
    )

    summary = {
        "spatial_policy": {
            "anchor_sample_only": True,
            "temporal_context_excluded": True,
            "preferred_route":
                "DIRECT_SINGLE_VIEW",
            "fallback_route":
                "DIRECT_MULTI_VIEW",
        },
        "primary_output":
            str(primary_output),
        "backup_output":
            str(backup_output),
        "manifest":
            str(manifest_path),
        "primary_audit":
            primary_audit,
        "backup_audit":
            backup_audit,
        "remaining_spatial_failures": [
            row
            for row in (
                primary_audit
                + backup_audit
            )
            if row.get("status") == "FAILED"
        ],
        "spatial_manifest_rows": [
            row
            for row in manifest
            if row["question_family"]
            == SPATIAL_FAMILY
        ],
    }

    save_json(
        development_dir
        / "spatial_temporal_leakage_cleanup_summary.json",
        summary,
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
