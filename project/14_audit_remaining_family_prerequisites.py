import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


TARGET_NODE_TYPES = {
    "AgentState",
    "AgentTrack",
    "CameraFrame",
    "ObservationConfiguration",
    "Sample",
    "EgoState",
    "MapRegion",
}

OBSERVATION_RELATIONS = {
    "observed_in",
    "partially_observed_in",
    "cross_view_observed_in",
    "temporally_observed_in",
    "unavailable_in",
    "ambiguous_in",
}

DECISION_RELEVANT_RELATIONS = {
    "in_ego_lane",
    "same_lane_as",
    "inside",
    "near_map_element",
    "assigned_to_lane",
    "near",
    "ahead_of",
    "behind",
    "left_of",
    "right_of",
    "temporal_relation_change",
}

DECISION_RELEVANT_MOTION_STATES = {
    "MOVING_TOWARD",
    "MOVING_AWAY",
    "MOVING",
    "STATIONARY",
}

MAX_EXAMPLES_PER_PATTERN = 5


def load_json(path):
    with Path(path).open() as f:
        return json.load(f)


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
        "UNKNOWN",
    )


def detect_edge_keys(edges):
    source_key = "source"
    target_key = "target"
    type_key = "edge_type"

    for edge in edges:
        for key in ["source", "src", "from"]:
            if key in edge:
                source_key = key
                break

        for key in ["target", "dst", "to"]:
            if key in edge:
                target_key = key
                break

        for key in [
            "edge_type",
            "relation",
            "type",
            "label",
        ]:
            if key in edge:
                type_key = key
                break

        if (
            source_key in edge
            and target_key in edge
            and type_key in edge
        ):
            break

    return source_key, target_key, type_key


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

    if category.startswith("movable_object."):
        return "MOVABLE_OBJECT"

    if category.startswith("static_object."):
        return "STATIC_OBJECT"

    return "OTHER"


def compact_node(node):
    keep = [
        "id",
        "node_id",
        "token",
        "node_type",
        "type",
        "sample_token",
        "instance_token",
        "category",
        "entity_role",
        "visibility_token",
        "visible_cameras",
        "outside_view_cameras",
        "configuration_type",
        "frame_ids",
        "channel",
        "sensor_channel",
        "camera_name",
        "motion_state",
        "motion_metrics",
        "ego_relative",
        "map_layer",
        "region_type",
        "lane_kind",
        "verification_status",
        "source_type",
    ]

    return {
        key: node[key]
        for key in keep
        if key in node
    }


def compact_edge(edge):
    keep = [
        "id",
        "source",
        "target",
        "src",
        "dst",
        "from",
        "to",
        "edge_type",
        "relation",
        "type",
        "label",
        "layer",
        "source_type",
        "verification_status",
        "support_mechanism",
        "observability",
        "supporting_frames",
        "supporting_cameras",
        "temporal_change_type",
        "sample_t0",
        "sample_t1",
        "relation_t0",
        "relation_t1",
        "distance_t0_m",
        "distance_t1_m",
        "distance_change_m",
        "benchmark_eligible",
        "association_type",
        "lane_kind",
        "intersection_sensitive",
    ]

    return {
        key: edge[key]
        for key in keep
        if key in edge
    }


def add_example(store, key, example):
    if len(store[key]) < MAX_EXAMPLES_PER_PATTERN:
        store[key].append(example)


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
        "--output-dir",
        default=(
            "driveanswer_remaining_family_prerequisite_audit"
        ),
    )

    args = parser.parse_args()

    graph_dir = Path(args.graph_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    graph_count = 0

    node_type_counts = Counter()
    node_field_counts = defaultdict(Counter)
    edge_relation_counts = Counter()
    edge_field_counts = defaultdict(Counter)

    configuration_type_counts = Counter()
    configuration_frame_count_distribution = Counter()
    camera_channel_counts = Counter()

    observation_relation_counts = Counter()
    observation_support_mechanism_counts = Counter()
    observation_observability_counts = Counter()
    observation_verification_counts = Counter()
    observation_supporting_frame_counts = Counter()

    visibility_token_counts = Counter()
    visible_camera_count_distribution = Counter()
    outside_camera_count_distribution = Counter()
    category_counts = Counter()
    semantic_group_counts = Counter()

    temporal_configuration_counts = Counter()
    temporal_supporting_frame_counts = Counter()
    track_state_count_distribution = Counter()

    motion_state_counts = Counter()
    motion_field_counts = Counter()

    decision_relation_counts = Counter()
    decision_map_layer_counts = Counter()
    decision_semantic_pair_counts = Counter()

    sample_agent_counts = Counter()
    sample_config_counts = Counter()

    graphs_with = Counter()

    node_examples = defaultdict(list)
    edge_examples = defaultdict(list)
    observation_examples = defaultdict(list)
    configuration_examples = defaultdict(list)
    temporal_examples = defaultdict(list)
    decision_examples = defaultdict(list)

    graph_level_records = []

    for graph_path in sorted(graph_dir.glob("*.json")):
        graph = load_json(graph_path)
        graph_count += 1

        graph_id = str(
            graph.get("graph_id")
            or graph.get("id")
            or graph_path.stem
        )

        nodes = graph.get("nodes", [])
        edges = graph.get("edges", [])

        source_key, target_key, type_key = (
            detect_edge_keys(edges)
        )

        node_index = {}

        graph_node_types = Counter()
        graph_relations = Counter()
        graph_observation_relations = Counter()
        graph_configuration_types = Counter()

        states_by_instance = defaultdict(list)
        agents_by_sample = defaultdict(list)
        configs_by_sample = defaultdict(list)

        for node in nodes:
            identifier = node_id(node)

            if identifier is not None:
                node_index[str(identifier)] = node

            ntype = node_type(node)
            node_type_counts[ntype] += 1
            graph_node_types[ntype] += 1

            for field in node.keys():
                node_field_counts[ntype][field] += 1

            add_example(
                node_examples,
                ntype,
                {
                    "graph_id": graph_id,
                    "node": compact_node(node),
                },
            )

            if ntype == "AgentState":
                category = node.get("category")
                group = semantic_group(category)

                category_counts[str(category)] += 1
                semantic_group_counts[group] += 1

                visibility_token_counts[
                    str(node.get("visibility_token"))
                ] += 1

                visible_cameras = (
                    node.get("visible_cameras")
                    or []
                )
                outside_cameras = (
                    node.get("outside_view_cameras")
                    or []
                )

                visible_camera_count_distribution[
                    len(visible_cameras)
                ] += 1

                outside_camera_count_distribution[
                    len(outside_cameras)
                ] += 1

                sample_token = node.get("sample_token")

                if sample_token:
                    agents_by_sample[
                        str(sample_token)
                    ].append(node)

                instance_token = node.get(
                    "instance_token"
                )

                if instance_token:
                    states_by_instance[
                        str(instance_token)
                    ].append(node)

            elif ntype == "AgentTrack":
                motion_state = node.get(
                    "motion_state"
                )

                if motion_state:
                    motion_state_counts[
                        str(motion_state)
                    ] += 1

                for field in node.keys():
                    if (
                        "motion" in field.lower()
                        or "speed" in field.lower()
                        or "velocity" in field.lower()
                        or "displacement" in field.lower()
                    ):
                        motion_field_counts[field] += 1

            elif ntype == "CameraFrame":
                channel = first_present(
                    node,
                    [
                        "channel",
                        "sensor_channel",
                        "camera_name",
                    ],
                    "UNKNOWN",
                )

                camera_channel_counts[
                    str(channel)
                ] += 1

            elif ntype == "ObservationConfiguration":
                config_type = str(
                    node.get(
                        "configuration_type",
                        "UNKNOWN",
                    )
                )

                configuration_type_counts[
                    config_type
                ] += 1
                graph_configuration_types[
                    config_type
                ] += 1

                frame_ids = (
                    node.get("frame_ids")
                    or []
                )

                configuration_frame_count_distribution[
                    len(frame_ids)
                ] += 1

                sample_token = node.get(
                    "sample_token"
                )

                if sample_token:
                    configs_by_sample[
                        str(sample_token)
                    ].append(node)

                add_example(
                    configuration_examples,
                    config_type,
                    {
                        "graph_id": graph_id,
                        "configuration":
                            compact_node(node),
                    },
                )

                upper_type = config_type.upper()

                if (
                    "TEMPORAL" in upper_type
                    or "SEQUENCE" in upper_type
                    or "HISTORY" in upper_type
                    or len(frame_ids) > 6
                ):
                    temporal_configuration_counts[
                        config_type
                    ] += 1

                    add_example(
                        temporal_examples,
                        f"CONFIG:{config_type}",
                        {
                            "graph_id": graph_id,
                            "configuration":
                                compact_node(node),
                        },
                    )

        for instance_token, states in (
            states_by_instance.items()
        ):
            track_state_count_distribution[
                len(states)
            ] += 1

        for sample_token, sample_nodes in (
            agents_by_sample.items()
        ):
            sample_agent_counts[
                len(sample_nodes)
            ] += 1

        for sample_token, sample_configs in (
            configs_by_sample.items()
        ):
            sample_config_counts[
                len(sample_configs)
            ] += 1

        for edge in edges:
            relation = str(
                edge.get(type_key, "UNKNOWN")
            )

            edge_relation_counts[relation] += 1
            graph_relations[relation] += 1

            for field in edge.keys():
                edge_field_counts[relation][
                    field
                ] += 1

            source = str(edge.get(source_key))
            target = str(edge.get(target_key))

            source_node = node_index.get(source, {})
            target_node = node_index.get(target, {})

            add_example(
                edge_examples,
                relation,
                {
                    "graph_id": graph_id,
                    "edge": compact_edge(edge),
                    "source_node":
                        compact_node(source_node),
                    "target_node":
                        compact_node(target_node),
                },
            )

            if relation in OBSERVATION_RELATIONS:
                observation_relation_counts[
                    relation
                ] += 1
                graph_observation_relations[
                    relation
                ] += 1

                support_mechanism = str(
                    edge.get(
                        "support_mechanism",
                        "UNKNOWN",
                    )
                )
                observability = str(
                    edge.get(
                        "observability",
                        "UNKNOWN",
                    )
                )
                verification = str(
                    edge.get(
                        "verification_status",
                        "UNKNOWN",
                    )
                )

                observation_support_mechanism_counts[
                    support_mechanism
                ] += 1

                observation_observability_counts[
                    observability
                ] += 1

                observation_verification_counts[
                    verification
                ] += 1

                supporting_frames = (
                    edge.get("supporting_frames")
                    or []
                )

                observation_supporting_frame_counts[
                    len(supporting_frames)
                ] += 1

                add_example(
                    observation_examples,
                    relation,
                    {
                        "graph_id": graph_id,
                        "edge": compact_edge(edge),
                        "source_node":
                            compact_node(source_node),
                        "target_node":
                            compact_node(target_node),
                    },
                )

                if (
                    relation == "temporally_observed_in"
                    or support_mechanism.upper()
                    == "TEMPORAL"
                ):
                    temporal_supporting_frame_counts[
                        len(supporting_frames)
                    ] += 1

                    add_example(
                        temporal_examples,
                        f"EDGE:{relation}",
                        {
                            "graph_id": graph_id,
                            "edge": compact_edge(edge),
                            "source_node":
                                compact_node(source_node),
                            "target_node":
                                compact_node(target_node),
                        },
                    )

            if relation in DECISION_RELEVANT_RELATIONS:
                decision_relation_counts[
                    relation
                ] += 1

                source_category = (
                    source_node.get("category")
                )
                target_category = (
                    target_node.get("category")
                )

                group_a = (
                    edge.get(
                        "endpoint_a_semantic_group"
                    )
                    or semantic_group(
                        source_category
                    )
                )

                group_b = (
                    edge.get(
                        "endpoint_b_semantic_group"
                    )
                    or semantic_group(
                        target_category
                    )
                )

                decision_semantic_pair_counts[
                    f"{group_a}->{group_b}"
                ] += 1

                map_layer = first_present(
                    source_node,
                    [
                        "map_layer",
                        "region_type",
                        "category",
                    ],
                )

                if map_layer is None:
                    map_layer = first_present(
                        target_node,
                        [
                            "map_layer",
                            "region_type",
                            "category",
                        ],
                    )

                if map_layer is not None:
                    decision_map_layer_counts[
                        str(map_layer)
                    ] += 1

                add_example(
                    decision_examples,
                    relation,
                    {
                        "graph_id": graph_id,
                        "edge": compact_edge(edge),
                        "source_node":
                            compact_node(source_node),
                        "target_node":
                            compact_node(target_node),
                    },
                )

        for ntype in graph_node_types:
            graphs_with[
                f"NODE:{ntype}"
            ] += 1

        for relation in graph_relations:
            graphs_with[
                f"EDGE:{relation}"
            ] += 1

        for config_type in graph_configuration_types:
            graphs_with[
                f"CONFIG:{config_type}"
            ] += 1

        graph_level_records.append(
            {
                "graph_id": graph_id,
                "graph_path": str(graph_path),
                "anchor_sample_token":
                    graph.get(
                        "anchor_sample_token"
                    ),
                "scene_token":
                    graph.get("scene_token"),
                "scene_name":
                    graph.get("scene_name"),
                "location":
                    graph.get("location"),
                "node_type_counts":
                    dict(graph_node_types),
                "edge_relation_counts":
                    dict(graph_relations),
                "observation_relation_counts":
                    dict(
                        graph_observation_relations
                    ),
                "configuration_type_counts":
                    dict(
                        graph_configuration_types
                    ),
                "unique_agent_tracks":
                    len(states_by_instance),
                "anchor_agent_count":
                    len(
                        agents_by_sample.get(
                            str(
                                graph.get(
                                    "anchor_sample_token"
                                )
                            ),
                            [],
                        )
                    ),
            }
        )

    prerequisite_findings = {
        "QF_ENTITY_RECOGNITION": {
            "required_structures": [
                "AgentState category",
                "anchor-sample identity",
                "camera visibility metadata",
                "direct/partial/unavailable observation routes",
                "ObservationConfiguration",
            ],
            "available_counts": {
                "agent_states":
                    node_type_counts[
                        "AgentState"
                    ],
                "observation_configurations":
                    node_type_counts[
                        "ObservationConfiguration"
                    ],
                "observed_in_edges":
                    observation_relation_counts[
                        "observed_in"
                    ],
                "partially_observed_in_edges":
                    observation_relation_counts[
                        "partially_observed_in"
                    ],
                "cross_view_edges":
                    observation_relation_counts[
                        "cross_view_observed_in"
                    ],
                "unavailable_edges":
                    observation_relation_counts[
                        "unavailable_in"
                    ],
            },
            "remaining_work": [
                "derive matched camera configurations",
                "assign provisional recognizability states",
                "visually validate thresholds",
            ],
        },
        "QF_TEMPORAL_RECOVERY": {
            "required_structures": [
                "AgentTrack with multiple AgentStates",
                "temporal observation configuration",
                "temporally_observed_in edge or equivalent",
                "single-frame versus multi-frame contrast",
            ],
            "available_counts": {
                "agent_tracks":
                    node_type_counts[
                        "AgentTrack"
                    ],
                "temporally_observed_in_edges":
                    observation_relation_counts[
                        "temporally_observed_in"
                    ],
                "temporal_support_edges":
                    observation_support_mechanism_counts[
                        "TEMPORAL"
                    ],
                "temporal_configuration_nodes":
                    sum(
                        temporal_configuration_counts.values()
                    ),
            },
            "remaining_work": [
                "identify weak anchor observations",
                "identify recoverable temporal windows",
                "construct matched single-frame and temporal configurations",
            ],
        },
        "QF_EVIDENCE_SUFFICIENCY": {
            "required_structures": [
                "factual candidate",
                "required evidence units",
                "matched observation configurations",
                "support state per evidence unit",
                "overall sufficiency label",
            ],
            "available_counts": {
                "observation_edges":
                    sum(
                        observation_relation_counts.values()
                    ),
                "observation_configurations":
                    node_type_counts[
                        "ObservationConfiguration"
                    ],
            },
            "remaining_work": [
                "freeze required-evidence ontology",
                "map each factual family to evidence units",
                "generate matched sufficient and insufficient configurations",
            ],
        },
        "QF_EVIDENCE_CONDITIONED_DECISION": {
            "required_structures": [
                "decision-relevant fact",
                "required evidence units",
                "sufficiency label",
                "answer or abstain target",
            ],
            "available_counts": {
                "decision_relation_edges":
                    sum(
                        decision_relation_counts.values()
                    ),
                "motion_states":
                    sum(
                        motion_state_counts.values()
                    ),
            },
            "remaining_work": [
                "define narrow decision templates",
                "define safe reference decisions",
                "exclude unsupported causal or traffic-control assumptions",
                "attach answer-or-abstain rules",
            ],
        },
    }

    summary = {
        "graph_directory": str(graph_dir),
        "graph_count": graph_count,
        "node_type_counts":
            dict(node_type_counts),
        "edge_relation_counts":
            dict(edge_relation_counts),
        "configuration_type_counts":
            dict(configuration_type_counts),
        "configuration_frame_count_distribution":
            dict(
                configuration_frame_count_distribution
            ),
        "camera_channel_counts":
            dict(camera_channel_counts),
        "observation": {
            "relation_counts":
                dict(
                    observation_relation_counts
                ),
            "support_mechanism_counts":
                dict(
                    observation_support_mechanism_counts
                ),
            "observability_counts":
                dict(
                    observation_observability_counts
                ),
            "verification_status_counts":
                dict(
                    observation_verification_counts
                ),
            "supporting_frame_count_distribution":
                dict(
                    observation_supporting_frame_counts
                ),
        },
        "entity_visibility": {
            "visibility_token_counts":
                dict(visibility_token_counts),
            "visible_camera_count_distribution":
                dict(
                    visible_camera_count_distribution
                ),
            "outside_camera_count_distribution":
                dict(
                    outside_camera_count_distribution
                ),
            "category_counts":
                dict(category_counts),
            "semantic_group_counts":
                dict(semantic_group_counts),
        },
        "temporal": {
            "temporal_configuration_counts":
                dict(
                    temporal_configuration_counts
                ),
            "temporal_supporting_frame_count_distribution":
                dict(
                    temporal_supporting_frame_counts
                ),
            "track_state_count_distribution":
                dict(
                    track_state_count_distribution
                ),
            "motion_state_counts":
                dict(motion_state_counts),
            "motion_field_counts":
                dict(motion_field_counts),
        },
        "decision_relevant": {
            "relation_counts":
                dict(
                    decision_relation_counts
                ),
            "map_layer_counts":
                dict(
                    decision_map_layer_counts
                ),
            "semantic_pair_counts":
                dict(
                    decision_semantic_pair_counts
                ),
        },
        "sample_level": {
            "agent_count_distribution":
                dict(sample_agent_counts),
            "configuration_count_distribution":
                dict(sample_config_counts),
        },
        "graphs_with_structure":
            dict(graphs_with),
        "prerequisite_findings":
            prerequisite_findings,
        "output_files": {
            "summary":
                str(
                    output_dir
                    / "remaining_family_prerequisite_summary.json"
                ),
            "graph_inventory":
                str(
                    output_dir
                    / "graph_level_inventory.jsonl"
                ),
            "schema_examples":
                str(
                    output_dir
                    / "schema_examples.json"
                ),
            "field_inventory":
                str(
                    output_dir
                    / "field_inventory.json"
                ),
        },
    }

    field_inventory = {
        "node_fields_by_type": {
            ntype: dict(counter)
            for ntype, counter
            in node_field_counts.items()
        },
        "edge_fields_by_relation": {
            relation: dict(counter)
            for relation, counter
            in edge_field_counts.items()
        },
    }

    schema_examples = {
        "node_examples":
            dict(node_examples),
        "edge_examples":
            dict(edge_examples),
        "observation_examples":
            dict(observation_examples),
        "configuration_examples":
            dict(configuration_examples),
        "temporal_examples":
            dict(temporal_examples),
        "decision_examples":
            dict(decision_examples),
    }

    save_json(
        output_dir
        / "remaining_family_prerequisite_summary.json",
        summary,
    )

    save_json(
        output_dir
        / "field_inventory.json",
        field_inventory,
    )

    save_json(
        output_dir
        / "schema_examples.json",
        schema_examples,
    )

    save_jsonl(
        output_dir
        / "graph_level_inventory.jsonl",
        graph_level_records,
    )

    print(
        json.dumps(
            {
                "graph_count":
                    graph_count,
                "node_type_counts":
                    dict(node_type_counts),
                "observation_relation_counts":
                    dict(
                        observation_relation_counts
                    ),
                "configuration_type_counts":
                    dict(
                        configuration_type_counts
                    ),
                "temporal_configuration_counts":
                    dict(
                        temporal_configuration_counts
                    ),
                "motion_state_counts":
                    dict(motion_state_counts),
                "decision_relation_counts":
                    dict(
                        decision_relation_counts
                    ),
                "output_dir":
                    str(output_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
