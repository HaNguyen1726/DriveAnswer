import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


SUPPORTED_ROAD_USERS = {
    "MOTOR_VEHICLE",
    "MOTORCYCLIST",
    "CYCLIST",
    "PEDESTRIAN",
}

SPATIAL_RELATIONS = {
    "ahead_of",
    "behind",
    "left_of",
    "right_of",
    "near",
    "same_lane_as",
    "in_ego_lane",
}

MAP_RELATIONS = {
    "inside",
    "near_map_element",
    "assigned_to_lane",
}

TEMPORAL_CHANGE_RELATION = "temporal_relation_change"


def load_json(path):
    with Path(path).open() as f:
        return json.load(f)


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w") as f:
        json.dump(data, f, indent=2)


def append_jsonl(path, records):
    if not records:
        return

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def first_present(mapping, keys, default=None):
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


def edge_keys(edges):
    if not edges:
        return "source", "target", "edge_type"

    example = edges[0]

    source_key = next(
        (
            key
            for key in ["source", "src", "from"]
            if key in example
        ),
        "source",
    )

    target_key = next(
        (
            key
            for key in ["target", "dst", "to"]
            if key in example
        ),
        "target",
    )

    type_key = next(
        (
            key
            for key in [
                "edge_type",
                "relation",
                "type",
                "label",
            ]
            if key in example
        ),
        "edge_type",
    )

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

    return "OTHER"


def percentile(values, q):
    if not values:
        return None

    values = sorted(values)

    if len(values) == 1:
        return values[0]

    position = (len(values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return values[lower]

    weight = position - lower

    return (
        values[lower] * (1.0 - weight)
        + values[upper] * weight
    )


def numeric_summary(values):
    values = [
        float(value)
        for value in values
        if value is not None
    ]

    if not values:
        return {
            "count": 0,
            "min": None,
            "p25": None,
            "median": None,
            "mean": None,
            "p75": None,
            "max": None,
        }

    return {
        "count": len(values),
        "min": min(values),
        "p25": percentile(values, 0.25),
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "p75": percentile(values, 0.75),
        "max": max(values),
    }


def build_indexes(nodes):
    by_id = {}
    states_by_track = defaultdict(list)
    categories_by_track = {}
    frames_by_sample = defaultdict(list)

    for node in nodes:
        identifier = node_id(node)

        if identifier is not None:
            by_id[str(identifier)] = node

        ntype = node_type(node)

        if ntype == "AgentState":
            track_id = first_present(
                node,
                ["instance_token", "track_id"],
            )

            if track_id:
                states_by_track[str(track_id)].append(node)

                category = node.get("category")

                if category:
                    categories_by_track[str(track_id)] = category

        elif ntype == "CameraFrame":
            sample_id = first_present(
                node,
                ["sample_token", "sample_id"],
            )

            if sample_id:
                frames_by_sample[str(sample_id)].append(node)

    return {
        "by_id": by_id,
        "states_by_track": states_by_track,
        "categories_by_track": categories_by_track,
        "frames_by_sample": frames_by_sample,
    }


def track_category(track_node, indexes):
    category = track_node.get("category")

    if category:
        return category

    track_id = first_present(
        track_node,
        [
            "instance_token",
            "track_id",
            "track_token",
            "token",
            "id",
        ],
    )

    return indexes["categories_by_track"].get(
        str(track_id)
    )


def source_identity(node):
    return first_present(
        node,
        [
            "token",
            "instance_token",
            "sample_annotation_token",
            "source_token",
            "id",
        ],
    )


def make_record(
    graph_id,
    family,
    candidate_key,
    candidate_ids,
    world_truth_fact,
    reason,
    evidence_route=None,
    difficulty=None,
    review_required=False,
):
    return {
        "graph_id": graph_id,
        "question_family": family,
        "eligible": True,
        "candidate_key": candidate_key,
        "candidate_ids": candidate_ids,
        "world_truth_fact": world_truth_fact,
        "eligibility_reason": reason,
        "evidence_route": evidence_route,
        "difficulty_attributes": difficulty or {},
        "review_required": review_required,
    }


def collect_spatial_candidates(
    graph_id,
    edges,
    indexes,
    source_key,
    target_key,
    type_key,
):
    records = []
    seen = set()

    for edge_index, edge in enumerate(edges):
        relation = edge.get(type_key)

        if relation not in SPATIAL_RELATIONS:
            continue

        if edge.get("verification_status") in {
            "LEGACY_UNVERIFIED",
            "REJECTED",
        }:
            continue

        if (
            relation == "same_lane_as"
            and edge.get("benchmark_eligible") is not True
        ):
            continue

        source = str(edge.get(source_key))
        target = str(edge.get(target_key))

        source_node = indexes["by_id"].get(source, {})
        target_node = indexes["by_id"].get(target, {})

        source_category = (
            source_node.get("category")
            or edge.get("endpoint_a_category")
        )
        target_category = (
            target_node.get("category")
            or edge.get("endpoint_b_category")
        )

        group_a = (
            edge.get("endpoint_a_semantic_group")
            or semantic_group(source_category)
        )
        group_b = (
            edge.get("endpoint_b_semantic_group")
            or semantic_group(target_category)
        )

        endpoint_types = {
            node_type(source_node),
            node_type(target_node),
        }

        agent_pair = (
            group_a in SUPPORTED_ROAD_USERS
            and group_b in SUPPORTED_ROAD_USERS
        )

        ego_agent = (
            "EgoState" in endpoint_types
            and (
                group_a in SUPPORTED_ROAD_USERS
                or group_b in SUPPORTED_ROAD_USERS
            )
        )

        if not agent_pair and not ego_agent:
            continue

        symmetric = relation in {
            "near",
            "same_lane_as",
        }

        if symmetric:
            pair = tuple(sorted([source, target]))
        else:
            pair = (source, target)

        key = (
            graph_id,
            relation,
            pair,
        )

        if key in seen:
            continue

        seen.add(key)

        review_required = bool(
            edge.get("intersection_sensitive")
            or edge.get("lane_kind") == "LANE_CONNECTOR"
        )

        records.append(
            make_record(
                graph_id=graph_id,
                family="QF_SPATIAL_RELATION",
                candidate_key=(
                    f"{relation}:{pair[0]}:{pair[1]}"
                ),
                candidate_ids={
                    "source_node_id": source,
                    "target_node_id": target,
                    "edge_index": edge_index,
                },
                world_truth_fact={
                    "relation": relation,
                    "source_node_id": source,
                    "target_node_id": target,
                },
                reason=(
                    "validated spatial relation between "
                    "supported road-user or ego endpoints"
                ),
                evidence_route="DIRECT_OR_CROSS_VIEW",
                difficulty={
                    "relation": relation,
                    "endpoint_a_group": group_a,
                    "endpoint_b_group": group_b,
                    "lane_kind": edge.get("lane_kind"),
                    "intersection_sensitive":
                        edge.get(
                            "intersection_sensitive",
                            False,
                        ),
                },
                review_required=review_required,
            )
        )

    return records


def collect_map_candidates(
    graph_id,
    edges,
    indexes,
    source_key,
    target_key,
    type_key,
):
    records = []
    seen = set()

    for edge_index, edge in enumerate(edges):
        relation = edge.get(type_key)

        if relation not in MAP_RELATIONS:
            continue

        if edge.get("verification_status") in {
            "LEGACY_UNVERIFIED",
            "REJECTED",
        }:
            continue

        source = str(edge.get(source_key))
        target = str(edge.get(target_key))

        source_node = indexes["by_id"].get(source, {})
        target_node = indexes["by_id"].get(target, {})

        source_type = node_type(source_node)
        target_type = node_type(target_node)

        if "MapRegion" not in {source_type, target_type}:
            continue

        map_node = (
            source_node
            if source_type == "MapRegion"
            else target_node
        )

        entity_node = (
            target_node
            if source_type == "MapRegion"
            else source_node
        )

        entity_category = entity_node.get("category")
        entity_group = semantic_group(entity_category)

        if (
            node_type(entity_node) != "EgoState"
            and entity_group not in SUPPORTED_ROAD_USERS
        ):
            continue

        map_layer = (
            map_node.get("map_layer")
            or edge.get("lane_kind")
            or map_node.get("category")
        )

        key = (
            graph_id,
            relation,
            source,
            target,
        )

        if key in seen:
            continue

        seen.add(key)

        connector = (
            str(map_layer).lower()
            in {
                "lane_connector",
                "lane connector",
            }
            or edge.get("lane_kind") == "LANE_CONNECTOR"
        )

        records.append(
            make_record(
                graph_id=graph_id,
                family="QF_MAP_RELATION",
                candidate_key=(
                    f"{relation}:{source}:{target}"
                ),
                candidate_ids={
                    "entity_node_id": node_id(entity_node),
                    "map_node_id": node_id(map_node),
                    "edge_index": edge_index,
                },
                world_truth_fact={
                    "relation": relation,
                    "entity_node_id": node_id(entity_node),
                    "map_node_id": node_id(map_node),
                    "map_layer": map_layer,
                },
                reason=(
                    "validated relation between an ego or "
                    "supported road-user entity and a map region"
                ),
                evidence_route="DIRECT_OR_MAP_GROUNDED",
                difficulty={
                    "entity_group": entity_group,
                    "map_layer": map_layer,
                    "intersection_sensitive": connector,
                    "association_type":
                        edge.get("association_type"),
                },
                review_required=connector,
            )
        )

    return records


def collect_motion_candidates(
    graph_id,
    nodes,
    indexes,
):
    records = []

    for node in nodes:
        if node_type(node) != "AgentTrack":
            continue

        state = node.get("motion_state")

        if state not in {
            "STATIONARY",
            "MOVING",
            "MOVING_TOWARD",
            "MOVING_AWAY",
        }:
            continue

        if (
            node.get("motion_verification_status")
            != "DERIVED_VALIDATED"
        ):
            continue

        category = track_category(node, indexes)
        group = semantic_group(category)

        if group not in SUPPORTED_ROAD_USERS:
            continue

        identifier = str(node_id(node))
        metrics = node.get("motion_metrics", {})

        records.append(
            make_record(
                graph_id=graph_id,
                family="QF_MOTION_STATE",
                candidate_key=f"{identifier}:{state}",
                candidate_ids={
                    "track_node_id": identifier,
                },
                world_truth_fact={
                    "motion_state": state,
                    "track_node_id": identifier,
                },
                reason=(
                    "validated track-level motion state with "
                    "supported road-user category"
                ),
                evidence_route="TEMPORAL",
                difficulty={
                    "semantic_group": group,
                    "category": category,
                    "motion_state": state,
                    "duration_s": first_present(
                        metrics,
                        ["duration_s", "track_duration_s"],
                    ),
                    "displacement_m": first_present(
                        metrics,
                        [
                            "displacement_m",
                            "total_displacement_m",
                        ],
                    ),
                    "average_speed_mps": first_present(
                        metrics,
                        ["average_speed_mps", "speed_mps"],
                    ),
                },
                review_required=(state == "MOVING"),
            )
        )

    return records


def collect_temporal_relation_candidates(
    graph_id,
    edges,
    source_key,
    target_key,
    type_key,
):
    records = []
    seen = set()

    for edge_index, edge in enumerate(edges):
        if edge.get(type_key) != TEMPORAL_CHANGE_RELATION:
            continue

        if (
            edge.get("verification_status")
            != "DERIVED_VALIDATED"
        ):
            continue

        group_a = edge.get(
            "endpoint_a_semantic_group"
        )
        group_b = edge.get(
            "endpoint_b_semantic_group"
        )

        if (
            group_a not in SUPPORTED_ROAD_USERS
            or group_b not in SUPPORTED_ROAD_USERS
        ):
            continue

        source = str(edge.get(source_key))
        target = str(edge.get(target_key))
        label = edge.get("temporal_change_type")
        sample_t0 = edge.get("sample_t0")
        sample_t1 = edge.get("sample_t1")

        key = (
            graph_id,
            source,
            target,
            label,
            sample_t0,
            sample_t1,
        )

        if key in seen:
            continue

        seen.add(key)

        records.append(
            make_record(
                graph_id=graph_id,
                family="QF_TEMPORAL_RELATION_CHANGE",
                candidate_key=(
                    f"{source}:{target}:{label}:"
                    f"{sample_t0}:{sample_t1}"
                ),
                candidate_ids={
                    "endpoint_a_track_id": source,
                    "endpoint_b_track_id": target,
                    "edge_index": edge_index,
                    "sample_t0": sample_t0,
                    "sample_t1": sample_t1,
                },
                world_truth_fact={
                    "temporal_change_type": label,
                    "relation_t0":
                        edge.get("relation_t0"),
                    "relation_t1":
                        edge.get("relation_t1"),
                },
                reason=(
                    "validated informative temporal relation "
                    "between supported road-user tracks"
                ),
                evidence_route="TEMPORAL",
                difficulty={
                    "endpoint_a_group": group_a,
                    "endpoint_b_group": group_b,
                    "distance_t0_m":
                        edge.get("distance_t0_m"),
                    "distance_t1_m":
                        edge.get("distance_t1_m"),
                    "distance_change_m":
                        edge.get("distance_change_m"),
                    "endpoint_order_semantics":
                        edge.get(
                            "endpoint_order_semantics"
                        ),
                    "symmetric_pair":
                        edge.get("symmetric_pair"),
                },
                review_required=False,
            )
        )

    return records


def collect_cross_view_candidates(
    graph_id,
    edges,
    indexes,
    source_key,
    target_key,
    type_key,
):
    records = []
    seen = set()

    for edge_index, edge in enumerate(edges):
        if edge.get(type_key) != "cross_view_observed_in":
            continue

        source = str(edge.get(source_key))
        target = str(edge.get(target_key))

        source_node = indexes["by_id"].get(source, {})
        target_node = indexes["by_id"].get(target, {})

        if node_type(source_node) == "AgentState":
            entity_id = source
            entity_node = source_node
            config_node = target_node
        elif node_type(target_node) == "AgentState":
            entity_id = target
            entity_node = target_node
            config_node = source_node
        else:
            continue

        category = entity_node.get("category")
        group = semantic_group(category)

        if group not in SUPPORTED_ROAD_USERS:
            continue

        visible_cameras = sorted(
            set(
                entity_node.get("visible_cameras")
                or []
            )
        )

        outside_cameras = sorted(
            set(
                entity_node.get("outside_view_cameras")
                or []
            )
        )

        supporting_frames = list(
            edge.get("supporting_frames")
            or []
        )

        if not visible_cameras:
            continue

        if not outside_cameras:
            continue

        if "CAM_FRONT" in outside_cameras:
            anchor_camera = "CAM_FRONT"
        else:
            anchor_camera = outside_cameras[0]

        key = (
            graph_id,
            entity_id,
            anchor_camera,
            tuple(visible_cameras),
        )

        if key in seen:
            continue

        seen.add(key)

        records.append(
            make_record(
                graph_id=graph_id,
                family="QF_CROSS_VIEW_RECOVERY",
                candidate_key=(
                    f"{entity_id}:"
                    f"{anchor_camera}:"
                    f"{','.join(visible_cameras)}"
                ),
                candidate_ids={
                    "agent_state_id": entity_id,
                    "observation_configuration_id":
                        node_id(config_node),
                    "cross_view_edge_index":
                        edge_index,
                    "supporting_frame_ids":
                        supporting_frames,
                },
                world_truth_fact={
                    "entity_id": entity_id,
                    "entity_category": category,
                },
                reason=(
                    "target is unavailable in the selected "
                    "anchor camera but visible in at least one "
                    "synchronized alternative camera"
                ),
                evidence_route="CROSS_VIEW",
                difficulty={
                    "semantic_group": group,
                    "category": category,
                    "anchor_camera": anchor_camera,
                    "anchor_support_state":
                        "UNAVAILABLE_CANDIDATE",
                    "supporting_cameras":
                        visible_cameras,
                    "outside_view_cameras":
                        outside_cameras,
                    "supporting_camera_count":
                        len(visible_cameras),
                    "supporting_frame_count":
                        len(supporting_frames),
                    "configuration_type":
                        config_node.get(
                            "configuration_type"
                        ),
                    "visibility_token":
                        entity_node.get(
                            "visibility_token"
                        ),
                    "forward_m":
                        entity_node.get(
                            "ego_relative",
                            {},
                        ).get("forward_m"),
                    "distance_m":
                        entity_node.get(
                            "ego_relative",
                            {},
                        ).get("distance_m"),
                },
                review_required=True,
            )
        )

    return records


def source_level_key(record, indexes):
    family = record["question_family"]
    ids = record["candidate_ids"]

    if family == "QF_MOTION_STATE":
        node = indexes["by_id"].get(
            str(ids["track_node_id"]),
            {},
        )

        return (
            family,
            source_identity(node),
            record["world_truth_fact"].get(
                "motion_state"
            ),
        )

    if family == "QF_CROSS_VIEW_RECOVERY":
        node = indexes["by_id"].get(
            str(ids["agent_state_id"]),
            {},
        )

        difficulty = record.get(
            "difficulty_attributes",
            {},
        )

        return (
            family,
            source_identity(node),
            difficulty.get("anchor_camera"),
            tuple(
                difficulty.get(
                    "supporting_cameras",
                    [],
                )
            ),
        )

    if family == "QF_TEMPORAL_RELATION_CHANGE":
        return (
            family,
            ids.get("endpoint_a_track_id"),
            ids.get("endpoint_b_track_id"),
            record["world_truth_fact"].get(
                "temporal_change_type"
            ),
            ids.get("sample_t0"),
            ids.get("sample_t1"),
        )

    return (
        family,
        record["candidate_key"],
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        default=(
            "../driveanswer_stage1_v2_world_truth_temporal/"
            "graphs"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=(
            "driveanswer_question_family_eligibility"
        ),
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    eligibility_path = (
        output_dir
        / "initial_five_family_candidates.jsonl"
    )
    eligibility_path.unlink(missing_ok=True)

    family_counts = Counter()
    eligible_graphs = defaultdict(set)
    review_counts = Counter()
    relation_counts = defaultdict(Counter)
    semantic_counts = defaultdict(Counter)
    evidence_counts = defaultdict(Counter)
    candidates_per_graph = defaultdict(Counter)
    source_occurrences = Counter()
    source_examples = defaultdict(list)
    distance_values = []
    supporting_camera_counts = []
    total_graphs = 0

    for graph_path in sorted(
        input_dir.glob("*.json")
    ):
        graph = load_json(graph_path)

        graph_id = str(
            graph.get("graph_id")
            or graph.get("id")
            or graph_path.stem
        )

        nodes = graph.get("nodes", [])
        edges = graph.get("edges", [])

        source_key, target_key, type_key = edge_keys(
            edges
        )
        indexes = build_indexes(nodes)

        family_records = []

        family_records.extend(
            collect_spatial_candidates(
                graph_id,
                edges,
                indexes,
                source_key,
                target_key,
                type_key,
            )
        )

        family_records.extend(
            collect_map_candidates(
                graph_id,
                edges,
                indexes,
                source_key,
                target_key,
                type_key,
            )
        )

        family_records.extend(
            collect_motion_candidates(
                graph_id,
                nodes,
                indexes,
            )
        )

        family_records.extend(
            collect_temporal_relation_candidates(
                graph_id,
                edges,
                source_key,
                target_key,
                type_key,
            )
        )

        family_records.extend(
            collect_cross_view_candidates(
                graph_id,
                edges,
                indexes,
                source_key,
                target_key,
                type_key,
            )
        )

        append_jsonl(
            eligibility_path,
            family_records,
        )

        graph_family_counts = Counter()

        for record in family_records:
            family = record["question_family"]

            family_counts[family] += 1
            graph_family_counts[family] += 1
            eligible_graphs[family].add(graph_id)

            review_counts[
                (
                    family,
                    record["review_required"],
                )
            ] += 1

            evidence_counts[family][
                record.get("evidence_route")
            ] += 1

            difficulty = record.get(
                "difficulty_attributes",
                {},
            )

            relation = (
                difficulty.get("relation")
                or difficulty.get("motion_state")
                or record[
                    "world_truth_fact"
                ].get("temporal_change_type")
                or record[
                    "world_truth_fact"
                ].get("relation")
            )

            if relation:
                relation_counts[family][relation] += 1

            group_a = difficulty.get(
                "endpoint_a_group"
            )
            group_b = difficulty.get(
                "endpoint_b_group"
            )

            if group_a or group_b:
                semantic_counts[family][
                    f"{group_a} -> {group_b}"
                ] += 1

            elif difficulty.get("semantic_group"):
                semantic_counts[family][
                    difficulty["semantic_group"]
                ] += 1

            elif difficulty.get("entity_group"):
                semantic_counts[family][
                    difficulty["entity_group"]
                ] += 1

            for key in [
                "distance_t0_m",
                "distance_t1_m",
            ]:
                if difficulty.get(key) is not None:
                    distance_values.append(
                        difficulty[key]
                    )

            if (
                difficulty.get(
                    "supporting_camera_count"
                )
                is not None
            ):
                supporting_camera_counts.append(
                    difficulty[
                        "supporting_camera_count"
                    ]
                )

            unique_key = source_level_key(
                record,
                indexes,
            )

            source_occurrences[unique_key] += 1

            if len(source_examples[unique_key]) < 3:
                source_examples[
                    unique_key
                ].append(
                    {
                        "graph_id": graph_id,
                        "candidate_key":
                            record["candidate_key"],
                    }
                )

        for family, count in (
            graph_family_counts.items()
        ):
            candidates_per_graph[family][
                graph_id
            ] = count

        total_graphs += 1

    duplicate_occurrences = Counter()
    unique_source_candidates = Counter()

    for source_key, occurrence_count in (
        source_occurrences.items()
    ):
        family = source_key[0]
        unique_source_candidates[family] += 1

        if occurrence_count > 1:
            duplicate_occurrences[family] += (
                occurrence_count - 1
            )

    family_summary = {}

    all_families = [
        "QF_SPATIAL_RELATION",
        "QF_MAP_RELATION",
        "QF_MOTION_STATE",
        "QF_TEMPORAL_RELATION_CHANGE",
        "QF_CROSS_VIEW_RECOVERY",
    ]

    for family in all_families:
        graph_counts = list(
            candidates_per_graph[
                family
            ].values()
        )

        total = family_counts[family]
        unique_count = (
            unique_source_candidates[family]
        )
        duplicate_count = (
            duplicate_occurrences[family]
        )

        family_summary[family] = {
            "eligible_graph_count":
                len(eligible_graphs[family]),
            "eligible_graph_share": (
                len(eligible_graphs[family])
                / total_graphs
                if total_graphs
                else 0
            ),
            "candidate_count": total,
            "unique_source_candidate_count":
                unique_count,
            "estimated_overlap_duplicate_count":
                duplicate_count,
            "estimated_overlap_duplicate_rate": (
                duplicate_count / total
                if total
                else 0
            ),
            "candidates_per_eligible_graph":
                numeric_summary(graph_counts),
            "review_required_count":
                review_counts[(family, True)],
            "review_required_share": (
                review_counts[(family, True)]
                / total
                if total
                else 0
            ),
            "relation_or_state_distribution":
                dict(
                    relation_counts[
                        family
                    ].most_common()
                ),
            "semantic_distribution":
                dict(
                    semantic_counts[
                        family
                    ].most_common()
                ),
            "evidence_route_distribution":
                dict(
                    evidence_counts[
                        family
                    ].most_common()
                ),
        }

    repeated_examples = [
        {
            "source_key": list(key),
            "occurrence_count": count,
            "example_graph_candidates":
                source_examples[key],
        }
        for key, count
        in source_occurrences.most_common(50)
        if count > 1
    ]

    summary = {
        "input_graph_count": total_graphs,
        "candidate_file": str(
            eligibility_path
        ),
        "family_summary": family_summary,
        "temporal_distance_summary":
            numeric_summary(distance_values),
        "cross_view_supporting_camera_summary":
            numeric_summary(
                supporting_camera_counts
            ),
        "top_repeated_source_candidates":
            repeated_examples,
    }

    save_json(
        output_dir
        / "initial_five_family_summary.json",
        summary,
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
