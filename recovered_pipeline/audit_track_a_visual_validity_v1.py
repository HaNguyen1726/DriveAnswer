#!/usr/bin/env python3

import json
from pathlib import Path
from collections import Counter, defaultdict


ROOT = Path(
    "/home/b845s937/Desktop/DriveAnswer/full_trainval_l1_l3"
)

QUESTIONS = (
    ROOT
    / "track_a_questions_v4_spatial"
    / "track_a_questions_v4_spatial.jsonl"
)

EXACT = (
    ROOT
    / "track_a_exact_inputs_v1"
    / "track_a_questions_exact_v1.jsonl"
)

GRAPHS = (
    ROOT
    / "graphs_visibility_v1"
)

OUT = (
    ROOT
    / "track_a_exact_inputs_v1"
    / "track_a_visual_validity_audit_v1.json"
)


OBS_RELATIONS = {
    "observed_in",
    "partially_observed_in",
}

AGENT_TYPES = {
    "AgentState",
}


# ============================================================
# HELPERS
# ============================================================

def attrs(obj):
    out = {}

    for key in (
        "attributes",
        "properties",
        "metadata",
        "data",
    ):
        value = obj.get(key)

        if isinstance(value, dict):
            out.update(value)

    for key, value in obj.items():

        if key not in {
            "attributes",
            "properties",
            "metadata",
            "data",
        }:
            out.setdefault(
                key,
                value,
            )

    return out


def nodes_of(graph):

    value = graph.get(
        "nodes",
        [],
    )

    if isinstance(
        value,
        dict,
    ):
        return list(
            value.values()
        )

    return value


def edges_of(graph):

    value = graph.get(
        "edges",
        [],
    )

    if isinstance(
        value,
        dict,
    ):
        return list(
            value.values()
        )

    return value


def node_id(node):

    return (
        node.get("id")
        or node.get("node_id")
        or attrs(node).get("id")
    )


def node_type(node):

    a = attrs(
        node
    )

    return (
        node.get("node_type")
        or node.get("type")
        or a.get("node_type")
        or a.get("type")
    )


def edge_type(edge):

    a = attrs(
        edge
    )

    return str(
        edge.get("relation")
        or edge.get("type")
        or edge.get("edge_type")
        or a.get("relation")
        or a.get("type")
        or ""
    ).lower()


def edge_source(edge):

    a = attrs(
        edge
    )

    return (
        edge.get("source")
        or edge.get("source_id")
        or edge.get("source_node_id")
        or a.get("source")
    )


def edge_target(edge):

    a = attrs(
        edge
    )

    return (
        edge.get("target")
        or edge.get("target_id")
        or edge.get("target_node_id")
        or a.get("target")
    )


def coarse_category(category):

    text = str(
        category or ""
    ).lower()

    if "pedestrian" in text:
        return "PEDESTRIAN"

    if "bicycle" in text:
        return "BICYCLE"

    if "motorcycle" in text:
        return "MOTORCYCLE"

    if "car" in text:
        return "CAR"

    if "truck" in text:
        return "TRUCK"

    if "bus" in text:
        return "BUS"

    if "trailer" in text:
        return "TRAILER"

    if "construction" in text:
        return "CONSTRUCTION_VEHICLE"

    if "vehicle" in text:
        return "OTHER_VEHICLE"

    if "trafficcone" in text:
        return "TRAFFIC_CONE"

    if "barrier" in text:
        return "BARRIER"

    return str(
        category or "UNKNOWN"
    ).upper()


def bbox_stats(bbox):

    if (
        not isinstance(
            bbox,
            list,
        )
        or len(
            bbox
        ) != 4
    ):
        return None

    x1, y1, x2, y2 = bbox

    width = max(
        0.0,
        float(x2) - float(x1),
    )

    height = max(
        0.0,
        float(y2) - float(y1),
    )

    return {
        "width_px":
            width,

        "height_px":
            height,

        "area_px":
            width * height,
    }


# ============================================================
# GRAPH INDEX
# ============================================================

def graph_index(graph):

    nodes = {
        node_id(node):
            node
        for node in nodes_of(
            graph
        )
        if node_id(
            node
        )
    }

    visible_by_frame = defaultdict(
        set
    )

    obs_edge = {}

    for edge in edges_of(
        graph
    ):

        relation = edge_type(
            edge
        )

        if relation not in OBS_RELATIONS:
            continue

        source = edge_source(
            edge
        )

        target = edge_target(
            edge
        )

        if (
            source not in nodes
            or target not in nodes
        ):
            continue

        if node_type(
            nodes[source]
        ) not in AGENT_TYPES:
            continue

        if node_type(
            nodes[target]
        ) != "CameraFrame":
            continue

        visible_by_frame[
            target
        ].add(
            source
        )

        obs_edge[
            (
                source,
                target,
            )
        ] = edge

    categories = {}

    for nid, node in nodes.items():

        if node_type(
            node
        ) != "AgentState":
            continue

        a = attrs(
            node
        )

        categories[
            nid
        ] = coarse_category(
            a.get(
                "category"
            )
            or a.get(
                "graph_category"
            )
            or a.get(
                "category_name"
            )
        )

    return {
        "nodes":
            nodes,

        "visible_by_frame":
            visible_by_frame,

        "obs_edge":
            obs_edge,

        "categories":
            categories,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    source_records = {}

    with QUESTIONS.open() as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            record = json.loads(
                line
            )

            qid = (
                record[
                    "question_instance"
                ][
                    "id"
                ]
            )

            source_records[
                qid
            ] = record

    exact_records = {}

    with EXACT.open() as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            record = json.loads(
                line
            )

            exact_records[
                record[
                    "question_id"
                ]
            ] = record

    graph_cache = {}

    counts = Counter()
    family_counts = Counter()

    weak_collision_by_family = Counter()
    strong_quality_by_family = Counter()

    same_image_pairs = Counter()

    strong_height_bins = Counter()

    examples = defaultdict(
        list
    )

    for qid, exact in exact_records.items():

        source = source_records.get(
            qid
        )

        if source is None:
            counts[
                "SOURCE_RECORD_MISSING"
            ] += 1
            continue

        qi = source[
            "question_instance"
        ]

        tq = source[
            "track_a_question"
        ]

        family = qi[
            "question_family"
        ]

        family_counts[
            family
        ] += 1

        graph_file = qi[
            "graph_file"
        ]

        if graph_file not in graph_cache:

            graph = json.loads(
                (
                    GRAPHS
                    / graph_file
                ).read_text()
            )

            graph_cache[
                graph_file
            ] = graph_index(
                graph
            )

        index = graph_cache[
            graph_file
        ]

        strong_frames = {
            x[
                "frame_id"
            ]
            for x in exact[
                "strong"
            ][
                "frames"
            ]
        }

        weak_frames = {
            x[
                "frame_id"
            ]
            for x in exact[
                "weak"
            ][
                "frames"
            ]
        }

        # ----------------------------------------------------
        # Exact strong/weak camera-image overlap.
        # ----------------------------------------------------

        overlap = (
            strong_frames
            & weak_frames
        )

        if (
            strong_frames
            == weak_frames
        ):

            same_image_pairs[
                family
            ] += 1

        # ----------------------------------------------------
        # Evaluate every linguistic target.
        # ----------------------------------------------------

        targets = tq.get(
            "targets",
            []
        )

        for target in targets:

            target_id = target.get(
                "target_state_id"
            )

            if not target_id:
                continue

            target_category = (
                target.get(
                    "coarse_category"
                )
            )

            if target_category:
                target_category = coarse_category(
                    target_category
                )

            else:
                target_category = index[
                    "categories"
                ].get(
                    target_id,
                    "UNKNOWN",
                )

            # =================================================
            # STRONG VISUAL ADEQUACY
            # =================================================

            target_strong_frames = [
                fid
                for fid in strong_frames
                if target_id
                in index[
                    "visible_by_frame"
                ].get(
                    fid,
                    set(),
                )
            ]

            if not target_strong_frames:

                counts[
                    "STRONG_TARGET_NOT_DIRECTLY_VISIBLE"
                ] += 1

                strong_quality_by_family[
                    family
                ] += 1

                if len(
                    examples[
                        "STRONG_TARGET_NOT_VISIBLE"
                    ]
                ) < 30:

                    examples[
                        "STRONG_TARGET_NOT_VISIBLE"
                    ].append({
                        "question_id":
                            qid,

                        "family":
                            family,

                        "target_id":
                            target_id,

                        "referring_expression":
                            target.get(
                                "referring_expression"
                            ),
                    })

            construction_frame = target.get(
                "construction_frame_id"
            )

            construction_bbox = target.get(
                "bbox_xyxy"
            )

            stats = bbox_stats(
                construction_bbox
            )

            if (
                construction_frame
                in strong_frames
                and stats
            ):

                h = stats[
                    "height_px"
                ]

                if h < 20:
                    bucket = "<20"

                elif h < 30:
                    bucket = "20-29"

                elif h < 40:
                    bucket = "30-39"

                elif h < 60:
                    bucket = "40-59"

                else:
                    bucket = ">=60"

                strong_height_bins[
                    (
                        family,
                        bucket,
                    )
                ] += 1

                # Do NOT automatically drop.
                # Merely flag conservative small-target cases.
                if h < 40:

                    counts[
                        "STRONG_TARGET_HEIGHT_LT40"
                    ] += 1

                    strong_quality_by_family[
                        family
                    ] += 1

                    if len(
                        examples[
                            "STRONG_SMALL_TARGET"
                        ]
                    ) < 30:

                        examples[
                            "STRONG_SMALL_TARGET"
                        ].append({
                            "question_id":
                                qid,

                            "family":
                                family,

                            "target_id":
                                target_id,

                            "height_px":
                                round(
                                    h,
                                    2,
                                ),

                            "width_px":
                                round(
                                    stats[
                                        "width_px"
                                    ],
                                    2,
                                ),

                            "expression":
                                target.get(
                                    "referring_expression"
                                ),
                        })

            # =================================================
            # WEAK TARGET PRESENCE
            # =================================================

            target_present_weak = any(
                target_id
                in index[
                    "visible_by_frame"
                ].get(
                    fid,
                    set(),
                )
                for fid in weak_frames
            )

            if target_present_weak:

                counts[
                    "WEAK_TARGET_ID_STILL_VISIBLE"
                ] += 1

                weak_collision_by_family[
                    family
                ] += 1

            # =================================================
            # WEAK REFERENTIAL COLLISION
            #
            # Conservative:
            # another visible entity of same semantic category
            # can potentially satisfy the expression.
            # =================================================

            same_category_distractors = set()

            for fid in weak_frames:

                for other_id in index[
                    "visible_by_frame"
                ].get(
                    fid,
                    set(),
                ):

                    if other_id == target_id:
                        continue

                    other_category = index[
                        "categories"
                    ].get(
                        other_id,
                        "UNKNOWN",
                    )

                    if (
                        other_category
                        == target_category
                    ):
                        same_category_distractors.add(
                            other_id
                        )

            if same_category_distractors:

                counts[
                    "WEAK_SAME_CATEGORY_DISTRACTOR"
                ] += 1

                weak_collision_by_family[
                    family
                ] += 1

                if len(
                    examples[
                        "WEAK_REFERENTIAL_COLLISION"
                    ]
                ) < 50:

                    examples[
                        "WEAK_REFERENTIAL_COLLISION"
                    ].append({
                        "question_id":
                            qid,

                        "family":
                            family,

                        "target_id":
                            target_id,

                        "target_category":
                            target_category,

                        "expression":
                            target.get(
                                "referring_expression"
                            ),

                        "distractor_count":
                            len(
                                same_category_distractors
                            ),

                        "distractor_ids":
                            sorted(
                                same_category_distractors
                            )[:20],
                    })

    report = {
        "question_count":
            len(
                exact_records
            ),

        "family_counts":
            dict(
                family_counts
            ),

        "audit_counts":
            dict(
                counts
            ),

        "same_exact_camera_frame_sets_by_family":
            dict(
                same_image_pairs
            ),

        "weak_collision_flags_by_family":
            dict(
                weak_collision_by_family
            ),

        "strong_visual_quality_flags_by_family":
            dict(
                strong_quality_by_family
            ),

        "strong_construction_bbox_height_distribution": {
            str(k):
                v
            for k, v in sorted(
                strong_height_bins.items()
            )
        },

        "important_interpretation": {
            "WEAK_SAME_CATEGORY_DISTRACTOR":
                (
                    "Conservative referential-collision flag. "
                    "The intended target is not necessarily present, "
                    "but another visible entity of the same semantic "
                    "category could plausibly satisfy the linguistic "
                    "description."
                ),

            "STRONG_TARGET_HEIGHT_LT40":
                (
                    "Diagnostic only. Small projected targets may be "
                    "visually weak; this audit does not automatically "
                    "declare them insufficient."
                ),

            "same_exact_camera_frame_sets":
                (
                    "Expected for current Map Relation because strong "
                    "and weak share the camera observation while strong "
                    "adds map evidence. Unexpected equality outside Map "
                    "should be investigated."
                ),
        },

        "examples":
            dict(
                examples
            ),
    }

    OUT.write_text(
        json.dumps(
            report,
            indent=2,
        )
    )

    print("=" * 80)
    print("TRACK A VISUAL / REFERENTIAL VALIDITY AUDIT v1")
    print("=" * 80)

    print(
        "questions:",
        f"{len(exact_records):,}",
    )

    print("\nSAME EXACT STRONG/WEAK CAMERA SET")

    for family, count in sorted(
        same_image_pairs.items()
    ):

        print(
            f"  {family:38s} "
            f"{count:,}"
        )

    print("\nWEAK REFERENTIAL-COLLISION FLAGS")

    for family, count in sorted(
        weak_collision_by_family.items()
    ):

        print(
            f"  {family:38s} "
            f"{count:,}"
        )

    print("\nSTRONG VISUAL-QUALITY FLAGS")

    for family, count in sorted(
        strong_quality_by_family.items()
    ):

        print(
            f"  {family:38s} "
            f"{count:,}"
        )

    print("\nKEY COUNTS")

    for key in (
        "WEAK_TARGET_ID_STILL_VISIBLE",
        "WEAK_SAME_CATEGORY_DISTRACTOR",
        "STRONG_TARGET_NOT_DIRECTLY_VISIBLE",
        "STRONG_TARGET_HEIGHT_LT40",
    ):

        print(
            f"  {key:40s} "
            f"{counts[key]:,}"
        )

    print("\nAudit:")
    print(
        OUT
    )


if __name__ == "__main__":
    main()
