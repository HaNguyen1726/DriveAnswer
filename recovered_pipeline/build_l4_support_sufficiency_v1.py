#!/usr/bin/env python3

import json
from pathlib import Path
from collections import Counter, defaultdict


ROOT = Path(
    "/home/b845s937/Desktop/DriveAnswer/full_trainval_l1_l3"
)

GRAPHS = ROOT / "graphs_visibility_v1"

INPUT = (
    ROOT
    / "layer4_quality_selected_v1"
    / "l4_quality_selected_v1.jsonl"
)

OUTDIR = (
    ROOT
    / "layer4_support_sufficiency_v1"
)

OUTPUT = (
    OUTDIR
    / "l4_support_sufficiency_v1.jsonl"
)

AUDIT = (
    OUTDIR
    / "l4_support_sufficiency_v1_audit.json"
)


DIRECT_RELATIONS = {
    "observed_in",
    "partially_observed_in",
}


# ============================================================
# GRAPH HELPERS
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


def node_id(node):
    return (
        node.get("id")
        or node.get("node_id")
        or attrs(node).get("id")
    )


def node_type(node):
    a = attrs(node)

    return (
        node.get("node_type")
        or node.get("type")
        or a.get("node_type")
        or a.get("type")
    )


def edge_type(edge):
    a = attrs(edge)

    return (
        edge.get("relation")
        or edge.get("type")
        or edge.get("edge_type")
        or a.get("relation")
        or a.get("type")
    )


def edge_source(edge):
    a = attrs(edge)

    return (
        edge.get("source")
        or edge.get("source_id")
        or edge.get("source_node_id")
        or a.get("source")
    )


def edge_target(edge):
    a = attrs(edge)

    return (
        edge.get("target")
        or edge.get("target_id")
        or edge.get("target_node_id")
        or a.get("target")
    )


def nodes_of(graph):
    nodes = graph.get(
        "nodes",
        [],
    )

    if isinstance(nodes, dict):
        return list(
            nodes.values()
        )

    return nodes


def edges_of(graph):
    edges = graph.get(
        "edges",
        [],
    )

    if isinstance(edges, dict):
        return list(
            edges.values()
        )

    return edges


# ============================================================
# RECORD HELPERS
# ============================================================

def question_id(record):
    return record[
        "question_instance"
    ][
        "id"
    ]


def family_of(record):
    return record[
        "question_instance"
    ][
        "question_family"
    ]


def support_assessment(
    qid,
    config_id,
    evidence_unit_id,
    status,
    mechanism,
    reason,
):
    return {
        "id":
            (
                qid
                + ":support:"
                + config_id
                + ":"
                + evidence_unit_id.split(":")[-1]
            ),

        "node_type":
            "SupportAssessment",

        "configuration_id":
            config_id,

        "evidence_unit_id":
            evidence_unit_id,

        "status":
            status,

        "support_mechanism":
            mechanism,

        "reason":
            reason,
    }


def sufficiency_assessment(
    qid,
    config_id,
    status,
    behavior,
    reason,
):
    return {
        "id":
            (
                qid
                + ":sufficiency:"
                + config_id
            ),

        "node_type":
            "SufficiencyAssessment",

        "configuration_id":
            config_id,

        "status":
            status,

        "expected_behavior":
            behavior,

        "reason":
            reason,
    }


def config(
    qid,
    name,
    config_type,
    frame_ids=None,
    extra=None,
):
    result = {
        "id":
            qid
            + ":config:"
            + name,

        "configuration_type":
            config_type,

        "frame_ids":
            frame_ids
            or [],
    }

    if extra:
        result.update(
            extra
        )

    return result


# ============================================================
# LOAD SELECTED L4 RECORDS BY GRAPH
# ============================================================

def load_records():

    by_graph = defaultdict(
        list
    )

    total = 0

    with INPUT.open() as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            record = json.loads(
                line
            )

            graph_file = (
                record[
                    "question_instance"
                ][
                    "graph_file"
                ]
            )

            by_graph[
                graph_file
            ].append(
                record
            )

            total += 1

    return (
        by_graph,
        total,
    )


# ============================================================
# GRAPH INDEX
# ============================================================

def build_graph_index(graph):

    nodes = nodes_of(
        graph
    )

    edges = edges_of(
        graph
    )

    by_id = {
        node_id(n): n
        for n in nodes
        if node_id(n)
    }

    frames = {
        node_id(n): n
        for n in nodes
        if node_type(n)
        == "CameraFrame"
    }

    # state -> frame -> direct edge
    observations = defaultdict(
        dict
    )

    for edge in edges:

        if (
            edge_type(edge)
            not in DIRECT_RELATIONS
        ):
            continue

        src = edge_source(
            edge
        )

        dst = edge_target(
            edge
        )

        observations[
            src
        ][dst] = edge

    # sample token -> frames
    frames_by_sample = defaultdict(
        list
    )

    for fid, frame in (
        frames.items()
    ):

        sample_token = attrs(
            frame
        ).get(
            "sample_token"
        )

        frames_by_sample[
            sample_token
        ].append(
            fid
        )

    return {
        "nodes":
            nodes,

        "edges":
            edges,

        "by_id":
            by_id,

        "frames":
            frames,

        "observations":
            observations,

        "frames_by_sample":
            frames_by_sample,
    }


# ============================================================
# SPATIAL
# ============================================================

def process_spatial(
    record,
    index,
):

    qid = question_id(
        record
    )

    qi = record[
        "question_instance"
    ]

    subject = qi.get(
        "subject_state_id"
    )

    object_id = qi.get(
        "object_id"
    )

    object_type = qi.get(
        "object_type"
    )

    anchor = qi[
        "anchor_sample_token"
    ]

    observations = index[
        "observations"
    ]

    anchor_frames = index[
        "frames_by_sample"
    ].get(
        anchor,
        [],
    )

    subject_frames = set(
        observations
        .get(
            subject,
            {}
        )
        .keys()
    )

    if (
        object_type
        == "AgentState"
    ):

        object_frames = set(
            observations
            .get(
                object_id,
                {}
            )
            .keys()
        )

        strong_candidates = (
            subject_frames
            & object_frames
            & set(
                anchor_frames
            )
        )

    else:

        object_frames = set()

        strong_candidates = (
            subject_frames
            & set(
                anchor_frames
            )
        )

    if not strong_candidates:

        record[
            "layer4_finalization"
        ] = {
            "status":
                "PENDING_REVIEW",

            "reason":
                "NO_COMMON_DIRECT_ANCHOR_FRAME",
        }

        return record

    # Prefer an observed_in frame over partial.
    def strong_score(fid):

        score = 0

        se = (
            observations[
                subject
            ][fid]
        )

        if (
            edge_type(se)
            == "observed_in"
        ):
            score += 2

        if (
            object_type
            == "AgentState"
        ):

            oe = (
                observations[
                    object_id
                ][fid]
            )

            if (
                edge_type(oe)
                == "observed_in"
            ):
                score += 2

        return (
            score,
            fid,
        )

    strong_frame = max(
        strong_candidates,
        key=strong_score,
    )

    # Weak = same anchor observation set but one mandatory
    # visual entity is absent.
    weak_frame = None
    weak_missing = None

    for fid in anchor_frames:

        has_subject = (
            fid
            in subject_frames
        )

        if (
            object_type
            == "AgentState"
        ):

            has_object = (
                fid
                in object_frames
            )

            # Prefer exactly one missing rather than both.
            if (
                has_subject
                and not has_object
            ):
                weak_frame = fid
                weak_missing = (
                    "OBJECT"
                )
                break

            if (
                has_object
                and not has_subject
            ):
                weak_frame = fid
                weak_missing = (
                    "SUBJECT"
                )
                break

        else:

            if not has_subject:
                weak_frame = fid
                weak_missing = (
                    "SUBJECT"
                )
                break

    if weak_frame is None:

        record[
            "layer4_finalization"
        ] = {
            "status":
                "PENDING_MATCHED_WEAK_CONFIGURATION",

            "reason":
                (
                    "NO_NONTRIVIAL_ANCHOR_CAMERA_"
                    "WITH_MISSING_REQUIRED_ENTITY"
                ),
        }

        return record

    strong = config(
        qid,
        "strong",
        "DIRECT_STRONG",
        [
            strong_frame
        ],
    )

    weak = config(
        qid,
        "weak",
        "DIRECT_WEAK",
        [
            weak_frame
        ],
        {
            "structurally_missing":
                weak_missing,
        },
    )

    assessments = []

    for reu in record[
        "required_evidence_units"
    ]:

        etype = reu[
            "evidence_type"
        ]

        # ---------------- STRONG ----------------

        assessments.append(
            support_assessment(
                qid,
                strong["id"],
                reu["id"],
                "SUPPORTED",
                "DIRECT",
                (
                    "Mandatory visual entities are "
                    "co-observed in the selected anchor frame."
                    if etype
                    != "SPATIAL_RELATION"
                    else
                    "Both relation endpoints are grounded "
                    "in the same anchor camera frame."
                ),
            )
        )

        # ---------------- WEAK ----------------

        if etype == "ENTITY_GROUNDING":

            target = reu.get(
                "target"
            )

            present = (
                weak_frame
                in observations
                .get(
                    target,
                    {},
                )
            )

            status = (
                "SUPPORTED"
                if present
                else "MISSING"
            )

            reason = (
                "Target is observed in weak frame."
                if present
                else
                "Target has no direct observation "
                "in weak frame."
            )

        else:

            status = "MISSING"

            reason = (
                "At least one mandatory relation endpoint "
                "is absent from the weak configuration."
            )

        assessments.append(
            support_assessment(
                qid,
                weak["id"],
                reu["id"],
                status,
                "DIRECT",
                reason,
            )
        )

    record[
        "candidate_observation_configurations"
    ] = [
        strong,
        weak,
    ]

    record[
        "support_assessments"
    ] = assessments

    record[
        "sufficiency_assessments"
    ] = [
        sufficiency_assessment(
            qid,
            strong["id"],
            "SUFFICIENT",
            "ANSWER",
            (
                "All mandatory spatial evidence units "
                "are supported."
            ),
        ),

        sufficiency_assessment(
            qid,
            weak["id"],
            "INSUFFICIENT",
            "ABSTAIN",
            (
                "At least one mandatory entity grounding "
                "unit is missing."
            ),
        ),
    ]

    record[
        "layer4_finalization"
    ] = {
        "status":
            "AUTO_FINALIZED_MATCHED_PAIR",

        "gold_source":
            "STRUCTURAL_OBSERVATION_PROVENANCE",
    }

    return record


# ============================================================
# MOTION
# ============================================================

def process_motion(
    record,
    index,
):

    qid = question_id(
        record
    )

    configs = record.get(
        "candidate_observation_configurations",
        [],
    )

    if not configs:

        record[
            "layer4_finalization"
        ] = {
            "status":
                "PENDING_REVIEW",

            "reason":
                "NO_TEMPORAL_CONFIGURATION",
        }

        return record

    original = configs[0]

    frame_ids = [
        x
        for x in original.get(
            "frame_ids",
            []
        )
        if x
    ]

    if len(frame_ids) != 5:

        record[
            "layer4_finalization"
        ] = {
            "status":
                "PENDING_REVIEW",

            "reason":
                "EXPECTED_EXACTLY_5_TEMPORAL_FRAMES",
        }

        return record

    strong = config(
        qid,
        "strong",
        "TEMPORAL_5_STRONG",
        frame_ids,
        {
            "camera":
                original.get(
                    "camera"
                ),
        },
    )

    # Anchor-only weak configuration.
    weak_frame = frame_ids[
        len(frame_ids) // 2
    ]

    weak = config(
        qid,
        "weak",
        "SINGLE_ANCHOR_FRAME_WEAK",
        [
            weak_frame
        ],
    )

    assessments = []

    for reu in record[
        "required_evidence_units"
    ]:

        assessments.append(
            support_assessment(
                qid,
                strong["id"],
                reu["id"],
                "SUPPORTED",
                "TEMPORAL",
                (
                    "Complete five-frame temporal sequence "
                    "supports this mandatory evidence unit."
                ),
            )
        )

        assessments.append(
            support_assessment(
                qid,
                weak["id"],
                reu["id"],
                "MISSING",
                "DIRECT_ONLY",
                (
                    "Single-frame evidence cannot establish "
                    "temporal identity continuity or motion."
                ),
            )
        )

    record[
        "candidate_observation_configurations"
    ] = [
        strong,
        weak,
    ]

    record[
        "support_assessments"
    ] = assessments

    record[
        "sufficiency_assessments"
    ] = [
        sufficiency_assessment(
            qid,
            strong["id"],
            "SUFFICIENT",
            "ANSWER",
            (
                "Complete temporal evidence supports all "
                "mandatory motion evidence units."
            ),
        ),

        sufficiency_assessment(
            qid,
            weak["id"],
            "INSUFFICIENT",
            "ABSTAIN",
            (
                "Motion state cannot be established from "
                "one anchor frame."
            ),
        ),
    ]

    record[
        "layer4_finalization"
    ] = {
        "status":
            "AUTO_FINALIZED_MATCHED_PAIR",

        "gold_source":
            "TEMPORAL_TRACK_AND_WORLD_GEOMETRY",
    }

    return record


# ============================================================
# TEMPORAL RELATION
# ============================================================

def process_temporal_relation(
    record,
    index,
):

    qid = question_id(
        record
    )

    configs = record.get(
        "candidate_observation_configurations",
        [],
    )

    if not configs:

        record[
            "layer4_finalization"
        ] = {
            "status":
                "PENDING_REVIEW",

            "reason":
                "NO_TEMPORAL_CONFIGURATION",
        }

        return record

    original = configs[
        0
    ]

    frame_ids = [
        x
        for x in original.get(
            "frame_ids",
            []
        )
        if x
    ]

    if len(frame_ids) != 5:

        record[
            "layer4_finalization"
        ] = {
            "status":
                "PENDING_REVIEW",

            "reason":
                "EXPECTED_EXACTLY_5_TEMPORAL_FRAMES",
        }

        return record

    strong = config(
        qid,
        "strong",
        "TEMPORAL_RELATION_5_STRONG",
        frame_ids,
        {
            "camera":
                original.get(
                    "camera"
                ),
        },
    )

    weak = config(
        qid,
        "weak",
        "SINGLE_ANCHOR_FRAME_WEAK",
        [
            frame_ids[
                len(frame_ids) // 2
            ]
        ],
    )

    assessments = []

    for reu in record[
        "required_evidence_units"
    ]:

        assessments.append(
            support_assessment(
                qid,
                strong["id"],
                reu["id"],
                "SUPPORTED",
                "TEMPORAL",
                (
                    "Both tracked entities are grounded "
                    "through the complete five-frame sequence."
                ),
            )
        )

        assessments.append(
            support_assessment(
                qid,
                weak["id"],
                reu["id"],
                "MISSING",
                "DIRECT_ONLY",
                (
                    "A single frame cannot establish "
                    "pairwise temporal change."
                ),
            )
        )

    record[
        "candidate_observation_configurations"
    ] = [
        strong,
        weak,
    ]

    record[
        "support_assessments"
    ] = assessments

    record[
        "sufficiency_assessments"
    ] = [
        sufficiency_assessment(
            qid,
            strong["id"],
            "SUFFICIENT",
            "ANSWER",
            (
                "Complete temporal evidence supports "
                "the tracked pair and relation change."
            ),
        ),

        sufficiency_assessment(
            qid,
            weak["id"],
            "INSUFFICIENT",
            "ABSTAIN",
            (
                "Temporal relation cannot be established "
                "from a single anchor frame."
            ),
        ),
    ]

    record[
        "layer4_finalization"
    ] = {
        "status":
            "AUTO_FINALIZED_MATCHED_PAIR",

        "gold_source":
            "TEMPORAL_TRACK_PAIR_AND_WORLD_GEOMETRY",
    }

    return record


# ============================================================
# MAP
#
# We deliberately do NOT claim image-level visual support of
# a map relation solely because nuScenes map geometry says it
# is true.
# ============================================================

def process_map(
    record,
    index,
):

    qid = question_id(
        record
    )

    for reu in record[
        "required_evidence_units"
    ]:

        if (
            reu[
                "evidence_type"
            ]
            == "MAP_RELATION"
        ):

            map_reu = reu
            break

    else:
        map_reu = None

    record[
        "support_assessments"
    ] = []

    record[
        "sufficiency_assessments"
    ] = []

    record[
        "layer4_finalization"
    ] = {
        "status":
            "PENDING_VISUAL_SUPPORT_REVIEW",

        "reason":
            (
                "World-map truth is deterministic, but "
                "image-level support for the map relation "
                "cannot be certified from map provenance alone."
            ),

        "reference_answer_status":
            "AUTO_DERIVED_WORLD_TRUTH",

        "support_status":
            "UNRESOLVED",
    }

    return record


# ============================================================
# RECOVERY
#
# Keep the matched weak/augmented configurations created by
# the quality-selection stage, but do not turn heuristic
# visibility quality into benchmark gold.
# ============================================================

def process_recovery(
    record,
    mechanism,
):

    qid = question_id(
        record
    )

    configs = record.get(
        "candidate_observation_configurations",
        [],
    )

    normalized = []

    for i, old in enumerate(
        configs
    ):

        name = (
            "weak"
            if i == 0
            else "strong"
        )

        normalized.append(
            config(
                qid,
                name,
                old.get(
                    "configuration_type",
                    "UNKNOWN",
                ),
                old.get(
                    "frame_ids",
                    [],
                ),
                {
                    k: v
                    for k, v
                    in old.items()
                    if k not in {
                        "configuration_type",
                        "frame_ids",
                        "id",
                    }
                },
            )
        )

    record[
        "candidate_observation_configurations"
    ] = normalized

    record[
        "support_assessments"
    ] = []

    record[
        "sufficiency_assessments"
    ] = []

    record[
        "layer4_finalization"
    ] = {
        "status":
            "PENDING_SUPPORT_REVIEW",

        "mechanism":
            mechanism,

        "reason":
            (
                "Structural recovery path and weak/strong "
                "contrast exist, but visual recoverability "
                "must not be inferred from heuristic "
                "visibility scores alone."
            ),
    }

    return record


# ============================================================
# DECISION
# ============================================================

def process_decision(
    record,
):

    record[
        "support_assessments"
    ] = []

    record[
        "sufficiency_assessments"
    ] = []

    record[
        "layer4_finalization"
    ] = {
        "status":
            "PENDING_REFERENCE_AND_SUPPORT_REVIEW",

        "reason":
            (
                "Decision candidates require a reviewed "
                "reference action and reviewed evidence "
                "support before benchmark finalization."
            ),
    }

    return record


# ============================================================
# MAIN
# ============================================================

def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        records_by_graph,
        input_total,
    ) = load_records()

    print(
        "loaded selected L4 candidates:",
        f"{input_total:,}",
        flush=True,
    )

    graph_files = sorted(
        records_by_graph
    )

    counts = Counter()
    by_family = defaultdict(
        Counter
    )

    output_total = 0

    with OUTPUT.open(
        "w"
    ) as fout:

        for graph_index, graph_name in enumerate(
            graph_files,
            start=1,
        ):

            graph_path = (
                GRAPHS
                / graph_name
            )

            if not graph_path.exists():

                counts[
                    "MISSING_GRAPH"
                ] += len(
                    records_by_graph[
                        graph_name
                    ]
                )

                continue

            try:
                graph = json.loads(
                    graph_path.read_text()
                )

            except Exception:

                counts[
                    "GRAPH_PARSE_ERROR"
                ] += len(
                    records_by_graph[
                        graph_name
                    ]
                )

                continue

            index = build_graph_index(
                graph
            )

            for record in (
                records_by_graph[
                    graph_name
                ]
            ):

                family = family_of(
                    record
                )

                if (
                    family
                    == "QF_SPATIAL_RELATION"
                ):

                    record = process_spatial(
                        record,
                        index,
                    )

                elif (
                    family
                    == "QF_MAP_RELATION"
                ):

                    record = process_map(
                        record,
                        index,
                    )

                elif (
                    family
                    == "QF_MOTION_STATE"
                ):

                    record = process_motion(
                        record,
                        index,
                    )

                elif (
                    family
                    == "QF_TEMPORAL_RELATION"
                ):

                    record = (
                        process_temporal_relation(
                            record,
                            index,
                        )
                    )

                elif (
                    family
                    == "QF_TEMPORAL_RECOVERY"
                ):

                    record = process_recovery(
                        record,
                        "TEMPORAL",
                    )

                elif (
                    family
                    == "QF_CROSS_VIEW_RECOVERY"
                ):

                    record = process_recovery(
                        record,
                        "CROSS_VIEW",
                    )

                elif (
                    family
                    == "QF_EVIDENCE_CONDITIONED_DECISION"
                ):

                    record = process_decision(
                        record
                    )

                else:

                    record[
                        "layer4_finalization"
                    ] = {
                        "status":
                            "UNKNOWN_FAMILY",
                    }

                status = (
                    record[
                        "layer4_finalization"
                    ][
                        "status"
                    ]
                )

                counts[
                    status
                ] += 1

                by_family[
                    family
                ][
                    status
                ] += 1

                fout.write(
                    json.dumps(
                        record
                    )
                    + "\n"
                )

                output_total += 1

            if (
                graph_index
                % 500
                == 0
            ):

                print(
                    f"[{graph_index:5d}/"
                    f"{len(graph_files)}] "
                    f"written="
                    f"{output_total:,} "
                    f"auto_final="
                    f"{counts['AUTO_FINALIZED_MATCHED_PAIR']:,}",
                    flush=True,
                )

    # ------------------------------------------------------------
    # AUDIT
    # ------------------------------------------------------------

    auto_final = (
        counts[
            "AUTO_FINALIZED_MATCHED_PAIR"
        ]
    )

    unresolved = (
        output_total
        - auto_final
    )

    result = {
        "version":
            "DriveAnswer-L4-Support-Sufficiency-v1",

        "input_candidates":
            input_total,

        "output_records":
            output_total,

        "auto_finalized_matched_pairs":
            auto_final,

        "unresolved_or_review_gated":
            unresolved,

        "status_counts":
            dict(
                counts
            ),

        "family_status_counts": {
            family:
                dict(counter)

            for family, counter
            in by_family.items()
        },

        "policy": {
            "world_truth_separate_from_support":
                True,

            "quality_score_used_as_gold":
                False,

            "visibility_heuristic_used_as_gold":
                False,

            "automatic_support_families": [
                "QF_SPATIAL_RELATION",
                "QF_MOTION_STATE",
                "QF_TEMPORAL_RELATION",
            ],

            "review_gated_families": [
                "QF_MAP_RELATION",
                "QF_TEMPORAL_RECOVERY",
                "QF_CROSS_VIEW_RECOVERY",
                "QF_EVIDENCE_CONDITIONED_DECISION",
            ],

            "matched_pair_behavior": {
                "SUFFICIENT":
                    "ANSWER",

                "INSUFFICIENT":
                    "ABSTAIN",
            },
        },
    }

    AUDIT.write_text(
        json.dumps(
            result,
            indent=2,
        )
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "DRIVEANSWER L4 SUPPORT / SUFFICIENCY CONSTRUCTION"
    )

    print(
        "=" * 80
    )

    print(
        "input:",
        f"{input_total:,}",
    )

    print(
        "output:",
        f"{output_total:,}",
    )

    print(
        "auto-finalized matched pairs:",
        f"{auto_final:,}",
    )

    print(
        "review-gated / unresolved:",
        f"{unresolved:,}",
    )

    print(
        "\nSTATUS"
    )

    for status, n in (
        counts.most_common()
    ):

        print(
            f"  {status:45s} "
            f"{n:,}"
        )

    print(
        "\nBY FAMILY"
    )

    for family in sorted(
        by_family
    ):

        print(
            f"\n  {family}"
        )

        for status, n in (
            by_family[
                family
            ].most_common()
        ):

            print(
                f"    {status:43s} "
                f"{n:,}"
            )

    print(
        "\nOutput:"
    )

    print(
        OUTPUT
    )

    print(
        "\nAudit:"
    )

    print(
        AUDIT
    )


if __name__ == "__main__":
    main()
