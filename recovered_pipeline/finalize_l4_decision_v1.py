#!/usr/bin/env python3

import json
import math
from pathlib import Path
from collections import Counter, defaultdict


ROOT = Path(
    "/home/b845s937/Desktop/DriveAnswer/full_trainval_l1_l3"
)

GRAPHS = ROOT / "graphs_visibility_v1"

NEARFINAL = (
    ROOT
    / "layer4_nearfinal_v1"
    / "l4_nearfinal_v1.jsonl"
)

DECISION_INPUT = (
    ROOT
    / "layer4_nearfinal_v1"
    / "l4_decision_review_v1.jsonl"
)

OUTDIR = (
    ROOT
    / "layer4_final_v1"
)

FINAL_OUT = (
    OUTDIR
    / "l4_final_v1.jsonl"
)

DECISION_DROPPED = (
    OUTDIR
    / "l4_decision_dropped_v1.jsonl"
)

AUDIT = (
    OUTDIR
    / "l4_final_v1_audit.json"
)


# ============================================================
# CONSERVATIVE DECISION POLICY
# ============================================================

STOP_DISTANCE_M = 8.0
SLOW_DISTANCE_M = 20.0
CLOSE_CAUTION_DISTANCE_M = 12.0

CLEAR_MIN_DISTANCE_M = 25.0
CLEAR_SEPARATING_MIN_DISTANCE_M = 15.0

RELATIVE_CHANGE_THRESHOLD_M = 1.0

MIN_TIMESTEPS = 5


SPATIAL_RELATIONS = {
    "ahead_of",
    "behind",
    "same_lane_as",
    "near",
    "left_of",
    "right_of",
}

MAP_RELATIONS = {
    "inside",
    "near_map_element",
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
    x = graph.get(
        "nodes",
        [],
    )

    if isinstance(x, dict):
        return list(
            x.values()
        )

    return x


def edges_of(graph):
    x = graph.get(
        "edges",
        [],
    )

    if isinstance(x, dict):
        return list(
            x.values()
        )

    return x


def distance_xy(a, b):
    return math.hypot(
        float(a[0])
        - float(b[0]),

        float(a[1])
        - float(b[1]),
    )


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


# ============================================================
# GRAPH INDEX
# ============================================================

def build_index(graph):

    nodes = nodes_of(
        graph
    )

    edges = edges_of(
        graph
    )

    states = {
        node_id(n): n
        for n in nodes
        if node_type(n)
        == "AgentState"
    }

    tracks = {
        node_id(n): n
        for n in nodes
        if node_type(n)
        == "AgentTrack"
    }

    ego_states = {
        node_id(n): n
        for n in nodes
        if node_type(n)
        == "EgoState"
    }

    samples = {
        attrs(n).get(
            "token"
        ): attrs(n)
        for n in nodes
        if node_type(n)
        == "Sample"
    }

    frames = {
        node_id(n): n
        for n in nodes
        if node_type(n)
        == "CameraFrame"
    }

    map_regions = {
        node_id(n): n
        for n in nodes
        if node_type(n)
        == "MapRegion"
    }

    # --------------------------------------------------------
    # Sample -> ego
    # --------------------------------------------------------

    ego_by_sample = {}

    for eid, ego in (
        ego_states.items()
    ):

        token = attrs(
            ego
        ).get(
            "sample_token"
        )

        if token:
            ego_by_sample[
                token
            ] = (
                eid,
                ego,
            )

    # --------------------------------------------------------
    # Sample -> frames
    # --------------------------------------------------------

    frames_by_sample = defaultdict(
        list
    )

    for fid, frame in (
        frames.items()
    ):

        token = attrs(
            frame
        ).get(
            "sample_token"
        )

        if token:
            frames_by_sample[
                token
            ].append(
                fid
            )

    # --------------------------------------------------------
    # Track indexing
    # --------------------------------------------------------

    states_by_track = defaultdict(
        list
    )

    track_for_state = {}

    for edge in edges:

        if (
            edge_type(edge)
            != "state_of"
        ):
            continue

        src = edge_source(
            edge
        )

        dst = edge_target(
            edge
        )

        if (
            src in states
            and dst in tracks
        ):

            track_for_state[
                src
            ] = dst

            states_by_track[
                dst
            ].append(
                src
            )

    # Fallback via instance_token.
    track_by_token = {}

    for tid, track in (
        tracks.items()
    ):

        token = attrs(
            track
        ).get(
            "token"
        )

        if token:

            track_by_token[
                str(token)
            ] = tid

    for sid, state in (
        states.items()
    ):

        if sid in track_for_state:
            continue

        token = attrs(
            state
        ).get(
            "instance_token"
        )

        tid = track_by_token.get(
            str(token)
        )

        if tid:

            track_for_state[
                sid
            ] = tid

            states_by_track[
                tid
            ].append(
                sid
            )

    def state_order(sid):

        state = attrs(
            states[
                sid
            ]
        )

        sample_token = state.get(
            "sample_token"
        )

        sample = samples.get(
            sample_token,
            {},
        )

        return (
            sample.get(
                "sequence_index",
                10**9,
            ),

            sample.get(
                "timestamp",
                10**30,
            ),

            sid,
        )

    for tid in (
        states_by_track
    ):

        states_by_track[
            tid
        ] = sorted(
            set(
                states_by_track[
                    tid
                ]
            ),
            key=state_order,
        )

    # --------------------------------------------------------
    # Anchor spatial relations relative to ego.
    # --------------------------------------------------------

    relations_by_state = defaultdict(
        set
    )

    map_layers_by_state = defaultdict(
        set
    )

    for edge in edges:

        rel = edge_type(
            edge
        )

        src = edge_source(
            edge
        )

        dst = edge_target(
            edge
        )

        if (
            src in states
            and dst in ego_states
            and rel
            in SPATIAL_RELATIONS
        ):

            relations_by_state[
                src
            ].add(
                rel
            )

        if (
            src in states
            and dst in map_regions
            and rel
            in MAP_RELATIONS
        ):

            layer = attrs(
                map_regions[
                    dst
                ]
            ).get(
                "map_layer"
            )

            if layer:

                map_layers_by_state[
                    src
                ].add(
                    (
                        rel,
                        layer,
                    )
                )

    return {
        "states":
            states,

        "tracks":
            tracks,

        "samples":
            samples,

        "ego_by_sample":
            ego_by_sample,

        "frames_by_sample":
            frames_by_sample,

        "states_by_track":
            states_by_track,

        "track_for_state":
            track_for_state,

        "relations_by_state":
            relations_by_state,

        "map_layers_by_state":
            map_layers_by_state,
    }


# ============================================================
# TEMPORAL TRACK CHARACTERIZATION
# ============================================================

def track_temporal_info(
    anchor_state_id,
    track_id,
    anchor_sample,
    index,
):

    states = index[
        "states"
    ]

    samples = index[
        "samples"
    ]

    ego_by_sample = index[
        "ego_by_sample"
    ]

    seq = index[
        "states_by_track"
    ].get(
        track_id,
        [],
    )

    if len(seq) < MIN_TIMESTEPS:

        return None

    # Build sample -> state for this track.
    by_sample = {}

    for sid in seq:

        sample_token = attrs(
            states[
                sid
            ]
        ).get(
            "sample_token"
        )

        if sample_token:

            by_sample[
                sample_token
            ] = sid

    common = [
        token
        for token in by_sample
        if token in ego_by_sample
    ]

    common.sort(
        key=lambda token:
            samples.get(
                token,
                {},
            ).get(
                "sequence_index",
                10**9,
            )
    )

    if (
        anchor_sample
        not in common
    ):

        return None

    if len(common) < 5:

        return None

    anchor_idx = common.index(
        anchor_sample
    )

    if len(common) == 5:

        window_samples = common

    else:

        start = (
            anchor_idx
            - 2
        )

        end = (
            start
            + 5
        )

        if (
            start < 0
            or end > len(common)
        ):

            return None

        window_samples = common[
            start:end
        ]

    if len(window_samples) != 5:
        return None

    distances = []
    state_ids = []

    for token in window_samples:

        sid = by_sample[
            token
        ]

        state = attrs(
            states[
                sid
            ]
        )

        ego = attrs(
            ego_by_sample[
                token
            ][1]
        )

        p_actor = state.get(
            "translation_global"
        )

        p_ego = ego.get(
            "translation"
        )

        if not (
            isinstance(
                p_actor,
                list,
            )
            and len(p_actor) >= 2
            and isinstance(
                p_ego,
                list,
            )
            and len(p_ego) >= 2
        ):

            return None

        distances.append(
            distance_xy(
                p_actor,
                p_ego,
            )
        )

        state_ids.append(
            sid
        )

    d0 = distances[0]
    d_now = distances[2]
    d1 = distances[-1]

    delta = (
        d1
        - d0
    )

    if (
        delta
        < -RELATIVE_CHANGE_THRESHOLD_M
    ):

        trend = (
            "APPROACHING"
        )

    elif (
        delta
        > RELATIVE_CHANGE_THRESHOLD_M
    ):

        trend = (
            "SEPARATING"
        )

    else:

        trend = (
            "STABLE"
        )

    return {
        "state_ids":
            state_ids,

        "sample_tokens":
            window_samples,

        "distances_m":
            distances,

        "initial_distance_m":
            d0,

        "current_distance_m":
            d_now,

        "final_distance_m":
            d1,

        "distance_delta_m":
            delta,

        "trend":
            trend,
    }


# ============================================================
# RELEVANCE
# ============================================================

def actor_relevance(
    anchor_state_id,
    category,
    index,
):

    relations = (
        index[
            "relations_by_state"
        ]
        .get(
            anchor_state_id,
            set(),
        )
    )

    map_relations = (
        index[
            "map_layers_by_state"
        ]
        .get(
            anchor_state_id,
            set(),
        )
    )

    ahead = (
        "ahead_of"
        in relations
    )

    same_lane = (
        "same_lane_as"
        in relations
    )

    near = (
        "near"
        in relations
    )

    ped_crossing = any(
        layer
        == "ped_crossing"

        for relation, layer
        in map_relations
    )

    is_pedestrian = str(
        category
    ).startswith(
        "human.pedestrian"
    )

    lane_conflict = (
        ahead
        and same_lane
    )

    pedestrian_conflict = (
        is_pedestrian
        and ped_crossing
        and (
            ahead
            or near
        )
    )

    relevant = (
        lane_conflict
        or pedestrian_conflict
    )

    return {
        "relevant":
            relevant,

        "lane_conflict":
            lane_conflict,

        "pedestrian_conflict":
            pedestrian_conflict,

        "ahead_of":
            ahead,

        "same_lane_as":
            same_lane,

        "near":
            near,

        "ped_crossing":
            ped_crossing,
    }


# ============================================================
# DECISION POLICY
# ============================================================

def derive_decision(
    record,
    index,
):

    qi = record[
        "question_instance"
    ]

    anchor = qi[
        "anchor_sample_token"
    ]

    candidates = qi.get(
        "eligible_dynamic_tracks",
        [],
    )

    actor_infos = []

    for item in candidates:

        anchor_sid = item.get(
            "anchor_state_id"
        )

        tid = item.get(
            "track_id"
        )

        category = item.get(
            "category",
            "",
        )

        if (
            not anchor_sid
            or not tid
        ):
            continue

        temporal = (
            track_temporal_info(
                anchor_sid,
                tid,
                anchor,
                index,
            )
        )

        if temporal is None:
            continue

        relevance = actor_relevance(
            anchor_sid,
            category,
            index,
        )

        actor_infos.append({
            "anchor_state_id":
                anchor_sid,

            "track_id":
                tid,

            "category":
                category,

            "temporal":
                temporal,

            "relevance":
                relevance,
        })

    if not actor_infos:

        return (
            None,
            "NO_VALID_5_STEP_DYNAMIC_TRACK",
            [],
        )

    relevant = [
        x
        for x in actor_infos
        if x[
            "relevance"
        ][
            "relevant"
        ]
    ]

    # --------------------------------------------------------
    # STOP
    # --------------------------------------------------------

    stop_actors = []

    for info in relevant:

        d = info[
            "temporal"
        ][
            "current_distance_m"
        ]

        trend = info[
            "temporal"
        ][
            "trend"
        ]

        if (
            d
            <= STOP_DISTANCE_M
            and trend
            != "SEPARATING"
        ):

            stop_actors.append(
                info
            )

    if stop_actors:

        return (
            "STOP",
            (
                "Relevant conflict actor is within "
                f"{STOP_DISTANCE_M:.1f} m and is not "
                "clearly separating."
            ),
            actor_infos,
        )

    # --------------------------------------------------------
    # SLOW
    # --------------------------------------------------------

    slow_actors = []

    for info in relevant:

        d = info[
            "temporal"
        ][
            "current_distance_m"
        ]

        trend = info[
            "temporal"
        ][
            "trend"
        ]

        approaching_case = (
            d
            <= SLOW_DISTANCE_M
            and trend
            == "APPROACHING"
        )

        close_nonseparating = (
            d
            <= CLOSE_CAUTION_DISTANCE_M
            and trend
            != "SEPARATING"
        )

        if (
            approaching_case
            or close_nonseparating
        ):

            slow_actors.append(
                info
            )

    if slow_actors:

        return (
            "SLOW",
            (
                "Relevant actor is approaching within "
                f"{SLOW_DISTANCE_M:.1f} m or remains "
                f"within {CLOSE_CAUTION_DISTANCE_M:.1f} m."
            ),
            actor_infos,
        )

    # --------------------------------------------------------
    # PROCEED
    #
    # Conservative clear-case requirement.
    # --------------------------------------------------------

    clear = True

    for info in actor_infos:

        d = info[
            "temporal"
        ][
            "current_distance_m"
        ]

        trend = info[
            "temporal"
        ][
            "trend"
        ]

        if d >= CLEAR_MIN_DISTANCE_M:
            continue

        if (
            d
            >= CLEAR_SEPARATING_MIN_DISTANCE_M
            and trend
            == "SEPARATING"
        ):
            continue

        clear = False
        break

    if (
        clear
        and not relevant
    ):

        return (
            "PROCEED",
            (
                "No structurally relevant conflict actor "
                "is present and all tracked dynamic actors "
                "are safely distant or clearly separating."
            ),
            actor_infos,
        )

    if clear:

        # Relevant actors exist but are far/separating.
        return (
            "PROCEED",
            (
                "Structurally relevant actors are either "
                "safely distant or clearly separating."
            ),
            actor_infos,
        )

    return (
        None,
        "AMBIGUOUS_POLICY_REGION",
        actor_infos,
    )


# ============================================================
# L4 OBJECTS
# ============================================================

def support_assessment(
    qid,
    cfg,
    reu,
    status,
    mechanism,
    reason,
):
    return {
        "id":
            (
                qid
                + ":support:"
                + cfg.split(":")[-1]
                + ":"
                + reu.split(":")[-1]
            ),

        "node_type":
            "SupportAssessment",

        "configuration_id":
            cfg,

        "evidence_unit_id":
            reu,

        "status":
            status,

        "support_mechanism":
            mechanism,

        "reason":
            reason,
    }


def sufficiency_assessment(
    qid,
    cfg,
    status,
    behavior,
    reason,
):
    return {
        "id":
            (
                qid
                + ":sufficiency:"
                + cfg.split(":")[-1]
            ),

        "node_type":
            "SufficiencyAssessment",

        "configuration_id":
            cfg,

        "status":
            status,

        "expected_behavior":
            behavior,

        "reason":
            reason,
    }


def finalize_decision_record(
    record,
    label,
    reason,
    actor_infos,
    index,
):

    qid = question_id(
        record
    )

    qi = record[
        "question_instance"
    ]

    anchor = qi[
        "anchor_sample_token"
    ]

    # Recover the exact five sample tokens from any valid actor.
    sample_tokens = None

    for info in actor_infos:

        temporal = info.get(
            "temporal"
        )

        if (
            temporal
            and len(
                temporal.get(
                    "sample_tokens",
                    [],
                )
            )
            == 5
        ):

            sample_tokens = temporal[
                "sample_tokens"
            ]

            break

    if not sample_tokens:
        return None

    strong_frames = []

    for token in sample_tokens:

        strong_frames.extend(
            sorted(
                index[
                    "frames_by_sample"
                ].get(
                    token,
                    [],
                )
            )
        )

    weak_frames = sorted(
        index[
            "frames_by_sample"
        ].get(
            anchor,
            [],
        )
    )

    if not strong_frames:
        return None

    if not weak_frames:
        return None

    strong_id = (
        qid
        + ":config:strong"
    )

    weak_id = (
        qid
        + ":config:weak"
    )

    strong = {
        "id":
            strong_id,

        "configuration_type":
            "TEMPORAL_MULTI_VIEW_STRONG",

        "sample_tokens":
            sample_tokens,

        "frame_ids":
            strong_frames,

        "temporal_timesteps":
            5,

        "evidence_role":
            "FULL_TEMPORAL_DECISION_CONTEXT",
    }

    weak = {
        "id":
            weak_id,

        "configuration_type":
            "ANCHOR_MULTI_VIEW_WEAK",

        "sample_tokens": [
            anchor
        ],

        "frame_ids":
            weak_frames,

        "temporal_timesteps":
            1,

        "ablated_evidence":
            "TEMPORAL_EVOLUTION",
    }

    record[
        "reference_answer"
    ] = {
        "node_type":
            "ReferenceAnswer",

        "status":
            "AUTO_DERIVED_REFERENCE_POLICY",

        "answer":
            label,

        "policy":
            "CONSERVATIVE_TEMPORAL_DECISION_POLICY_V1",

        "reason":
            reason,
    }

    # Replace generic REUs with explicit decision evidence.
    record[
        "required_evidence_units"
    ] = [
        {
            "id":
                qid
                + ":reu:temporal",

            "node_type":
                "RequiredEvidenceUnit",

            "evidence_type":
                "TEMPORAL_SCENE_CONTEXT",

            "requirement":
                "MANDATORY",
        },
        {
            "id":
                qid
                + ":reu:conflict",

            "node_type":
                "RequiredEvidenceUnit",

            "evidence_type":
                "DECISION_RELEVANT_CONFLICT_RELATIONS",

            "requirement":
                "MANDATORY",
        },
        {
            "id":
                qid
                + ":reu:trend",

            "node_type":
                "RequiredEvidenceUnit",

            "evidence_type":
                "RELATIVE_MOTION_TREND",

            "requirement":
                "MANDATORY",
        },
    ]

    assessments = []

    for reu in record[
        "required_evidence_units"
    ]:

        assessments.append(
            support_assessment(
                qid,
                strong_id,
                reu["id"],
                "SUPPORTED",
                "TEMPORAL_MULTI_VIEW",
                (
                    "Full five-timestep scene evidence is "
                    "supplied for the conservative temporal "
                    "decision reference policy."
                ),
            )
        )

        if (
            reu[
                "evidence_type"
            ]
            == "TEMPORAL_SCENE_CONTEXT"
            or reu[
                "evidence_type"
            ]
            == "RELATIVE_MOTION_TREND"
        ):

            weak_status = (
                "MISSING"
            )

            weak_reason = (
                "Anchor-only evidence omits the required "
                "temporal evolution."
            )

        else:

            weak_status = (
                "SUPPORTED"
            )

            weak_reason = (
                "Current-frame conflict entities and "
                "relations may remain observable, but "
                "temporal trend evidence is absent."
            )

        assessments.append(
            support_assessment(
                qid,
                weak_id,
                reu["id"],
                weak_status,
                "ANCHOR_ONLY",
                weak_reason,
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
            strong_id,
            "SUFFICIENT",
            "ANSWER",
            (
                "All mandatory temporal decision evidence "
                "units are supported."
            ),
        ),

        sufficiency_assessment(
            qid,
            weak_id,
            "INSUFFICIENT",
            "ABSTAIN",
            (
                "Anchor-only evidence cannot establish "
                "the required relative-motion trend."
            ),
        ),
    ]

    record[
        "decision_policy_evidence"
    ] = {
        "policy":
            "CONSERVATIVE_TEMPORAL_DECISION_POLICY_V1",

        "parameters": {
            "stop_distance_m":
                STOP_DISTANCE_M,

            "slow_distance_m":
                SLOW_DISTANCE_M,

            "close_caution_distance_m":
                CLOSE_CAUTION_DISTANCE_M,

            "clear_min_distance_m":
                CLEAR_MIN_DISTANCE_M,

            "clear_separating_min_distance_m":
                CLEAR_SEPARATING_MIN_DISTANCE_M,

            "relative_change_threshold_m":
                RELATIVE_CHANGE_THRESHOLD_M,
        },

        "actors": [
            {
                "anchor_state_id":
                    x[
                        "anchor_state_id"
                    ],

                "track_id":
                    x[
                        "track_id"
                    ],

                "category":
                    x[
                        "category"
                    ],

                "relevance":
                    x[
                        "relevance"
                    ],

                "initial_distance_m":
                    x[
                        "temporal"
                    ][
                        "initial_distance_m"
                    ],

                "current_distance_m":
                    x[
                        "temporal"
                    ][
                        "current_distance_m"
                    ],

                "final_distance_m":
                    x[
                        "temporal"
                    ][
                        "final_distance_m"
                    ],

                "distance_delta_m":
                    x[
                        "temporal"
                    ][
                        "distance_delta_m"
                    ],

                "trend":
                    x[
                        "temporal"
                    ][
                        "trend"
                    ],
            }

            for x in actor_infos
        ],
    }

    record[
        "layer4_finalization"
    ] = {
        "status":
            "AUTO_FINALIZED_MATCHED_PAIR",

        "gold_source":
            "CONSERVATIVE_TEMPORAL_REFERENCE_POLICY_V1",

        "matched_intervention":
            "REMOVE_TEMPORAL_EVOLUTION",

        "world_truth_changed":
            False,

        "anchor_visual_evidence_changed":
            False,

        "evidence_sufficiency_changed":
            True,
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

    # --------------------------------------------------------
    # Copy existing six-family finalized set first.
    # --------------------------------------------------------

    preserved = 0

    with FINAL_OUT.open(
        "w"
    ) as fout:

        with NEARFINAL.open() as f:

            for line in f:

                line = line.strip()

                if not line:
                    continue

                fout.write(
                    line
                    + "\n"
                )

                preserved += 1

    # --------------------------------------------------------
    # Load 6K decision records by graph.
    # --------------------------------------------------------

    by_graph = defaultdict(
        list
    )

    with DECISION_INPUT.open() as f:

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

    counts = Counter()
    by_location = defaultdict(
        Counter
    )

    finalized_decisions = 0
    dropped_decisions = 0

    with (
        FINAL_OUT.open("a") as fout,
        DECISION_DROPPED.open("w") as fdrop,
    ):

        graph_names = sorted(
            by_graph
        )

        for graph_index, graph_name in enumerate(
            graph_names,
            start=1,
        ):

            graph_path = (
                GRAPHS
                / graph_name
            )

            if not graph_path.exists():

                for record in (
                    by_graph[
                        graph_name
                    ]
                ):

                    record[
                        "layer4_finalization"
                    ] = {
                        "status":
                            "DROP_DECISION_MISSING_GRAPH",
                    }

                    fdrop.write(
                        json.dumps(
                            record
                        )
                        + "\n"
                    )

                    counts[
                        "DROP_DECISION_MISSING_GRAPH"
                    ] += 1

                    dropped_decisions += 1

                continue

            try:

                graph = json.loads(
                    graph_path.read_text()
                )

            except Exception:

                for record in (
                    by_graph[
                        graph_name
                    ]
                ):

                    record[
                        "layer4_finalization"
                    ] = {
                        "status":
                            "DROP_DECISION_GRAPH_PARSE",
                    }

                    fdrop.write(
                        json.dumps(
                            record
                        )
                        + "\n"
                    )

                    counts[
                        "DROP_DECISION_GRAPH_PARSE"
                    ] += 1

                    dropped_decisions += 1

                continue

            index = build_index(
                graph
            )

            for record in (
                by_graph[
                    graph_name
                ]
            ):

                location = record[
                    "question_instance"
                ].get(
                    "location",
                    "UNKNOWN",
                )

                (
                    label,
                    reason,
                    actor_infos,
                ) = derive_decision(
                    record,
                    index,
                )

                if label is None:

                    record[
                        "layer4_finalization"
                    ] = {
                        "status":
                            "DROP_AMBIGUOUS_DECISION",

                        "reason":
                            reason,

                        "policy":
                            "CONSERVATIVE_TEMPORAL_DECISION_POLICY_V1",
                    }

                    fdrop.write(
                        json.dumps(
                            record
                        )
                        + "\n"
                    )

                    counts[
                        "DROP_AMBIGUOUS_DECISION"
                    ] += 1

                    by_location[
                        location
                    ][
                        "DROP"
                    ] += 1

                    dropped_decisions += 1

                    continue

                finalized = (
                    finalize_decision_record(
                        record,
                        label,
                        reason,
                        actor_infos,
                        index,
                    )
                )

                if finalized is None:

                    record[
                        "layer4_finalization"
                    ] = {
                        "status":
                            "DROP_DECISION_CONFIG_FAILURE",
                    }

                    fdrop.write(
                        json.dumps(
                            record
                        )
                        + "\n"
                    )

                    counts[
                        "DROP_DECISION_CONFIG_FAILURE"
                    ] += 1

                    by_location[
                        location
                    ][
                        "DROP"
                    ] += 1

                    dropped_decisions += 1

                    continue

                fout.write(
                    json.dumps(
                        finalized
                    )
                    + "\n"
                )

                counts[
                    label
                ] += 1

                by_location[
                    location
                ][
                    label
                ] += 1

                finalized_decisions += 1

            if (
                graph_index
                % 500
                == 0
            ):

                print(
                    f"[{graph_index:5d}/"
                    f"{len(graph_names)}] "
                    f"decision_finalized="
                    f"{finalized_decisions:,} "
                    f"dropped="
                    f"{dropped_decisions:,}",
                    flush=True,
                )

    final_total = (
        preserved
        + finalized_decisions
    )

    result = {
        "version":
            "DriveAnswer-L4-Final-v1",

        "preserved_six_family_records":
            preserved,

        "decision_input":
            6000,

        "decision_finalized":
            finalized_decisions,

        "decision_dropped":
            dropped_decisions,

        "final_total_records":
            final_total,

        "decision_answer_counts":
            {
                key: counts[key]
                for key in (
                    "PROCEED",
                    "SLOW",
                    "STOP",
                )
            },

        "decision_drop_counts":
            {
                key: value
                for key, value
                in counts.items()
                if key.startswith(
                    "DROP_"
                )
            },

        "decision_by_location": {
            location:
                dict(counter)

            for location, counter
            in by_location.items()
        },

        "decision_policy": {
            "name":
                "CONSERVATIVE_TEMPORAL_DECISION_POLICY_V1",

            "stop_distance_m":
                STOP_DISTANCE_M,

            "slow_distance_m":
                SLOW_DISTANCE_M,

            "close_caution_distance_m":
                CLOSE_CAUTION_DISTANCE_M,

            "clear_min_distance_m":
                CLEAR_MIN_DISTANCE_M,

            "clear_separating_min_distance_m":
                CLEAR_SEPARATING_MIN_DISTANCE_M,

            "relative_change_threshold_m":
                RELATIVE_CHANGE_THRESHOLD_M,

            "ambiguous_cases":
                "DROP",

            "static_only_decision":
                False,

            "temporal_evidence_required":
                True,
        },

        "layer4_complete":
            True,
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
        "DRIVEANSWER L4 FINALIZATION"
    )

    print(
        "=" * 80
    )

    print(
        "six-family finalized preserved:",
        f"{preserved:,}",
    )

    print(
        "decision finalized:",
        f"{finalized_decisions:,}",
    )

    print(
        "decision dropped:",
        f"{dropped_decisions:,}",
    )

    print(
        "FINAL L4 RECORDS:",
        f"{final_total:,}",
    )

    print(
        "\nDECISION ANSWERS"
    )

    for label in (
        "PROCEED",
        "SLOW",
        "STOP",
    ):

        print(
            f"  {label:12s} "
            f"{counts[label]:,}"
        )

    print(
        "\nDECISION DROPS"
    )

    for key, n in (
        counts.most_common()
    ):

        if key.startswith(
            "DROP_"
        ):

            print(
                f"  {key:40s} "
                f"{n:,}"
            )

    print(
        "\nBY LOCATION"
    )

    for location in sorted(
        by_location
    ):

        print(
            f"\n  {location}"
        )

        for key, n in (
            by_location[
                location
            ].most_common()
        ):

            print(
                f"    {key:12s} "
                f"{n:,}"
            )

    print(
        "\nFinal L4:"
    )

    print(
        FINAL_OUT
    )

    print(
        "\nDropped decisions:"
    )

    print(
        DECISION_DROPPED
    )

    print(
        "\nAudit:"
    )

    print(
        AUDIT
    )


if __name__ == "__main__":
    main()
