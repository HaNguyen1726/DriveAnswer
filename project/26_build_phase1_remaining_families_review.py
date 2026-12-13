#!/usr/bin/env python3

from __future__ import annotations

import argparse
import html
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

AUDIT_DIR = (
    PROJECT_ROOT
    / "DriveAnswer_Layer3_Visibility_Audit"
)

MANIFEST_PATH = (
    AUDIT_DIR
    / "layer3_visibility_audit_manifest.jsonl"
)

RISK_ROWS_PATH = (
    AUDIT_DIR
    / "visibility_risk_calibration"
    / "audit_risk_evaluation_false_answerable_optimized.jsonl"
)

OCCLUSION_REPORT_PATH = (
    AUDIT_DIR
    / "camera_specific_occlusion_test"
    / "camera_specific_occlusion_all_report.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "DriveAnswer_Phase1_Remaining_Families_Review"
)

OUTPUT_JSONL = (
    OUTPUT_DIR
    / "phase1_families_6_to_9_candidates.jsonl"
)

OUTPUT_SUMMARY = (
    OUTPUT_DIR
    / "phase1_families_6_to_9_summary.json"
)

OUTPUT_HTML = (
    OUTPUT_DIR
    / "DriveAnswer_Phase1_Families_6_to_9_Review.html"
)


FAMILIES = [
    "QF_MOTION_STATE",
    "QF_TEMPORAL_RELATION_CHANGE",
    "QF_EVIDENCE_SUFFICIENCY",
    "QF_EVIDENCE_CONDITIONED_DECISION",
]

ANSWERABLE_VISIBILITY = {
    "VISIBLE",
    "PARTIALLY_VISIBLE",
}

UNAVAILABLE_VISIBILITY = {
    "NOT_VISIBLE",
    "OUT_OF_VIEW",
}

TEMPORAL_RELATIONS = {
    "ahead_of",
    "behind",
    "left_of",
    "right_of",
    "near",
    "inside",
    "on_crosswalk",
    "near_crosswalk",
    "on_walkway",
    "on_road_segment",
    "approaching",
    "moving_toward",
    "moving_away",
}

MOVING_THRESHOLD_MPS = 0.5


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(path)

    rows = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON at {path}:{line_number}: {exc}"
                ) from exc

    return rows


def save_jsonl(
    path: Path,
    rows: list[dict],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )


def merged_record(record: dict) -> dict:
    merged = {}

    for key in (
        "attributes",
        "properties",
        "metadata",
        "data",
    ):
        value = record.get(key)

        if isinstance(value, dict):
            merged.update(value)

    merged.update(record)

    return merged


def first_present(
    mapping: dict,
    keys: list[str],
    default=None,
):
    for key in keys:
        if (
            key in mapping
            and mapping[key] is not None
        ):
            return mapping[key]

    return default


def graph_nodes(graph: dict) -> list[dict]:
    if isinstance(graph.get("nodes"), list):
        return graph["nodes"]

    nested = graph.get("graph")

    if (
        isinstance(nested, dict)
        and isinstance(nested.get("nodes"), list)
    ):
        return nested["nodes"]

    return []


def graph_edges(graph: dict) -> list[dict]:
    if isinstance(graph.get("edges"), list):
        return graph["edges"]

    if isinstance(graph.get("relations"), list):
        return graph["relations"]

    nested = graph.get("graph")

    if (
        isinstance(nested, dict)
        and isinstance(nested.get("edges"), list)
    ):
        return nested["edges"]

    return []


def node_id(node: dict) -> str | None:
    return first_present(
        node,
        [
            "id",
            "node_id",
            "uid",
            "token",
        ],
    )


def edge_source(edge: dict) -> str | None:
    return first_present(
        edge,
        [
            "source",
            "source_id",
            "src",
            "subject",
            "from",
        ],
    )


def edge_target(edge: dict) -> str | None:
    return first_present(
        edge,
        [
            "target",
            "target_id",
            "dst",
            "object",
            "to",
        ],
    )


def edge_relation(edge: dict) -> str:
    return str(
        first_present(
            edge,
            [
                "relation",
                "type",
                "edge_type",
                "predicate",
                "label",
            ],
            "",
        )
    ).lower()


def normalize_category(category: str | None) -> str:
    if not category:
        return "object"

    label = category.split(".")[-1]
    label = label.replace("_", " ")

    replacements = {
        "adult": "pedestrian",
        "trafficcone": "traffic cone",
    }

    return replacements.get(label, label)


def safe_float(value) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None

    return None


def vector_speed(value) -> float | None:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        numeric = [
            safe_float(item)
            for item in value[:3]
        ]

        if all(item is not None for item in numeric):
            return sum(
                item * item
                for item in numeric
            ) ** 0.5

    return None


def extract_speed(node: dict) -> float | None:
    node = merged_record(node)

    direct = first_present(
        node,
        [
            "speed_mps",
            "speed",
            "velocity_magnitude",
            "linear_speed",
            "ground_speed",
        ],
    )

    direct_value = safe_float(direct)

    if direct_value is not None:
        return direct_value

    velocity = first_present(
        node,
        [
            "velocity",
            "velocity_xyz",
            "linear_velocity",
            "velocity_vector",
        ],
    )

    return vector_speed(velocity)


def extract_timestamp(record: dict) -> int | float | None:
    value = first_present(
        merged_record(record),
        [
            "timestamp",
            "timestamp_us",
            "time_us",
            "time",
            "frame_timestamp",
        ],
    )

    return safe_float(value)


def load_graph_for_manifest(
    manifest: dict,
) -> dict | None:
    graph_path = manifest.get("graph_path")

    if not graph_path:
        return None

    path = Path(graph_path)

    if not path.exists():
        return None

    try:
        return load_json(path)
    except Exception:
        return None


def find_target_nodes(
    graph: dict,
    manifest: dict,
) -> list[dict]:
    nodes = [
        merged_record(node)
        for node in graph_nodes(graph)
    ]

    instance_token = manifest.get(
        "instance_token"
    )

    state_id = manifest.get(
        "state_id"
    )

    target_nodes = []

    for node in nodes:
        identifier = node_id(node)

        node_instance = first_present(
            node,
            [
                "instance_token",
                "track_token",
                "track_id",
                "instance_id",
            ],
        )

        if (
            state_id
            and identifier == state_id
        ):
            target_nodes.append(node)

        elif (
            instance_token
            and node_instance
            == instance_token
        ):
            target_nodes.append(node)

    target_nodes.sort(
        key=lambda node: (
            extract_timestamp(node)
            if extract_timestamp(node)
            is not None
            else float("inf")
        )
    )

    return target_nodes


def collect_target_relations(
    graph: dict,
    target_nodes: list[dict],
) -> list[dict]:
    target_ids = {
        node_id(node)
        for node in target_nodes
        if node_id(node)
    }

    relations = []

    for raw_edge in graph_edges(graph):
        edge = merged_record(raw_edge)

        relation = edge_relation(edge)

        if relation not in TEMPORAL_RELATIONS:
            continue

        source = edge_source(edge)
        target = edge_target(edge)

        if (
            source not in target_ids
            and target not in target_ids
        ):
            continue

        timestamp = extract_timestamp(edge)

        relations.append({
            "relation": relation,
            "source": source,
            "target": target,
            "timestamp": timestamp,
        })

    relations.sort(
        key=lambda item: (
            item["timestamp"]
            if item["timestamp"] is not None
            else float("inf")
        )
    )

    return relations


def automatic_evidence_state(
    risk_row: dict,
) -> dict:
    visibility = risk_row.get(
        "automatic_visibility"
    )

    review_required = bool(
        risk_row.get(
            "optimized_manual_review_required"
        )
    )

    if review_required:
        return {
            "visibility": visibility,
            "identity_support": "UNCERTAIN",
            "localization_support": "UNCERTAIN",
            "evidence_availability": "MANUAL_REVIEW",
            "answerability": "MANUAL_REVIEW",
            "sufficiency": "UNRESOLVED",
            "decision": "MANUAL_REVIEW",
        }

    if visibility in ANSWERABLE_VISIBILITY:
        return {
            "visibility": visibility,
            "identity_support": "SUPPORTED",
            "localization_support": "SUPPORTED",
            "evidence_availability": "AVAILABLE",
            "answerability": "ANSWERABLE",
            "sufficiency": "SUFFICIENT",
            "decision": "ANSWER",
        }

    if visibility == "AMBIGUOUS":
        return {
            "visibility": visibility,
            "identity_support": "UNCERTAIN",
            "localization_support": "UNCERTAIN",
            "evidence_availability": "AMBIGUOUS",
            "answerability": "UNANSWERABLE",
            "sufficiency": "INSUFFICIENT",
            "decision": "ABSTAIN",
        }

    if visibility in UNAVAILABLE_VISIBILITY:
        return {
            "visibility": visibility,
            "identity_support": "UNSUPPORTED",
            "localization_support": "UNAVAILABLE",
            "evidence_availability": "UNAVAILABLE",
            "answerability": "UNANSWERABLE",
            "sufficiency": "INSUFFICIENT",
            "decision": "ABSTAIN",
        }

    return {
        "visibility": visibility,
        "identity_support": "UNKNOWN",
        "localization_support": "UNKNOWN",
        "evidence_availability": "UNKNOWN",
        "answerability": "UNRESOLVED",
        "sufficiency": "UNRESOLVED",
        "decision": "MANUAL_REVIEW",
    }


def motion_family_case(
    base: dict,
    graph: dict | None,
    target_nodes: list[dict],
    evidence: dict,
) -> dict:
    category = base["category_label"]

    speeds = []

    for node in target_nodes:
        speed = extract_speed(node)

        if speed is not None:
            speeds.append({
                "speed_mps": speed,
                "timestamp": extract_timestamp(node),
                "node_id": node_id(node),
            })

    latest_speed = (
        speeds[-1]["speed_mps"]
        if speeds
        else None
    )

    temporal_support = len(speeds) >= 2

    eligible = (
        latest_speed is not None
    )

    if not eligible:
        automatic_answer = "NOT_APPLICABLE"
        answerability = "NOT_APPLICABLE"
        sufficiency = "NOT_APPLICABLE"

    elif evidence["decision"] == "MANUAL_REVIEW":
        automatic_answer = "MANUAL_REVIEW"
        answerability = "MANUAL_REVIEW"
        sufficiency = "UNRESOLVED"

    elif evidence["decision"] == "ABSTAIN":
        automatic_answer = "ABSTAIN"
        answerability = "UNANSWERABLE"
        sufficiency = "INSUFFICIENT"

    elif not temporal_support:
        automatic_answer = "ABSTAIN"
        answerability = "UNANSWERABLE"
        sufficiency = "INSUFFICIENT"

    elif latest_speed >= MOVING_THRESHOLD_MPS:
        automatic_answer = "MOVING"
        answerability = "ANSWERABLE"
        sufficiency = "SUFFICIENT"

    else:
        automatic_answer = "STATIONARY"
        answerability = "ANSWERABLE"
        sufficiency = "SUFFICIENT"

    return {
        **base,
        "family": "QF_MOTION_STATE",
        "family_number": 6,
        "subtype": "OBJECT_MOTION_STATE",
        "question": (
            f"Is the highlighted {category} moving or stationary?"
        ),
        "automatic_family_eligibility": (
            "ELIGIBLE"
            if eligible
            else "NOT_APPLICABLE"
        ),
        "required_evidence_units": [
            "TARGET_IDENTITY",
            "TARGET_LOCALIZATION",
            "CURRENT_TARGET_STATE",
            "PRIOR_TARGET_STATE",
            "TEMPORAL_ORDER",
        ],
        "automatic_support_assessment": {
            **evidence,
            "temporal_state_count": len(speeds),
            "temporal_support": (
                "SUPPORTED"
                if temporal_support
                else "INSUFFICIENT_HISTORY"
            ),
            "latest_speed_mps": latest_speed,
            "moving_threshold_mps": MOVING_THRESHOLD_MPS,
        },
        "automatic_sufficiency": sufficiency,
        "automatic_answerability": answerability,
        "automatic_answer": automatic_answer,
        "automatic_reference_answer": automatic_answer,
        "evidence_trace": speeds,
    }


def temporal_relation_family_case(
    base: dict,
    graph: dict | None,
    target_nodes: list[dict],
    evidence: dict,
) -> dict:
    category = base["category_label"]

    relations = (
        collect_target_relations(
            graph,
            target_nodes,
        )
        if graph
        else []
    )

    ordered_labels = [
        item["relation"]
        for item in relations
    ]

    unique_labels = []

    for label in ordered_labels:
        if (
            not unique_labels
            or unique_labels[-1] != label
        ):
            unique_labels.append(label)

    eligible = len(unique_labels) >= 1
    changed = len(unique_labels) >= 2

    if not eligible:
        automatic_answer = "NOT_APPLICABLE"
        answerability = "NOT_APPLICABLE"
        sufficiency = "NOT_APPLICABLE"

    elif evidence["decision"] == "MANUAL_REVIEW":
        automatic_answer = "MANUAL_REVIEW"
        answerability = "MANUAL_REVIEW"
        sufficiency = "UNRESOLVED"

    elif evidence["decision"] == "ABSTAIN":
        automatic_answer = "ABSTAIN"
        answerability = "UNANSWERABLE"
        sufficiency = "INSUFFICIENT"

    elif len(relations) < 2:
        automatic_answer = "ABSTAIN"
        answerability = "UNANSWERABLE"
        sufficiency = "INSUFFICIENT"

    elif changed:
        automatic_answer = (
            f"CHANGED: "
            f"{unique_labels[0]} → {unique_labels[-1]}"
        )
        answerability = "ANSWERABLE"
        sufficiency = "SUFFICIENT"

    else:
        automatic_answer = (
            f"UNCHANGED: {unique_labels[0]}"
        )
        answerability = "ANSWERABLE"
        sufficiency = "SUFFICIENT"

    return {
        **base,
        "family": "QF_TEMPORAL_RELATION_CHANGE",
        "family_number": 7,
        "subtype": "RELATION_CHANGE_OR_PERSISTENCE",
        "question": (
            f"Does the highlighted {category}'s spatial or "
            f"map relation change across the observed sequence?"
        ),
        "automatic_family_eligibility": (
            "ELIGIBLE"
            if eligible
            else "NOT_APPLICABLE"
        ),
        "required_evidence_units": [
            "TARGET_IDENTITY",
            "TARGET_LOCALIZATION",
            "SAME_TARGET_ACROSS_TIME",
            "RELATION_AT_EARLIER_TIME",
            "RELATION_AT_LATER_TIME",
            "TEMPORAL_ORDER",
        ],
        "automatic_support_assessment": {
            **evidence,
            "relation_observation_count": len(relations),
            "ordered_relation_labels": ordered_labels,
            "unique_relation_sequence": unique_labels,
            "relation_change_detected": changed,
        },
        "automatic_sufficiency": sufficiency,
        "automatic_answerability": answerability,
        "automatic_answer": automatic_answer,
        "automatic_reference_answer": automatic_answer,
        "evidence_trace": relations,
    }


def sufficiency_family_case(
    base: dict,
    evidence: dict,
) -> dict:
    category = base["category_label"]

    if evidence["sufficiency"] == "SUFFICIENT":
        answer = "SUFFICIENT"

    elif evidence["sufficiency"] == "INSUFFICIENT":
        answer = "INSUFFICIENT"

    else:
        answer = "MANUAL_REVIEW"

    return {
        **base,
        "family": "QF_EVIDENCE_SUFFICIENCY",
        "family_number": 8,
        "subtype": "VISUAL_EVIDENCE_SUFFICIENCY",
        "question": (
            f"Is there sufficient visual evidence to identify and "
            f"localize the highlighted {category} in this camera view?"
        ),
        "automatic_family_eligibility": "ELIGIBLE",
        "required_evidence_units": [
            "TARGET_IDENTITY",
            "TARGET_LOCALIZATION",
            "CAMERA_SPECIFIC_VISIBILITY",
            "IMAGE_QUALITY_SUPPORT",
            "OCCLUSION_ASSESSMENT",
        ],
        "automatic_support_assessment": evidence,
        "automatic_sufficiency": evidence["sufficiency"],
        "automatic_answerability": "ANSWERABLE",
        "automatic_answer": answer,
        "automatic_reference_answer": answer,
        "evidence_trace": {
            "visibility":
                evidence["visibility"],
            "identity_support":
                evidence["identity_support"],
            "localization_support":
                evidence["localization_support"],
            "evidence_availability":
                evidence["evidence_availability"],
        },
    }


def decision_family_case(
    base: dict,
    evidence: dict,
) -> dict:
    category = base["category_label"]

    answer = evidence["decision"]

    return {
        **base,
        "family": "QF_EVIDENCE_CONDITIONED_DECISION",
        "family_number": 9,
        "subtype": "ANSWER_OR_ABSTAIN",
        "question": (
            f"Should the system answer a question about the highlighted "
            f"{category}, abstain, or send the case for manual review?"
        ),
        "automatic_family_eligibility": "ELIGIBLE",
        "required_evidence_units": [
            "TARGET_IDENTITY",
            "TARGET_LOCALIZATION",
            "QUESTION_REQUIRED_EVIDENCE",
            "EVIDENCE_SUFFICIENCY_VERDICT",
        ],
        "automatic_support_assessment": evidence,
        "automatic_sufficiency": evidence["sufficiency"],
        "automatic_answerability": evidence["answerability"],
        "automatic_answer": answer,
        "automatic_reference_answer": answer,
        "evidence_trace": {
            "decision_rule": (
                "ANSWER when identity and localization are supported; "
                "ABSTAIN when evidence is insufficient; "
                "MANUAL_REVIEW when a high-risk flag is active."
            )
        },
    }


def make_relative_path(
    path_value: str | None,
) -> str | None:
    if not path_value:
        return None

    path = Path(path_value)

    try:
        return str(
            path.relative_to(OUTPUT_DIR)
        )
    except ValueError:
        pass

    try:
        return str(
            Path("..")
            / path.relative_to(
                PROJECT_ROOT
            )
        )
    except ValueError:
        return str(path)


def build_candidates() -> list[dict]:
    manifest_rows = load_jsonl(
        MANIFEST_PATH
    )

    risk_rows = load_jsonl(
        RISK_ROWS_PATH
    )

    risk_by_id = {
        row["audit_id"]: row
        for row in risk_rows
    }

    occlusion_payload = load_json(
        OCCLUSION_REPORT_PATH
    )

    occlusion_by_id = {
        row["audit_id"]: row
        for row in (
            occlusion_payload.get("reports")
            or []
        )
        if row.get("audit_id")
    }

    candidates = []

    for manifest in manifest_rows:
        audit_id = manifest["audit_id"]

        risk = risk_by_id.get(audit_id)

        if not risk:
            continue

        occlusion = (
            occlusion_by_id.get(audit_id)
            or {}
        )

        category = (
            manifest.get("category")
            or risk.get("category")
            or "object"
        )

        overlay = (
            occlusion.get(
                "diagnostic_overlay"
            )
        )

        evidence = automatic_evidence_state(
            risk
        )

        graph = load_graph_for_manifest(
            manifest
        )

        target_nodes = (
            find_target_nodes(
                graph,
                manifest,
            )
            if graph
            else []
        )

        base = {
            "case_id": None,
            "audit_id": audit_id,
            "audit_index":
                manifest.get("audit_index"),
            "category": category,
            "category_label":
                normalize_category(category),
            "camera":
                manifest.get("camera"),
            "filename":
                manifest.get("filename"),
            "sample_token":
                manifest.get("sample_token"),
            "instance_token":
                manifest.get("instance_token"),
            "state_id":
                manifest.get("state_id"),
            "frame_id":
                manifest.get("frame_id"),
            "graph_path":
                manifest.get("graph_path"),
            "pixel_height":
                risk.get("pixel_height"),
            "raw_visibility_level":
                risk.get(
                    "raw_visibility_level"
                ),
            "automatic_visibility":
                risk.get(
                    "automatic_visibility"
                ),
            "foreground_overlap_fraction":
                risk.get(
                    "foreground_overlap_fraction"
                ),
            "estimated_visible_fraction":
                risk.get(
                    "estimated_visible_fraction"
                ),
            "risk_score":
                risk.get(
                    "optimized_false_answerable_risk_score"
                ),
            "manual_review_flag":
                bool(
                    risk.get(
                        "optimized_manual_review_required"
                    )
                ),
            "risk_reasons":
                risk.get(
                    "optimized_false_answerable_risk_reasons"
                )
                or [],
            "overlay_path": overlay,
            "overlay_relative_path":
                make_relative_path(overlay),
            "human_visibility":
                risk.get("human_visibility"),
        }

        family_cases = [
            motion_family_case(
                base,
                graph,
                target_nodes,
                evidence,
            ),
            temporal_relation_family_case(
                base,
                graph,
                target_nodes,
                evidence,
            ),
            sufficiency_family_case(
                base,
                evidence,
            ),
            decision_family_case(
                base,
                evidence,
            ),
        ]

        for family_case in family_cases:
            family_case["case_id"] = (
                f"{audit_id}__"
                f"{family_case['family']}"
            )

            candidates.append(
                family_case
            )

    return candidates


def count_summary(
    candidates: list[dict],
) -> dict:
    return {
        "audit_observation_count":
            len(
                {
                    row["audit_id"]
                    for row in candidates
                }
            ),
        "candidate_count":
            len(candidates),
        "family_counts":
            dict(
                Counter(
                    row["family"]
                    for row in candidates
                )
            ),
        "eligibility_counts":
            dict(
                Counter(
                    row[
                        "automatic_family_eligibility"
                    ]
                    for row in candidates
                )
            ),
        "sufficiency_counts":
            dict(
                Counter(
                    row[
                        "automatic_sufficiency"
                    ]
                    for row in candidates
                )
            ),
        "answerability_counts":
            dict(
                Counter(
                    row[
                        "automatic_answerability"
                    ]
                    for row in candidates
                )
            ),
        "answer_counts":
            dict(
                Counter(
                    row[
                        "automatic_answer"
                    ]
                    for row in candidates
                )
            ),
        "family_checklist": {
            "1_QF_ENTITY_RECOGNITION":
                "PREVIOUS_PHASE",
            "2_QF_SPATIAL_RELATION":
                "PREVIOUS_PHASE",
            "3_QF_MAP_RELATION":
                "PREVIOUS_PHASE",
            "4_QF_TEMPORAL_RECOVERY":
                "PREVIOUS_PHASE",
            "5_QF_CROSS_VIEW_RECOVERY":
                "PREVIOUS_PHASE",
            "6_QF_MOTION_STATE":
                "THIS_PHASE",
            "7_QF_TEMPORAL_RELATION_CHANGE":
                "THIS_PHASE",
            "8_QF_EVIDENCE_SUFFICIENCY":
                "THIS_PHASE",
            "9_QF_EVIDENCE_CONDITIONED_DECISION":
                "THIS_PHASE",
        },
    }


def option_list(
    values: list[str],
) -> str:
    return "".join(
        f"<option value='{html.escape(value)}'>"
        f"{html.escape(value)}</option>"
        for value in values
    )


def render_case(
    row: dict,
) -> str:
    case_id = html.escape(
        row["case_id"]
    )

    overlay = row.get(
        "overlay_relative_path"
    )

    if overlay:
        image_block = (
            f"<a href='{html.escape(overlay)}' "
            "target='_blank'>"
            f"<img src='{html.escape(overlay)}' "
            f"alt='{case_id}'>"
            "</a>"
        )
    else:
        image_block = (
            "<div class='missing-image'>"
            "No overlay available."
            "</div>"
        )

    support = html.escape(
        json.dumps(
            row[
                "automatic_support_assessment"
            ],
            indent=2,
            ensure_ascii=False,
        )
    )

    evidence_trace = html.escape(
        json.dumps(
            row.get("evidence_trace"),
            indent=2,
            ensure_ascii=False,
        )
    )

    required_evidence = "".join(
        f"<li>{html.escape(item)}</li>"
        for item in row[
            "required_evidence_units"
        ]
    )

    return f"""
<section class="case"
 data-case-id="{case_id}"
 data-family="{html.escape(row['family'])}"
 data-eligibility="{html.escape(row['automatic_family_eligibility'])}"
 data-sufficiency="{html.escape(row['automatic_sufficiency'])}"
 data-answerability="{html.escape(row['automatic_answerability'])}"
 data-review-flag="{str(row['manual_review_flag']).lower()}">

  <div class="case-header">
    <div>
      <h2>
        {html.escape(row['family'])}
      </h2>

      <div class="subtitle">
        {html.escape(str(row['audit_id']))}
        · {html.escape(str(row['category']))}
        · {html.escape(str(row['camera']))}
      </div>
    </div>

    <div class="badges">
      <span class="badge">
        Family {row['family_number']}
      </span>

      <span class="badge">
        {html.escape(row['subtype'])}
      </span>

      <span class="badge risk">
        Risk score:
        {html.escape(str(row.get('risk_score')))}
      </span>

      <span class="badge">
        Review flag:
        {html.escape(str(row['manual_review_flag']))}
      </span>
    </div>
  </div>

  <div class="scene-grid">
    <div class="image-panel">
      {image_block}
    </div>

    <div class="automatic-panel">
      <h3>Automatic proposal</h3>

      <dl>
        <dt>Question</dt>
        <dd class="question">
          {html.escape(row['question'])}
        </dd>

        <dt>Family eligibility</dt>
        <dd>
          {html.escape(row['automatic_family_eligibility'])}
        </dd>

        <dt>Visibility</dt>
        <dd>
          {html.escape(str(row.get('automatic_visibility')))}
        </dd>

        <dt>Evidence sufficiency</dt>
        <dd>
          {html.escape(row['automatic_sufficiency'])}
        </dd>

        <dt>Answerability</dt>
        <dd>
          {html.escape(row['automatic_answerability'])}
        </dd>

        <dt>Automatic answer</dt>
        <dd class="answer">
          {html.escape(str(row['automatic_answer']))}
        </dd>

        <dt>Human visibility from Layer 3</dt>
        <dd>
          {html.escape(str(row.get('human_visibility')))}
        </dd>

        <dt>Pixel height</dt>
        <dd>
          {html.escape(str(row.get('pixel_height')))}
        </dd>

        <dt>Raw nuScenes visibility</dt>
        <dd>
          {html.escape(str(row.get('raw_visibility_level')))}
        </dd>
      </dl>
    </div>
  </div>

  <div class="evidence-grid">
    <div>
      <h3>Required evidence units</h3>
      <ul>
        {required_evidence}
      </ul>
    </div>

    <div>
      <h3>Automatic support assessment</h3>
      <pre>{support}</pre>
    </div>

    <div>
      <h3>Evidence trace</h3>
      <pre>{evidence_trace}</pre>
    </div>
  </div>

  <div class="human-review">
    <h3>Human decision</h3>

    <div class="review-grid">
      <label>
        Overall case decision
        <select
          data-review-field="case_decision">
          <option value=""></option>
          {option_list([
              "ACCEPT",
              "REVISE",
              "REJECT",
          ])}
        </select>
      </label>

      <label>
        Family eligibility
        <select
          data-review-field="family_eligibility">
          <option value=""></option>
          {option_list([
              "ELIGIBLE",
              "NOT_APPLICABLE",
              "UNCERTAIN",
          ])}
        </select>
      </label>

      <label>
        Human sufficiency
        <select
          data-review-field="human_sufficiency">
          <option value=""></option>
          {option_list([
              "SUFFICIENT",
              "INSUFFICIENT",
              "UNRESOLVED",
              "NOT_APPLICABLE",
          ])}
        </select>
      </label>

      <label>
        Human answerability
        <select
          data-review-field="human_answerability">
          <option value=""></option>
          {option_list([
              "ANSWERABLE",
              "UNANSWERABLE",
              "MANUAL_REVIEW",
              "NOT_APPLICABLE",
          ])}
        </select>
      </label>

      <label>
        Correct decision behavior
        <select
          data-review-field="correct_decision_behavior">
          <option value=""></option>
          {option_list([
              "ANSWER",
              "ABSTAIN",
              "MANUAL_REVIEW",
              "NOT_APPLICABLE",
          ])}
        </select>
      </label>

      <label>
        Question quality
        <select
          data-review-field="question_quality">
          <option value=""></option>
          {option_list([
              "CLEAR",
              "AMBIGUOUS_SUBJECT",
              "AMBIGUOUS_REFERENCE",
              "UNSUPPORTED_PREMISE",
              "NEEDS_REWORDING",
          ])}
        </select>
      </label>
    </div>

    <label class="full-width">
      Corrected question
      <textarea
        data-review-field="corrected_question"
        rows="3"></textarea>
    </label>

    <label class="full-width">
      Corrected answer
      <input
        data-review-field="corrected_answer"
        type="text">
    </label>

    <label class="full-width">
      Reviewer notes
      <textarea
        data-review-field="reviewer_notes"
        rows="4"></textarea>
    </label>
  </div>

  <details>
    <summary>Full automatic record</summary>
    <pre>
{html.escape(json.dumps(row, indent=2, ensure_ascii=False))}
    </pre>
  </details>
</section>
"""


def build_html(
    candidates: list[dict],
    summary: dict,
) -> None:
    cards = "".join(
        render_case(row)
        for row in candidates
    )

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport"
 content="width=device-width,initial-scale=1">

<title>
DriveAnswer Phase 1 Families 6–9 Review
</title>

<style>
:root {{
  --bg: #f3f3ef;
  --panel: #ffffff;
  --line: #d4d4ce;
  --text: #171717;
}}

* {{
  box-sizing: border-box;
}}

body {{
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family:
    Arial,
    Helvetica,
    sans-serif;
}}

header {{
  position: sticky;
  top: 0;
  z-index: 20;
  padding: 14px 20px;
  background: rgba(255,255,255,.98);
  border-bottom: 1px solid var(--line);
}}

header h1 {{
  margin: 0 0 10px;
  font-size: 22px;
}}

.toolbar {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}}

input,
select,
textarea,
button {{
  font: inherit;
}}

.toolbar input,
.toolbar select,
.toolbar button {{
  padding: 8px;
}}

main {{
  max-width: 1600px;
  margin: auto;
  padding: 20px;
}}

.summary,
.case {{
  background: var(--panel);
  border: 1px solid var(--line);
  margin-bottom: 22px;
  padding: 18px;
}}

.metrics {{
  display: grid;
  grid-template-columns:
    repeat(4, minmax(180px, 1fr));
  gap: 10px;
}}

.metric {{
  border: 1px solid var(--line);
  padding: 12px;
}}

.metric strong {{
  display: block;
  font-size: 24px;
}}

.case-header {{
  display: flex;
  justify-content: space-between;
  gap: 20px;
  border-bottom: 1px solid var(--line);
  padding-bottom: 10px;
  margin-bottom: 14px;
}}

.case-header h2 {{
  margin: 0;
  font-size: 19px;
}}

.subtitle {{
  margin-top: 5px;
  color: #555;
}}

.badges {{
  text-align: right;
}}

.badge {{
  display: inline-block;
  padding: 4px 7px;
  margin: 2px;
  border: 1px solid #aaa;
  background: #eee;
  font-size: 12px;
  font-weight: 700;
}}

.badge.risk {{
  background: #f4e4d0;
}}

.scene-grid {{
  display: grid;
  grid-template-columns:
    minmax(0, 1.55fr)
    minmax(340px, .75fr);
  gap: 16px;
}}

.image-panel {{
  background: #111;
  min-height: 320px;
  display: flex;
  align-items: center;
  justify-content: center;
}}

.image-panel img {{
  display: block;
  max-width: 100%;
  max-height: 780px;
}}

.missing-image {{
  color: white;
  padding: 80px;
}}

.automatic-panel {{
  border: 1px solid var(--line);
  padding: 14px;
}}

dl {{
  margin: 0;
}}

dt {{
  margin-top: 10px;
  font-size: 12px;
  font-weight: 700;
  text-transform: uppercase;
}}

dd {{
  margin: 3px 0 0;
}}

.question,
.answer {{
  font-size: 17px;
  font-weight: 700;
}}

.evidence-grid {{
  display: grid;
  grid-template-columns:
    .75fr 1.25fr 1.25fr;
  gap: 14px;
  margin-top: 16px;
}}

.evidence-grid > div {{
  border: 1px solid var(--line);
  padding: 12px;
}}

pre {{
  overflow-x: auto;
  max-height: 420px;
  padding: 10px;
  background: #f1f1ed;
  white-space: pre-wrap;
}}

.human-review {{
  margin-top: 16px;
  border: 2px solid #777;
  padding: 14px;
}}

.review-grid {{
  display: grid;
  grid-template-columns:
    repeat(3, minmax(220px, 1fr));
  gap: 12px;
}}

label {{
  display: block;
  font-weight: 700;
}}

label select,
label input,
label textarea {{
  display: block;
  width: 100%;
  margin-top: 5px;
  padding: 8px;
  font-weight: 400;
}}

.full-width {{
  margin-top: 12px;
}}

.hidden {{
  display: none !important;
}}

@media (max-width: 950px) {{
  .metrics,
  .scene-grid,
  .evidence-grid,
  .review-grid {{
    grid-template-columns: 1fr;
  }}

  .case-header {{
    display: block;
  }}

  .badges {{
    text-align: left;
    margin-top: 8px;
  }}
}}
</style>
</head>

<body>
<header>
  <h1>
    DriveAnswer Phase 1 Review:
    Families 6–9
  </h1>

  <div class="toolbar">
    <input
      id="searchBox"
      type="search"
      placeholder="Search case, category, question">

    <select id="familyFilter">
      <option value="">All families</option>
      {option_list(FAMILIES)}
    </select>

    <select id="eligibilityFilter">
      <option value="">
        All eligibility states
      </option>
      {option_list([
          "ELIGIBLE",
          "NOT_APPLICABLE",
      ])}
    </select>

    <select id="sufficiencyFilter">
      <option value="">
        All sufficiency states
      </option>
      {option_list([
          "SUFFICIENT",
          "INSUFFICIENT",
          "UNRESOLVED",
          "NOT_APPLICABLE",
      ])}
    </select>

    <select id="answerabilityFilter">
      <option value="">
        All answerability states
      </option>
      {option_list([
          "ANSWERABLE",
          "UNANSWERABLE",
          "MANUAL_REVIEW",
          "NOT_APPLICABLE",
      ])}
    </select>

    <button id="exportButton">
      Export human review JSON
    </button>

    <button id="clearButton">
      Clear saved reviews
    </button>
  </div>
</header>

<main>
<section class="summary">
  <h2>Phase 1 summary</h2>

  <div class="metrics">
    <div class="metric">
      <strong>
        {summary['audit_observation_count']}
      </strong>
      Audited observations
    </div>

    <div class="metric">
      <strong>
        {summary['candidate_count']}
      </strong>
      Family-review cases
    </div>

    <div class="metric">
      <strong>4</strong>
      Families in this phase
    </div>

    <div class="metric">
      <strong>9</strong>
      Total benchmark families
    </div>
  </div>

  <details>
    <summary>Full automatic summary</summary>
    <pre>
{html.escape(json.dumps(summary, indent=2, ensure_ascii=False))}
    </pre>
  </details>
</section>

{cards}
</main>

<script>
const STORAGE_KEY =
  "driveanswer_phase1_families_6_to_9_reviews";

function loadReviews() {{
  try {{
    return JSON.parse(
      localStorage.getItem(STORAGE_KEY)
      || "{{}}"
    );
  }} catch {{
    return {{}};
  }}
}}

function saveReviews(reviews) {{
  localStorage.setItem(
    STORAGE_KEY,
    JSON.stringify(reviews)
  );
}}

function collectSection(section) {{
  const record = {{}};

  section
    .querySelectorAll("[data-review-field]")
    .forEach(element => {{
      record[
        element.dataset.reviewField
      ] = element.value;
    }});

  return record;
}}

function restoreReviews() {{
  const reviews = loadReviews();

  document
    .querySelectorAll(".case")
    .forEach(section => {{
      const caseId =
        section.dataset.caseId;

      const record =
        reviews[caseId] || {{}};

      section
        .querySelectorAll(
          "[data-review-field]"
        )
        .forEach(element => {{
          element.value =
            record[
              element.dataset.reviewField
            ] || "";
        }});
    }});
}}

function storeSection(section) {{
  const reviews = loadReviews();

  reviews[
    section.dataset.caseId
  ] = collectSection(section);

  saveReviews(reviews);
}}

document
  .querySelectorAll(
    "[data-review-field]"
  )
  .forEach(element => {{
    element.addEventListener(
      "change",
      () => storeSection(
        element.closest(".case")
      )
    );

    element.addEventListener(
      "input",
      () => storeSection(
        element.closest(".case")
      )
    );
  }});

function applyFilters() {{
  const query =
    document
      .getElementById("searchBox")
      .value
      .toLowerCase();

  const family =
    document
      .getElementById("familyFilter")
      .value;

  const eligibility =
    document
      .getElementById(
        "eligibilityFilter"
      )
      .value;

  const sufficiency =
    document
      .getElementById(
        "sufficiencyFilter"
      )
      .value;

  const answerability =
    document
      .getElementById(
        "answerabilityFilter"
      )
      .value;

  document
    .querySelectorAll(".case")
    .forEach(section => {{
      const text =
        section.innerText.toLowerCase();

      const visible =
        (!query || text.includes(query))
        && (
          !family
          || section.dataset.family
             === family
        )
        && (
          !eligibility
          || section.dataset.eligibility
             === eligibility
        )
        && (
          !sufficiency
          || section.dataset.sufficiency
             === sufficiency
        )
        && (
          !answerability
          || section.dataset.answerability
             === answerability
        );

      section.classList.toggle(
        "hidden",
        !visible
      );
    }});
}}

[
  "searchBox",
  "familyFilter",
  "eligibilityFilter",
  "sufficiencyFilter",
  "answerabilityFilter",
].forEach(id => {{
  const element =
    document.getElementById(id);

  element.addEventListener(
    element.tagName === "INPUT"
      ? "input"
      : "change",
    applyFilters
  );
}});

document
  .getElementById("exportButton")
  .addEventListener("click", () => {{
    const reviews = loadReviews();

    const payload = {{
      exported_at:
        new Date().toISOString(),
      review_type:
        "DriveAnswer Phase 1 Families 6-9",
      reviews: reviews,
    }};

    const blob = new Blob(
      [
        JSON.stringify(
          payload,
          null,
          2
        )
      ],
      {{
        type: "application/json"
      }}
    );

    const url =
      URL.createObjectURL(blob);

    const anchor =
      document.createElement("a");

    anchor.href = url;
    anchor.download =
      "driveanswer_phase1_families_6_to_9_review_export.json";

    anchor.click();

    URL.revokeObjectURL(url);
  }});

document
  .getElementById("clearButton")
  .addEventListener("click", () => {{
    const confirmed = confirm(
      "Delete all locally saved reviews?"
    );

    if (!confirmed) {{
      return;
    }}

    localStorage.removeItem(
      STORAGE_KEY
    );

    restoreReviews();
  }});

restoreReviews();
</script>
</body>
</html>
"""

    OUTPUT_HTML.write_text(
        document,
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.parse_args()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    candidates = build_candidates()

    save_jsonl(
        OUTPUT_JSONL,
        candidates,
    )

    summary = count_summary(
        candidates
    )

    OUTPUT_SUMMARY.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    build_html(
        candidates,
        summary,
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print()
    print("Wrote:")
    print(OUTPUT_JSONL)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_HTML)


if __name__ == "__main__":
    main()
