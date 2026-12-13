#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path


PAIRWISE_LABEL_MAP = {
    "APPROACHING": "PAIRWISE_DISTANCE_DECREASING",
    "SEPARATING": "PAIRWISE_DISTANCE_INCREASING",
}

RELATION_ORDER = [
    "AHEAD_OF",
    "BEHIND",
    "LEFT_OF",
    "RIGHT_OF",
    "NEAR",
]


def load_jsonl(path: Path) -> list[dict]:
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


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(
                json.dumps(row, ensure_ascii=False)
                + "\n"
            )


def normalize_relations(value) -> list[str]:
    if not isinstance(value, list):
        return []

    unique = {
        str(relation)
        for relation in value
        if relation is not None
    }

    ordered = [
        relation
        for relation in RELATION_ORDER
        if relation in unique
    ]

    ordered.extend(
        sorted(unique - set(RELATION_ORDER))
    )

    return ordered


def make_pairwise_question() -> str:
    return (
        "Across the five-frame sequence, how does the "
        "distance between the two highlighted road users "
        "change?"
    )


def make_pairwise_evidence_units() -> list[dict]:
    return [
        {
            "evidence_unit_id": "REU_01",
            "description": (
                "Ground the same two road users in every "
                "selected frame."
            ),
            "mandatory": True,
            "support_state": None,
            "annotator_verified": False,
        },
        {
            "evidence_unit_id": "REU_02",
            "description": (
                "Verify that all selected frames come from "
                "one camera and are chronologically "
                "consecutive."
            ),
            "mandatory": True,
            "support_state": None,
            "annotator_verified": False,
        },
        {
            "evidence_unit_id": "REU_03",
            "description": (
                "Establish whether the distance between the "
                "two road users increases, decreases, or "
                "remains approximately stable."
            ),
            "mandatory": True,
            "support_state": None,
            "annotator_verified": False,
        },
    ]


def patch_pairwise_case(row: dict) -> dict:
    row = deepcopy(row)

    old_family = row.get("question_family")
    old_label = row.get("provisional_target_label")
    new_label = PAIRWISE_LABEL_MAP[old_label]

    row["question_family"] = (
        "QF_PAIRWISE_DISTANCE_CHANGE"
    )
    row["provisional_target_label"] = new_label

    case_id = row.get("development_case_id")

    if isinstance(case_id, str):
        row["development_case_id"] = case_id.replace(
            "TEMPORAL_RELATION_TRANSITION",
            "PAIRWISE_DISTANCE_CHANGE",
        )

    source = row.setdefault("source_candidate", {})
    source["question_family"] = (
        "QF_PAIRWISE_DISTANCE_CHANGE"
    )

    world_truth = source.setdefault(
        "world_truth_fact",
        {},
    )

    world_truth["pairwise_distance_label"] = new_label
    world_truth["source_distance_change_label"] = old_label

    world_truth.pop("temporal_relation_label", None)
    world_truth.pop("temporal_change_type", None)

    source["eligibility_reason"] = (
        "both targets jointly visible for at least five "
        "chronologically ordered timesteps in one camera"
    )

    source["evidence_route"] = (
        "TEMPORAL_SAME_CAMERA_PAIRWISE"
    )

    old_key = source.get("candidate_key")

    if isinstance(old_key, str):
        source["candidate_key"] = old_key.replace(
            old_label,
            new_label,
        )

    old_dedup = source.get("deduplication_key")

    if isinstance(old_dedup, list):
        source["deduplication_key"] = [
            (
                "QF_PAIRWISE_DISTANCE_CHANGE"
                if item == "QF_TEMPORAL_RELATION_CHANGE"
                else new_label
                if item == old_label
                else item
            )
            for item in old_dedup
        ]

    source["semantic_reclassification"] = {
        "previous_question_family": old_family,
        "previous_target_label": old_label,
        "new_question_family":
            "QF_PAIRWISE_DISTANCE_CHANGE",
        "new_target_label": new_label,
        "reason": (
            "APPROACHING and SEPARATING describe "
            "pairwise distance change, not categorical "
            "spatial-relation transition."
        ),
    }

    annotation = row.setdefault(
        "layer4_annotation",
        {},
    )

    annotation["question_text"] = make_pairwise_question()
    annotation["question_text_verified"] = False
    annotation["reference_answer"] = new_label
    annotation["reference_answer_verified"] = False
    annotation["required_evidence_units"] = (
        make_pairwise_evidence_units()
    )

    material = row.setdefault(
        "manual_review_material",
        {},
    )

    instructions = material.get(
        "review_instructions"
    )

    if isinstance(instructions, list):
        material["review_instructions"] = [
            "Review only the selected same-camera sequence.",
            (
                "Confirm chronological ordering and "
                "persistent identity grounding."
            ),
            (
                "Confirm whether pairwise distance "
                "increases, decreases, or remains stable."
            ),
            (
                "Mark the case ambiguous if any mandatory "
                "evidence is missing."
            ),
        ]

    row["annotation_status"] = "UNANNOTATED"

    verification = row.setdefault("verification", {})
    verification["final_status"] = "PENDING"

    return row


def inspect_case(row: dict) -> tuple[bool, str | None]:
    family = row.get("question_family")
    label = row.get("provisional_target_label")

    if family != "QF_TEMPORAL_RELATION_TRANSITION":
        return False, None

    if label not in PAIRWISE_LABEL_MAP:
        return False, None

    source = row.get("source_candidate") or {}
    truth = source.get("world_truth_fact") or {}

    relation_t0 = normalize_relations(
        truth.get("relation_t0")
    )
    relation_t1 = normalize_relations(
        truth.get("relation_t1")
    )

    if relation_t0 != relation_t1:
        return False, (
            "DISTANCE_LABEL_WITH_CATEGORICAL_CHANGE"
        )

    return True, None


def process_file(
    input_path: Path,
    output_path: Path,
) -> list[dict]:
    rows = load_jsonl(input_path)
    output_rows = []
    audit = []

    for row in rows:
        should_patch, warning = inspect_case(row)

        original_id = row.get("development_case_id")
        original_family = row.get("question_family")
        original_label = row.get(
            "provisional_target_label"
        )

        if should_patch:
            patched = patch_pairwise_case(row)
            output_rows.append(patched)

            audit.append({
                "original_case_id": original_id,
                "new_case_id": patched.get(
                    "development_case_id"
                ),
                "status": "RECLASSIFIED",
                "previous_family": original_family,
                "previous_label": original_label,
                "new_family":
                    "QF_PAIRWISE_DISTANCE_CHANGE",
                "new_label":
                    patched.get(
                        "provisional_target_label"
                    ),
            })

        else:
            output_rows.append(row)

            audit.append({
                "original_case_id": original_id,
                "status": (
                    "WARNING"
                    if warning
                    else "UNCHANGED"
                ),
                "question_family": original_family,
                "target_label": original_label,
                "warning": warning,
            })

    save_jsonl(output_path, output_rows)
    return audit


def validate_output(path: Path) -> list[str]:
    errors = []

    for row in load_jsonl(path):
        family = row.get("question_family")
        label = row.get("provisional_target_label")

        if (
            family
            == "QF_TEMPORAL_RELATION_TRANSITION"
            and label in PAIRWISE_LABEL_MAP
        ):
            errors.append(
                f"{row.get('development_case_id')}: "
                f"{label} remains in transition family"
            )

        if family == "QF_PAIRWISE_DISTANCE_CHANGE":
            if label not in {
                "PAIRWISE_DISTANCE_DECREASING",
                "PAIRWISE_DISTANCE_INCREASING",
                "PAIRWISE_DISTANCE_STABLE",
            }:
                errors.append(
                    f"{row.get('development_case_id')}: "
                    f"invalid pairwise label {label}"
                )

            trace = (
                row.get("manual_review_material", {})
                .get("temporal_trace", {})
            )

            timestamps = (
                trace.get("selected_timestamps") or []
            )

            if timestamps != sorted(timestamps):
                errors.append(
                    f"{row.get('development_case_id')}: "
                    "timestamps are not chronological"
                )

            if len(timestamps) != 5:
                errors.append(
                    f"{row.get('development_case_id')}: "
                    f"expected 5 timestamps, found "
                    f"{len(timestamps)}"
                )

    return errors


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--development-dir",
        default=(
            "driveanswer_layer4_development_set_v2"
        ),
    )

    args = parser.parse_args()
    development_dir = Path(args.development_dir)

    file_pairs = [
        (
            development_dir
            / (
                "layer4_primary_12_annotations_"
                "chronological.jsonl"
            ),
            development_dir
            / (
                "layer4_primary_12_annotations_"
                "semantic_fixed.jsonl"
            ),
        ),
        (
            development_dir
            / (
                "layer4_backup_6_annotations_"
                "chronological.jsonl"
            ),
            development_dir
            / (
                "layer4_backup_6_annotations_"
                "semantic_fixed.jsonl"
            ),
        ),
    ]

    full_audit = []
    output_paths = []

    for input_path, output_path in file_pairs:
        if not input_path.exists():
            raise FileNotFoundError(input_path)

        audit = process_file(
            input_path,
            output_path,
        )

        full_audit.extend(audit)
        output_paths.append(output_path)

        print(f"Wrote: {output_path}")

    errors = []

    for output_path in output_paths:
        errors.extend(validate_output(output_path))

    audit_path = (
        development_dir
        / "temporal_family_semantic_patch_audit.json"
    )

    reclassified = [
        row
        for row in full_audit
        if row["status"] == "RECLASSIFIED"
    ]

    warnings = [
        row
        for row in full_audit
        if row["status"] == "WARNING"
    ]

    audit_path.write_text(
        json.dumps(
            {
                "reclassified_case_count":
                    len(reclassified),
                "warning_count": len(warnings),
                "validation_error_count": len(errors),
                "reclassified_cases": reclassified,
                "warnings": warnings,
                "validation_errors": errors,
                "cases": full_audit,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Wrote audit: {audit_path}")
    print(
        "Reclassified cases:",
        len(reclassified),
    )
    print("Warnings:", len(warnings))
    print("Validation errors:", len(errors))

    if warnings:
        raise RuntimeError(
            "Some distance-change cases also contain a "
            "categorical relation transition. Review the "
            "audit before proceeding."
        )

    if errors:
        raise RuntimeError(
            f"{len(errors)} validation errors found."
        )


if __name__ == "__main__":
    main()
