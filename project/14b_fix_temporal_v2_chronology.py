#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path


TEMPORAL_FAMILIES = {
    "QF_RELATIVE_MOTION",
    "QF_TEMPORAL_RELATION_PERSISTENCE",
    "QF_TEMPORAL_RELATION_TRANSITION",
}


def load_jsonl(path: Path):
    records = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON at {path}:{line_number}: {exc}"
                ) from exc

    return records


def save_jsonl(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )


def timestamp_value(observation):
    value = observation.get("timestamp")

    if isinstance(value, (int, float)):
        return int(value)

    return None


def group_joint_observations(trace):
    observations = trace.get("observation_records") or []

    grouped = {}

    for observation in observations:
        timestamp = timestamp_value(observation)

        if timestamp is None:
            continue

        role = observation.get("entity_role")
        sample_token = (
            observation.get("frame_sample_token")
            or observation.get("state_sample_token")
        )

        frame_id = observation.get("frame_id")
        filename = observation.get("filename")

        item = grouped.setdefault(
            timestamp,
            {
                "timestamp": timestamp,
                "sample_token": sample_token,
                "frame_id": frame_id,
                "filename": filename,
                "a": None,
                "b": None,
            },
        )

        if role == "ENDPOINT_A":
            item["a"] = observation
        elif role == "ENDPOINT_B":
            item["b"] = observation

    ordered = [
        item
        for _, item in sorted(grouped.items())
        if item["a"] is not None
        and item["b"] is not None
    ]

    return ordered


def group_single_observations(trace):
    observations = trace.get("observation_records") or []

    best_by_timestamp = {}

    for observation in observations:
        timestamp = timestamp_value(observation)

        if timestamp is None:
            continue

        current = best_by_timestamp.get(timestamp)

        if current is None:
            best_by_timestamp[timestamp] = observation
            continue

        current_height = current.get("pixel_height")
        new_height = observation.get("pixel_height")

        current_height = (
            float(current_height)
            if isinstance(current_height, (int, float))
            else -1.0
        )

        new_height = (
            float(new_height)
            if isinstance(new_height, (int, float))
            else -1.0
        )

        if new_height > current_height:
            best_by_timestamp[timestamp] = observation

    return [
        observation
        for _, observation in sorted(
            best_by_timestamp.items()
        )
    ]


def repair_single_trace(trace):
    ordered = group_single_observations(trace)

    for index, observation in enumerate(ordered):
        observation["timestep_index"] = index

    trace["observation_records"] = ordered
    trace["selected_timestamps"] = [
        observation["timestamp"]
        for observation in ordered
    ]

    trace["selected_state_ids"] = [
        observation.get("state_id")
        for observation in ordered
    ]

    trace["selected_sample_tokens"] = [
        (
            observation.get("frame_sample_token")
            or observation.get("state_sample_token")
        )
        for observation in ordered
    ]

    trace["selected_frame_ids"] = [
        observation.get("frame_id")
        for observation in ordered
    ]

    trace["image_filenames"] = [
        observation.get("filename")
        for observation in ordered
        if observation.get("filename")
    ]

    trace["consecutive_timesteps_available"] = len(
        ordered
    )

    return trace


def repair_joint_trace(trace):
    ordered_steps = group_joint_observations(trace)

    observations = []
    state_ids_a = []
    state_ids_b = []
    sample_tokens = []
    frame_ids = []
    timestamps = []
    filenames = []

    for index, step in enumerate(ordered_steps):
        observation_a = step["a"]
        observation_b = step["b"]

        observation_a["timestep_index"] = index
        observation_b["timestep_index"] = index

        observations.extend(
            [observation_a, observation_b]
        )

        state_ids_a.append(
            observation_a.get("state_id")
        )
        state_ids_b.append(
            observation_b.get("state_id")
        )

        sample_tokens.append(
            step.get("sample_token")
        )
        frame_ids.append(
            step.get("frame_id")
        )
        timestamps.append(
            step.get("timestamp")
        )

        if step.get("filename"):
            filenames.append(step["filename"])

    trace["observation_records"] = observations
    trace["selected_state_ids_a"] = state_ids_a
    trace["selected_state_ids_b"] = state_ids_b
    trace["selected_sample_tokens"] = sample_tokens
    trace["selected_frame_ids"] = frame_ids
    trace["selected_timestamps"] = timestamps
    trace["image_filenames"] = filenames
    trace["consecutive_timesteps_available"] = len(
        ordered_steps
    )

    return trace


def repair_trace(trace):
    trace = deepcopy(trace)

    configuration = trace.get(
        "evidence_configuration"
    )

    if configuration == (
        "SAME_CAMERA_JOINT_TEMPORAL_SEQUENCE"
    ):
        return repair_joint_trace(trace)

    if configuration == (
        "SAME_CAMERA_TEMPORAL_SEQUENCE"
    ):
        return repair_single_trace(trace)

    return trace


def validate_trace(trace):
    timestamps = trace.get("selected_timestamps") or []

    if timestamps != sorted(timestamps):
        return False, "TIMESTAMPS_NOT_SORTED"

    if len(timestamps) < 5:
        return False, "FEWER_THAN_FIVE_TIMESTEPS"

    if len(set(timestamps)) != len(timestamps):
        return False, "DUPLICATE_TIMESTAMPS"

    filenames = trace.get("image_filenames") or []

    if len(filenames) != len(timestamps):
        return False, "IMAGE_TIMESTAMP_COUNT_MISMATCH"

    selected_camera = trace.get("selected_camera")

    observations = trace.get("observation_records") or []

    observed_cameras = {
        observation.get("camera")
        for observation in observations
        if observation.get("camera")
    }

    if observed_cameras != {selected_camera}:
        return False, "MULTIPLE_OR_WRONG_CAMERAS"

    return True, None


def repair_record(record):
    family = record.get("question_family")

    if family not in TEMPORAL_FAMILIES:
        return record, {
            "status": "UNCHANGED",
        }

    source = record.setdefault(
        "source_candidate",
        {},
    )

    source_trace = source.get(
        "selected_temporal_evidence"
    )

    material = record.setdefault(
        "manual_review_material",
        {},
    )

    material_trace = material.get(
        "temporal_trace"
    )

    layer4 = record.setdefault(
        "layer4_annotation",
        {},
    )

    configurations = (
        layer4.get("observation_configurations")
        or []
    )

    base_trace = (
        source_trace
        or material_trace
        or (
            configurations[0]
            if configurations
            else None
        )
    )

    if not isinstance(base_trace, dict):
        return record, {
            "status": "FAILED",
            "reason": "MISSING_TEMPORAL_TRACE",
        }

    repaired = repair_trace(base_trace)
    valid, reason = validate_trace(repaired)

    source["selected_temporal_evidence"] = deepcopy(
        repaired
    )

    material["temporal_trace"] = deepcopy(
        repaired
    )

    material["image_filenames"] = list(
        repaired.get("image_filenames") or []
    )

    material["camera_names"] = [
        repaired.get("selected_camera")
    ]

    material["image_count"] = len(
        material["image_filenames"]
    )

    layer4["observation_configurations"] = [
        deepcopy(repaired)
    ]

    return record, {
        "status": (
            "REPAIRED"
            if valid
            else "FAILED"
        ),
        "reason": reason,
        "selected_camera":
            repaired.get("selected_camera"),
        "timestamp_count":
            len(
                repaired.get(
                    "selected_timestamps"
                )
                or []
            ),
        "selected_timestamps":
            repaired.get(
                "selected_timestamps"
            ),
    }


def process_file(input_path, output_path):
    records = load_jsonl(input_path)

    repaired_records = []
    audit = []

    for record in records:
        repaired, result = repair_record(record)

        repaired_records.append(repaired)

        audit.append(
            {
                "development_case_id":
                    record.get(
                        "development_case_id"
                    ),
                "question_family":
                    record.get(
                        "question_family"
                    ),
                **result,
            }
        )

    save_jsonl(output_path, repaired_records)

    return audit


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--development-dir",
        default=(
            "driveanswer_layer4_development_set_v2"
        ),
    )

    args = parser.parse_args()

    development_dir = Path(args.development_dir)

    files = [
        (
            development_dir
            / "layer4_primary_12_annotations.jsonl",
            development_dir
            / "layer4_primary_12_annotations_chronological.jsonl",
        ),
        (
            development_dir
            / "layer4_backup_6_annotations.jsonl",
            development_dir
            / "layer4_backup_6_annotations_chronological.jsonl",
        ),
    ]

    audit = []

    for input_path, output_path in files:
        if not input_path.exists():
            raise FileNotFoundError(input_path)

        file_audit = process_file(
            input_path,
            output_path,
        )

        audit.extend(file_audit)

        print(f"Wrote: {output_path}")

    failures = [
        row
        for row in audit
        if row["status"] == "FAILED"
    ]

    audit_path = (
        development_dir
        / "temporal_chronology_repair_audit.json"
    )

    audit_path.write_text(
        json.dumps(
            {
                "repaired_case_count": sum(
                    row["status"] == "REPAIRED"
                    for row in audit
                ),
                "unchanged_case_count": sum(
                    row["status"] == "UNCHANGED"
                    for row in audit
                ),
                "failure_count": len(failures),
                "failures": failures,
                "cases": audit,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Wrote audit: {audit_path}")

    if failures:
        raise RuntimeError(
            f"{len(failures)} temporal cases failed "
            "chronology validation."
        )


if __name__ == "__main__":
    main()
