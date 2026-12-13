#!/usr/bin/env python3

import contextlib
import json
from pathlib import Path


PROJECT_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

DEVELOPMENT_DIR = (
    PROJECT_ROOT / "driveanswer_layer4_development_set"
)

INPUT_FILES = [
    DEVELOPMENT_DIR
    / "layer4_primary_10_annotations_final.jsonl",
    DEVELOPMENT_DIR
    / "layer4_backup_5_annotations_final.jsonl",
]

OUTPUT_FILE = (
    PROJECT_ROOT
    / "distance_and_metadata_schema_diagnostic.txt"
)


SEARCH_TERMS = [
    "distance",
    "bucket",
    "near",
    "far",
    "semantic",
    "signature",
    "evidence",
    "configuration",
    "relation",
    "threshold",
    "radius",
    "separation",
]


def load_jsonl(path):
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
                    f"Invalid JSON on line {line_number} "
                    f"of {path}: {exc}"
                ) from exc

    return records


def walk_relevant_fields(data, path="$"):
    if isinstance(data, dict):
        for key, value in data.items():
            current_path = f"{path}.{key}"
            lowered = key.lower()

            if any(term in lowered for term in SEARCH_TERMS):
                if isinstance(value, dict):
                    print(f"{current_path}: <dict>")
                elif isinstance(value, list):
                    print(f"{current_path}: <list len={len(value)}>")
                else:
                    print(f"{current_path}: {value}")

            walk_relevant_fields(value, current_path)

    elif isinstance(data, list):
        for index, item in enumerate(data):
            walk_relevant_fields(
                item,
                f"{path}[{index}]",
            )


def safe_json(value):
    return json.dumps(
        value,
        indent=2,
        ensure_ascii=False,
    )


def candidate_ids(record):
    source_candidate = (
        record.get("source_candidate", {})
        or {}
    )

    ids = (
        source_candidate.get("candidate_ids", {})
        or {}
    )

    possible_keys = [
        "source_node_id",
        "target_node_id",
        "entity_node_id",
        "map_node_id",
        "agent_node_id",
        "track_id",
        "source_track_id",
        "target_track_id",
    ]

    output = {}

    for key in possible_keys:
        if ids.get(key) is not None:
            output[key] = ids[key]

    return output


def referenced_node_summaries(record):
    material = (
        record.get("manual_review_material", {})
        or {}
    )

    referenced = (
        material.get("referenced_nodes", {})
        or {}
    )

    summaries = []

    for node_id, node in referenced.items():
        if not isinstance(node, dict):
            continue

        summary = {
            "node_id": node_id,
            "node_type": node.get("node_type"),
            "category": node.get("category"),
            "entity_role": node.get("entity_role"),
            "map_layer": node.get("map_layer"),
            "sample_token": node.get("sample_token"),
            "instance_token": node.get("instance_token"),
            "ego_relative": node.get("ego_relative"),
        }

        summaries.append(summary)

    return summaries


def observation_summaries(record):
    material = (
        record.get("manual_review_material", {})
        or {}
    )

    observations = []

    for observation in (
        material.get("observation_records", [])
        or []
    ):
        if not isinstance(observation, dict):
            continue

        observations.append(
            {
                "source": observation.get("source"),
                "state_id": observation.get("state_id"),
                "camera": observation.get("camera"),
                "filename": observation.get("filename"),
                "observability": observation.get(
                    "observability"
                ),
                "support_mechanism": observation.get(
                    "support_mechanism"
                ),
                "bbox_2d": observation.get("bbox_2d"),
                "pixel_width": observation.get(
                    "pixel_width"
                ),
                "pixel_height": observation.get(
                    "pixel_height"
                ),
                "visible_fraction_estimate": (
                    observation.get(
                        "visible_fraction_estimate"
                    )
                ),
            }
        )

    temporal_trace = (
        material.get("temporal_trace", {})
        or {}
    )

    for observation in (
        temporal_trace.get(
            "observation_records",
            [],
        )
        or []
    ):
        if not isinstance(observation, dict):
            continue

        observations.append(
            {
                "source": observation.get("source"),
                "state_id": observation.get("state_id"),
                "camera": observation.get("camera"),
                "filename": observation.get("filename"),
                "observability": observation.get(
                    "observability"
                ),
                "support_mechanism": observation.get(
                    "support_mechanism"
                ),
                "bbox_2d": observation.get("bbox_2d"),
                "pixel_width": observation.get(
                    "pixel_width"
                ),
                "pixel_height": observation.get(
                    "pixel_height"
                ),
                "visible_fraction_estimate": (
                    observation.get(
                        "visible_fraction_estimate"
                    )
                ),
            }
        )

    return observations


def print_case(record):
    case_id = record.get("development_case_id")
    family = record.get("question_family")

    source_candidate = (
        record.get("source_candidate", {})
        or {}
    )

    difficulty = (
        source_candidate.get(
            "difficulty_attributes",
            {},
        )
        or {}
    )

    world_truth = (
        source_candidate.get(
            "world_truth_fact",
            {},
        )
        or {}
    )

    selection_quality = (
        record.get("selection_quality", {})
        or {}
    )

    layer4_annotation = (
        record.get("layer4_annotation", {})
        or {}
    )

    print()
    print("=" * 110)
    print(f"CASE:   {case_id}")
    print(f"FAMILY: {family}")
    print("=" * 110)

    print("\nPROVISIONAL TARGET")
    print(record.get("provisional_target_label"))

    print("\nCANDIDATE IDS")
    print(safe_json(candidate_ids(record)))

    print("\nWORLD-TRUTH FACT")
    print(safe_json(world_truth))

    print("\nDIFFICULTY ATTRIBUTES")
    print(safe_json(difficulty))

    print("\nSELECTION QUALITY")
    print(safe_json(selection_quality))

    print("\nSOURCE CANDIDATE EVIDENCE FIELDS")
    print(
        safe_json(
            {
                "evidence_route": (
                    source_candidate.get(
                        "evidence_route"
                    )
                ),
                "development_evidence_route": (
                    source_candidate.get(
                        "development_evidence_route"
                    )
                ),
                "eligibility_reason": (
                    source_candidate.get(
                        "eligibility_reason"
                    )
                ),
                "review_required": (
                    source_candidate.get(
                        "review_required"
                    )
                ),
                "refinement_status": (
                    source_candidate.get(
                        "refinement_status"
                    )
                ),
                "refinement_details": (
                    source_candidate.get(
                        "refinement_details"
                    )
                ),
            }
        )
    )

    print("\nLAYER-4 ANNOTATION")
    print(safe_json(layer4_annotation))

    print("\nREFERENCED NODE SUMMARIES")
    print(
        safe_json(
            referenced_node_summaries(record)
        )
    )

    print("\nOBSERVATION SUMMARIES")
    print(
        safe_json(
            observation_summaries(record)
        )
    )

    print("\nALL RELEVANT FIELD PATHS")
    walk_relevant_fields(record)


def main():
    records = []

    for path in INPUT_FILES:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing input file:\n{path}"
            )

        records.extend(load_jsonl(path))

    spatial_cases = [
        record
        for record in records
        if record.get("question_family")
        == "QF_SPATIAL_RELATION"
    ]

    if not spatial_cases:
        raise RuntimeError(
            "No QF_SPATIAL_RELATION cases found."
        )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        with contextlib.redirect_stdout(file):
            print(
                "DRIVEANSWER DISTANCE AND METADATA "
                "SCHEMA DIAGNOSTIC"
            )
            print(
                f"Spatial cases found: "
                f"{len(spatial_cases)}"
            )

            for record in spatial_cases:
                print_case(record)

    print()
    print(
        f"Spatial cases inspected: "
        f"{len(spatial_cases)}"
    )
    print(f"Saved report:\n{OUTPUT_FILE}")
    print()
    print("Useful commands:")
    print()
    print(
        "grep -nEi "
        '"distance|bucket|semantic|signature|'
        'evidence_route|configuration|threshold|radius" '
        f'"{OUTPUT_FILE}"'
    )


if __name__ == "__main__":
    main()
