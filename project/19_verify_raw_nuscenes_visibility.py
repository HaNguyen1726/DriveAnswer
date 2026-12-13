#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path


PROJECT_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

NUSCENES_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/v1.0-mini"
)

MANIFEST = (
    PROJECT_ROOT
    / "DriveAnswer_Layer3_Visibility_Audit"
    / "layer3_visibility_audit_manifest.jsonl"
)

OUTPUT = (
    PROJECT_ROOT
    / "DriveAnswer_Layer3_Visibility_Audit"
    / "raw_nuscenes_visibility_verification.json"
)

DEFAULT_AUDIT_IDS = [
    "L3AUDIT_066f17d33dee3131",
    "L3AUDIT_4e83a22b89e2d12d",
]


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    rows = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON at "
                    f"{path}:{line_number}: {exc}"
                ) from exc

    return rows


def index_by(rows, key):
    return {
        row[key]: row
        for row in rows
        if row.get(key) is not None
    }


def first_present(mapping, keys, default=None):
    if not isinstance(mapping, dict):
        return default

    for key in keys:
        if (
            key in mapping
            and mapping[key] is not None
        ):
            return mapping[key]

    return default


def edge_relation(edge):
    return first_present(
        edge,
        [
            "relation",
            "type",
            "edge_type",
            "predicate",
            "label",
        ],
    )


def graph_edges(graph):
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


def merged_record(record):
    merged = {}

    for key in (
        "attributes",
        "properties",
        "data",
        "metadata",
    ):
        value = record.get(key)

        if isinstance(value, dict):
            merged.update(value)

    merged.update(record)

    return merged


def get_raw_graph_edge(manifest_row):
    graph_path = Path(
        manifest_row["graph_path"]
    )

    graph = load_json(graph_path)
    edges = graph_edges(graph)

    edge_index = manifest_row.get("edge_index")

    if (
        isinstance(edge_index, int)
        and 0 <= edge_index < len(edges)
    ):
        edge = merged_record(
            edges[edge_index]
        )

        return {
            "lookup_method": "edge_index",
            "edge_index": edge_index,
            "relation": edge_relation(edge),
            "edge": edge,
        }

    edge_id = manifest_row.get("edge_id")

    for index, candidate in enumerate(edges):
        candidate_data = merged_record(candidate)

        candidate_id = first_present(
            candidate_data,
            ["id", "edge_id"],
        )

        if candidate_id == edge_id:
            return {
                "lookup_method": "edge_id",
                "edge_index": index,
                "relation":
                    edge_relation(candidate_data),
                "edge": candidate_data,
            }

    return {
        "lookup_method": None,
        "edge_index": None,
        "relation": None,
        "edge": None,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audit-id",
        action="append",
        dest="audit_ids",
        help=(
            "Audit ID to inspect. May be supplied "
            "multiple times."
        ),
    )

    args = parser.parse_args()

    audit_ids = (
        args.audit_ids
        if args.audit_ids
        else DEFAULT_AUDIT_IDS
    )

    manifest_rows = load_jsonl(MANIFEST)
    manifest_by_id = index_by(
        manifest_rows,
        "audit_id",
    )

    sample_annotations = load_json(
        NUSCENES_ROOT
        / "v1.0-mini"
        / "sample_annotation.json"
    )

    visibility_rows = load_json(
        NUSCENES_ROOT
        / "v1.0-mini"
        / "visibility.json"
    )

    sample_data_rows = load_json(
        NUSCENES_ROOT
        / "v1.0-mini"
        / "sample_data.json"
    )

    calibrated_sensor_rows = load_json(
        NUSCENES_ROOT
        / "v1.0-mini"
        / "calibrated_sensor.json"
    )

    sensor_rows = load_json(
        NUSCENES_ROOT
        / "v1.0-mini"
        / "sensor.json"
    )

    instance_rows = load_json(
        NUSCENES_ROOT
        / "v1.0-mini"
        / "instance.json"
    )

    category_rows = load_json(
        NUSCENES_ROOT
        / "v1.0-mini"
        / "category.json"
    )

    visibility_by_token = index_by(
        visibility_rows,
        "token",
    )

    sample_data_by_filename = index_by(
        sample_data_rows,
        "filename",
    )

    calibrated_by_token = index_by(
        calibrated_sensor_rows,
        "token",
    )

    sensor_by_token = index_by(
        sensor_rows,
        "token",
    )

    instance_by_token = index_by(
        instance_rows,
        "token",
    )

    category_by_token = index_by(
        category_rows,
        "token",
    )

    annotations_by_pair = {}

    for annotation in sample_annotations:
        key = (
            annotation.get("sample_token"),
            annotation.get("instance_token"),
        )

        annotations_by_pair.setdefault(
            key,
            [],
        ).append(annotation)

    reports = []

    for audit_id in audit_ids:
        manifest_row = manifest_by_id.get(
            audit_id
        )

        if manifest_row is None:
            reports.append({
                "audit_id": audit_id,
                "error":
                    "AUDIT_ID_NOT_IN_MANIFEST",
            })
            continue

        pair = (
            manifest_row.get("sample_token"),
            manifest_row.get("instance_token"),
        )

        matching_annotations = (
            annotations_by_pair.get(pair, [])
        )

        sample_data = (
            sample_data_by_filename.get(
                manifest_row.get("filename")
            )
        )

        calibrated_sensor = None
        sensor = None

        if sample_data:
            calibrated_sensor = (
                calibrated_by_token.get(
                    sample_data.get(
                        "calibrated_sensor_token"
                    )
                )
            )

        if calibrated_sensor:
            sensor = sensor_by_token.get(
                calibrated_sensor.get(
                    "sensor_token"
                )
            )

        annotation_reports = []

        for annotation in matching_annotations:
            visibility = (
                visibility_by_token.get(
                    annotation.get(
                        "visibility_token"
                    )
                )
            )

            instance = instance_by_token.get(
                annotation.get(
                    "instance_token"
                )
            )

            category = None

            if instance:
                category = (
                    category_by_token.get(
                        instance.get(
                            "category_token"
                        )
                    )
                )

            annotation_reports.append({
                "annotation_token":
                    annotation.get("token"),
                "sample_token":
                    annotation.get(
                        "sample_token"
                    ),
                "instance_token":
                    annotation.get(
                        "instance_token"
                    ),
                "raw_visibility_token":
                    annotation.get(
                        "visibility_token"
                    ),
                "raw_visibility_record":
                    visibility,
                "raw_category":
                    (
                        category.get("name")
                        if category
                        else None
                    ),
                "translation":
                    annotation.get(
                        "translation"
                    ),
                "size":
                    annotation.get("size"),
                "num_lidar_pts":
                    annotation.get(
                        "num_lidar_pts"
                    ),
                "num_radar_pts":
                    annotation.get(
                        "num_radar_pts"
                    ),
            })

        raw_edge = get_raw_graph_edge(
            manifest_row
        )

        checks = {
            "exactly_one_raw_annotation": (
                len(matching_annotations) == 1
            ),
            "sample_data_found_by_filename": (
                sample_data is not None
            ),
            "sample_token_matches": (
                bool(sample_data)
                and sample_data.get(
                    "sample_token"
                )
                == manifest_row.get(
                    "sample_token"
                )
            ),
            "timestamp_matches": (
                bool(sample_data)
                and sample_data.get(
                    "timestamp"
                )
                == manifest_row.get(
                    "timestamp"
                )
            ),
            "camera_matches": (
                bool(sensor)
                and sensor.get("channel")
                == manifest_row.get(
                    "camera"
                )
            ),
            "graph_edge_found": (
                raw_edge.get("edge")
                is not None
            ),
        }

        reports.append({
            "audit_id": audit_id,
            "manifest": manifest_row,
            "raw_sample_annotations":
                annotation_reports,
            "raw_sample_data": sample_data,
            "raw_calibrated_sensor":
                calibrated_sensor,
            "raw_sensor": sensor,
            "raw_graph_edge": raw_edge,
            "checks": checks,
            "all_linkage_checks_pass": all(
                checks.values()
            ),
            "interpretation": {
                "raw_nuscenes_visibility": (
                    "Coarse annotation-level "
                    "visibility bin over the six "
                    "camera images."
                ),
                "graph_visible_fraction_estimate": (
                    "Derived fraction of the "
                    "projected 2D rectangle that "
                    "lies inside the selected image."
                ),
                "important_difference": (
                    "The graph fraction does not "
                    "measure scene occlusion, glare, "
                    "recognizability, or the fraction "
                    "of object pixels actually visible "
                    "in this camera."
                ),
            },
        })

    result = {
        "audit_ids": audit_ids,
        "report_count": len(reports),
        "reports": reports,
    }

    OUTPUT.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        )
    )

    print()
    print("Wrote:")
    print(OUTPUT)


if __name__ == "__main__":
    main()
