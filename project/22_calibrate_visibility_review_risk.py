#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from nuscenes.nuscenes import NuScenes


PROJECT_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

GRAPH_DIR = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_stage1_v2_world_truth_temporal/graphs"
)

NUSCENES_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/v1.0-mini"
)

AUDIT_DIR = (
    PROJECT_ROOT
    / "DriveAnswer_Layer3_Visibility_Audit"
)

AUDIT_MANIFEST = (
    AUDIT_DIR
    / "layer3_visibility_audit_manifest.jsonl"
)

AUTOMATIC_REPORT = (
    AUDIT_DIR
    / "camera_specific_occlusion_test"
    / "camera_specific_occlusion_all_report.json"
)

OUTPUT_DIR = (
    AUDIT_DIR
    / "visibility_risk_calibration"
)

ALL_FEATURES_JSONL = (
    OUTPUT_DIR
    / "all_404_graph_observation_features.jsonl"
)

DISTRIBUTION_JSON = (
    OUTPUT_DIR
    / "all_404_feature_distributions.json"
)

AUDIT_EVALUATION_JSONL = (
    OUTPUT_DIR
    / "audit_risk_evaluation.jsonl"
)

EVALUATION_SUMMARY_JSON = (
    OUTPUT_DIR
    / "visibility_risk_evaluation_summary.json"
)


CAMERAS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]


LOW_IS_RISKY_FEATURES = [
    "pixel_height",
    "laplacian_variance",
    "tenengrad_score",
    "mean_luminance",
    "luminance_std",
    "percentile_contrast",
    "local_context_contrast",
]


HIGH_IS_RISKY_FEATURES = [
    "dark_pixel_fraction",
    "saturated_pixel_fraction",
]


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
                    f"Invalid JSON at "
                    f"{path}:{line_number}: {exc}"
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

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for row in rows:
            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )


def first_present(
    mapping: dict,
    keys: list[str],
    default=None,
):
    if not isinstance(mapping, dict):
        return default

    for key in keys:
        if (
            key in mapping
            and mapping[key] is not None
        ):
            return mapping[key]

    return default


def merged_record(record: dict) -> dict:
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
        ["id", "node_id", "uid", "token"],
    )


def node_type(node: dict) -> str:
    return str(
        first_present(
            node,
            ["type", "node_type", "kind", "label"],
            "",
        )
    )


def edge_type(edge: dict) -> str:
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


def valid_bbox(value) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 4
        and all(
            isinstance(item, (int, float))
            for item in value
        )
    )


def resolve_image(
    filename: str | None,
) -> Path | None:
    if not filename:
        return None

    candidate = Path(filename)

    alternatives = [
        candidate,
        NUSCENES_ROOT / candidate,
        NUSCENES_ROOT.parent / candidate,
        PROJECT_ROOT / candidate,
    ]

    for path in alternatives:
        if path.exists():
            return path

    return None


def camera_from_filename(
    filename: str | None,
) -> str | None:
    if not filename:
        return None

    for camera in CAMERAS:
        if (
            f"/{camera}/" in filename
            or f"__{camera}__" in filename
        ):
            return camera

    return None


def extract_observation_records() -> list[dict]:
    graph_paths = sorted(
        GRAPH_DIR.glob("*.json")
    )

    if not graph_paths:
        raise FileNotFoundError(
            f"No graph JSON files found in "
            f"{GRAPH_DIR}"
        )

    unique = {}

    for graph_index, graph_path in enumerate(
        graph_paths,
        start=1,
    ):
        graph = load_json(graph_path)

        nodes = graph_nodes(graph)
        edges = graph_edges(graph)

        nodes_by_id = {}

        for raw_node in nodes:
            data = merged_record(raw_node)
            identifier = node_id(data)

            if identifier:
                nodes_by_id[identifier] = data

        graph_id = first_present(
            graph,
            ["graph_id", "id", "scene_graph_id"],
            f"graph:{graph_path.stem}",
        )

        for edge_index, raw_edge in enumerate(edges):
            edge = merged_record(raw_edge)

            relation = edge_type(edge).lower()

            if relation not in {
                "observed_in",
                "observed-in",
                "visible_in",
                "projected_in",
            }:
                continue

            source_id = edge_source(edge)
            target_id = edge_target(edge)

            source_data = nodes_by_id.get(
                source_id,
                {},
            )

            target_data = nodes_by_id.get(
                target_id,
                {},
            )

            source_node_type = (
                node_type(source_data).lower()
            )

            target_node_type = (
                node_type(target_data).lower()
            )

            if (
                "frame" in source_node_type
                and "frame"
                not in target_node_type
            ):
                state_id = target_id
                frame_id = source_id
                state_data = target_data
                frame_data = source_data
            else:
                state_id = source_id
                frame_id = target_id
                state_data = source_data
                frame_data = target_data

            bbox = first_present(
                edge,
                [
                    "bbox_2d",
                    "bbox",
                    "projected_bbox",
                    "box_2d",
                ],
            )

            if not valid_bbox(bbox):
                continue

            filename = first_present(
                edge,
                [
                    "filename",
                    "image_filename",
                    "file_name",
                ],
            ) or first_present(
                frame_data,
                [
                    "filename",
                    "image_filename",
                    "file_name",
                ],
            )

            if not filename:
                continue

            sample_token = first_present(
                frame_data,
                [
                    "sample_token",
                    "frame_sample_token",
                ],
            ) or first_present(
                state_data,
                [
                    "sample_token",
                    "state_sample_token",
                ],
            )

            instance_token = first_present(
                state_data,
                [
                    "instance_token",
                    "track_token",
                    "track_id",
                ],
            )

            category = first_present(
                state_data,
                [
                    "category",
                    "category_name",
                    "semantic_category",
                    "class_name",
                ],
            ) or first_present(
                edge,
                [
                    "category",
                    "category_name",
                ],
            )

            camera = first_present(
                frame_data,
                [
                    "camera",
                    "camera_name",
                    "channel",
                    "sensor_channel",
                ],
            ) or camera_from_filename(filename)

            x1, y1, x2, y2 = [
                float(value)
                for value in bbox
            ]

            pixel_width = max(
                0.0,
                x2 - x1,
            )

            pixel_height = max(
                0.0,
                y2 - y1,
            )

            record = {
                "graph_id": graph_id,
                "graph_path": str(graph_path),
                "edge_index": edge_index,
                "edge_id": first_present(
                    edge,
                    ["id", "edge_id"],
                ),
                "state_id": state_id,
                "frame_id": frame_id,
                "sample_token": sample_token,
                "instance_token": instance_token,
                "category": category,
                "camera": camera,
                "filename": filename,
                "bbox_2d": [
                    x1,
                    y1,
                    x2,
                    y2,
                ],
                "pixel_width": pixel_width,
                "pixel_height": pixel_height,
                "boundary_clipped": bool(
                    first_present(
                        edge,
                        [
                            "boundary_clipped",
                            "is_boundary_clipped",
                        ],
                        False,
                    )
                ),
                "projection_in_frame_fraction":
                    first_present(
                        edge,
                        [
                            "visible_fraction_estimate",
                            "projection_in_frame_fraction",
                        ],
                    ),
                "metadata_visibility":
                    first_present(
                        edge,
                        [
                            "observability",
                            "visibility_status",
                        ],
                    ),
            }

            deduplication_key = (
                filename,
                instance_token or state_id,
                tuple(
                    round(value, 3)
                    for value in record["bbox_2d"]
                ),
            )

            unique[deduplication_key] = record

        if graph_index % 25 == 0:
            print(
                f"Parsed {graph_index}/"
                f"{len(graph_paths)} graphs; "
                f"unique observations="
                f"{len(unique)}"
            )

    return list(unique.values())


def clipped_box(
    bbox: list[float],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = bbox

    left = max(
        0,
        min(
            image_width - 1,
            int(math.floor(x1)),
        ),
    )

    top = max(
        0,
        min(
            image_height - 1,
            int(math.floor(y1)),
        ),
    )

    right = max(
        0,
        min(
            image_width,
            int(math.ceil(x2)),
        ),
    )

    bottom = max(
        0,
        min(
            image_height,
            int(math.ceil(y2)),
        ),
    )

    if (
        right <= left
        or bottom <= top
    ):
        return None

    return left, top, right, bottom


def grayscale_array(
    image: Image.Image,
) -> np.ndarray:
    return np.asarray(
        image.convert("L"),
        dtype=np.float32,
    )


def laplacian_variance(
    gray: np.ndarray,
) -> float:
    if (
        gray.shape[0] < 3
        or gray.shape[1] < 3
    ):
        return 0.0

    center = gray[1:-1, 1:-1]

    laplacian = (
        -4.0 * center
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )

    return float(
        np.var(laplacian)
    )


def tenengrad_score(
    gray: np.ndarray,
) -> float:
    if (
        gray.shape[0] < 3
        or gray.shape[1] < 3
    ):
        return 0.0

    gradient_x = (
        gray[1:-1, 2:]
        - gray[1:-1, :-2]
    ) / 2.0

    gradient_y = (
        gray[2:, 1:-1]
        - gray[:-2, 1:-1]
    ) / 2.0

    magnitude_squared = (
        gradient_x ** 2
        + gradient_y ** 2
    )

    return float(
        np.mean(magnitude_squared)
    )


def expanded_ring_bounds(
    box: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
    scale: float = 1.5,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = box

    width = right - left
    height = bottom - top

    center_x = (
        left + right
    ) / 2.0

    center_y = (
        top + bottom
    ) / 2.0

    expanded_width = max(
        width + 8,
        width * scale,
    )

    expanded_height = max(
        height + 8,
        height * scale,
    )

    expanded_left = max(
        0,
        int(
            math.floor(
                center_x
                - expanded_width / 2.0
            )
        ),
    )

    expanded_top = max(
        0,
        int(
            math.floor(
                center_y
                - expanded_height / 2.0
            )
        ),
    )

    expanded_right = min(
        image_width,
        int(
            math.ceil(
                center_x
                + expanded_width / 2.0
            )
        ),
    )

    expanded_bottom = min(
        image_height,
        int(
            math.ceil(
                center_y
                + expanded_height / 2.0
            )
        ),
    )

    return (
        expanded_left,
        expanded_top,
        expanded_right,
        expanded_bottom,
    )


def compute_crop_features(
    image: Image.Image,
    bbox: list[float],
) -> dict | None:
    image_width, image_height = image.size

    box = clipped_box(
        bbox,
        image_width,
        image_height,
    )

    if box is None:
        return None

    left, top, right, bottom = box

    crop = image.crop(box)
    gray = grayscale_array(crop)

    if gray.size == 0:
        return None

    p10 = float(
        np.percentile(gray, 10)
    )

    p90 = float(
        np.percentile(gray, 90)
    )

    mean_luminance = float(
        np.mean(gray)
    )

    luminance_std = float(
        np.std(gray)
    )

    percentile_contrast = (
        p90 - p10
    )

    dark_pixel_fraction = float(
        np.mean(gray < 40.0)
    )

    saturated_pixel_fraction = float(
        np.mean(gray > 245.0)
    )

    expanded_box = expanded_ring_bounds(
        box,
        image_width,
        image_height,
    )

    expanded_crop = image.crop(
        expanded_box
    )

    expanded_gray = grayscale_array(
        expanded_crop
    )

    expanded_left, expanded_top, _, _ = (
        expanded_box
    )

    relative_left = left - expanded_left
    relative_top = top - expanded_top
    relative_right = right - expanded_left
    relative_bottom = bottom - expanded_top

    ring_mask = np.ones(
        expanded_gray.shape,
        dtype=bool,
    )

    ring_mask[
        relative_top:relative_bottom,
        relative_left:relative_right,
    ] = False

    ring_values = expanded_gray[
        ring_mask
    ]

    if ring_values.size > 0:
        ring_mean = float(
            np.mean(ring_values)
        )
    else:
        ring_mean = mean_luminance

    local_context_contrast = float(
        abs(
            mean_luminance
            - ring_mean
        )
        / (
            ring_mean
            + 1e-6
        )
    )

    return {
        "laplacian_variance":
            laplacian_variance(gray),
        "tenengrad_score":
            tenengrad_score(gray),
        "mean_luminance":
            mean_luminance,
        "luminance_std":
            luminance_std,
        "percentile_contrast":
            percentile_contrast,
        "local_context_contrast":
            local_context_contrast,
        "dark_pixel_fraction":
            dark_pixel_fraction,
        "saturated_pixel_fraction":
            saturated_pixel_fraction,
        "crop_width":
            right - left,
        "crop_height":
            bottom - top,
        "ring_mean_luminance":
            ring_mean,
    }


def enrich_raw_nuscenes(
    nusc: NuScenes,
    record: dict,
) -> None:
    sample_token = record.get(
        "sample_token"
    )

    instance_token = record.get(
        "instance_token"
    )

    record["raw_visibility_token"] = None
    record["raw_visibility_level"] = None
    record["num_lidar_pts"] = None
    record["num_radar_pts"] = None

    if (
        not sample_token
        or not instance_token
    ):
        return

    try:
        sample = nusc.get(
            "sample",
            sample_token,
        )
    except Exception:
        return

    annotation = None

    for annotation_token in sample["anns"]:
        candidate = nusc.get(
            "sample_annotation",
            annotation_token,
        )

        if (
            candidate.get(
                "instance_token"
            )
            == instance_token
        ):
            annotation = candidate
            break

    if annotation is None:
        return

    visibility_token = annotation.get(
        "visibility_token"
    )

    if visibility_token:
        visibility = nusc.get(
            "visibility",
            visibility_token,
        )

        record["raw_visibility_token"] = (
            visibility_token
        )

        record["raw_visibility_level"] = (
            visibility.get("level")
        )

    record["num_lidar_pts"] = (
        annotation.get("num_lidar_pts")
    )

    record["num_radar_pts"] = (
        annotation.get("num_radar_pts")
    )


def compute_all_features(
    records: list[dict],
    nusc: NuScenes,
) -> list[dict]:
    grouped_by_image = defaultdict(list)

    for record in records:
        grouped_by_image[
            record["filename"]
        ].append(record)

    output = []
    processed_images = 0

    for filename, image_records in (
        grouped_by_image.items()
    ):
        image_path = resolve_image(
            filename
        )

        if image_path is None:
            for record in image_records:
                failed = dict(record)
                failed["feature_error"] = (
                    "IMAGE_NOT_FOUND"
                )
                output.append(failed)

            continue

        try:
            image = Image.open(
                image_path
            ).convert("RGB")
        except Exception as exc:
            for record in image_records:
                failed = dict(record)
                failed["feature_error"] = (
                    f"IMAGE_OPEN_ERROR: {exc}"
                )
                output.append(failed)

            continue

        for record in image_records:
            enriched = dict(record)

            features = (
                compute_crop_features(
                    image,
                    record["bbox_2d"],
                )
            )

            if features is None:
                enriched["feature_error"] = (
                    "INVALID_CROP"
                )
            else:
                enriched.update(features)
                enriched["feature_error"] = None

            enrich_raw_nuscenes(
                nusc,
                enriched,
            )

            output.append(enriched)

        processed_images += 1

        if processed_images % 100 == 0:
            print(
                f"Processed "
                f"{processed_images}/"
                f"{len(grouped_by_image)} images"
            )

    return output


def descriptive_statistics(
    rows: list[dict],
) -> dict:
    statistics = {}

    features = (
        LOW_IS_RISKY_FEATURES
        + HIGH_IS_RISKY_FEATURES
    )

    for feature in features:
        values = np.asarray(
            [
                float(row[feature])
                for row in rows
                if isinstance(
                    row.get(feature),
                    (int, float),
                )
                and np.isfinite(
                    float(row[feature])
                )
            ],
            dtype=np.float64,
        )

        if values.size == 0:
            continue

        statistics[feature] = {
            "count":
                int(values.size),
            "mean":
                float(np.mean(values)),
            "standard_deviation":
                float(np.std(values)),
            "minimum":
                float(np.min(values)),
            "q1":
                float(
                    np.percentile(
                        values,
                        25,
                    )
                ),
            "median":
                float(
                    np.percentile(
                        values,
                        50,
                    )
                ),
            "q3":
                float(
                    np.percentile(
                        values,
                        75,
                    )
                ),
            "maximum":
                float(np.max(values)),
        }

    return statistics


def make_feature_index(
    rows: list[dict],
) -> dict:
    index = {}

    for row in rows:
        key = (
            row.get("filename"),
            row.get("instance_token")
            or row.get("state_id"),
        )

        index[key] = row

    return index


def automatic_report_index() -> dict:
    payload = load_json(
        AUTOMATIC_REPORT
    )

    return {
        report["audit_id"]: report
        for report in (
            payload.get("reports")
            or []
        )
        if report.get("audit_id")
    }


def calculate_risk(
    row: dict,
    distributions: dict,
    automatic: dict | None,
) -> dict:
    reasons = []
    score = 0

    for feature in LOW_IS_RISKY_FEATURES:
        value = row.get(feature)

        threshold = (
            distributions.get(
                feature,
                {},
            ).get("q1")
        )

        if (
            isinstance(value, (int, float))
            and isinstance(
                threshold,
                (int, float),
            )
            and float(value)
            < float(threshold)
        ):
            score += 1

            reasons.append({
                "reason":
                    f"{feature.upper()}_BELOW_Q1",
                "points": 1,
                "value":
                    float(value),
                "threshold":
                    float(threshold),
            })

    for feature in HIGH_IS_RISKY_FEATURES:
        value = row.get(feature)

        threshold = (
            distributions.get(
                feature,
                {},
            ).get("q3")
        )

        if (
            isinstance(value, (int, float))
            and isinstance(
                threshold,
                (int, float),
            )
            and float(value)
            > float(threshold)
        ):
            score += 1

            reasons.append({
                "reason":
                    f"{feature.upper()}_ABOVE_Q3",
                "points": 1,
                "value":
                    float(value),
                "threshold":
                    float(threshold),
            })

    raw_visibility = row.get(
        "raw_visibility_level"
    )

    if raw_visibility == "v0-40":
        score += 1

        reasons.append({
            "reason":
                "RAW_VISIBILITY_V0_40",
            "points": 1,
        })

    lidar_points = row.get(
        "num_lidar_pts"
    )

    radar_points = row.get(
        "num_radar_pts"
    )

    if (
        isinstance(lidar_points, int)
        and isinstance(radar_points, int)
        and lidar_points == 0
        and radar_points == 0
    ):
        score += 1

        reasons.append({
            "reason":
                "ZERO_LIDAR_AND_RADAR_SUPPORT",
            "points": 1,
        })

    if row.get("boundary_clipped"):
        score += 1

        reasons.append({
            "reason":
                "BOUNDARY_CLIPPED",
            "points": 1,
        })

    geometric_label = None

    if automatic:
        geometric_label = (
            automatic.get(
                "geometric_visibility_label"
            )
        )

    if (
        raw_visibility == "v0-40"
        and geometric_label
        in {
            "VISIBLE",
            "PARTIALLY_VISIBLE",
        }
    ):
        score += 1

        reasons.append({
            "reason":
                "RAW_GEOMETRIC_VISIBILITY_CONFLICT",
            "points": 1,
            "geometric_label":
                geometric_label,
        })

    return {
        "risk_score": score,
        "manual_review_required":
            score >= 4,
        "risk_reasons": reasons,
    }


def build_audit_evaluation(
    all_features: list[dict],
    distributions: dict,
    human_export_path: Path,
) -> list[dict]:
    manifest_rows = load_jsonl(
        AUDIT_MANIFEST
    )

    human_payload = load_json(
        human_export_path
    )

    human_reviews = (
        human_payload.get("reviews")
        or {}
    )

    automatic_by_id = (
        automatic_report_index()
    )

    feature_index = make_feature_index(
        all_features
    )

    evaluation = []

    for manifest in manifest_rows:
        audit_id = manifest["audit_id"]

        human = (
            human_reviews.get(audit_id)
            or {}
        )

        automatic = (
            automatic_by_id.get(audit_id)
            or {}
        )

        feature_key = (
            manifest.get("filename"),
            manifest.get("instance_token")
            or manifest.get("state_id"),
        )

        features = (
            feature_index.get(feature_key)
            or {}
        )

        human_visibility = (
            human.get("human_visibility")
            or None
        )

        automatic_visibility = (
            automatic.get(
                "geometric_visibility_label"
            )
            or None
        )

        high_risk_visibility_failure = (
            human_visibility
            in {
                "NOT_VISIBLE",
                "OUT_OF_VIEW",
            }
            and automatic_visibility
            in {
                "VISIBLE",
                "PARTIALLY_VISIBLE",
                "AMBIGUOUS",
            }
        )

        risk = calculate_risk(
            features,
            distributions,
            automatic,
        )

        evaluation.append({
            "audit_id": audit_id,
            "audit_index":
                manifest.get("audit_index"),
            "filename":
                manifest.get("filename"),
            "category":
                manifest.get("category"),
            "camera":
                manifest.get("camera"),
            "human_visibility":
                human_visibility,
            "automatic_visibility":
                automatic_visibility,
            "high_risk_visibility_failure":
                high_risk_visibility_failure,
            "human_failure_cause":
                human.get(
                    "failure_cause"
                ),
            "human_usable_for_answerable":
                human.get(
                    "usable_for_answerable"
                ),
            "reviewer_notes":
                human.get(
                    "reviewer_notes"
                ),
            "raw_visibility_level":
                features.get(
                    "raw_visibility_level"
                ),
            "pixel_height":
                features.get(
                    "pixel_height"
                ),
            "laplacian_variance":
                features.get(
                    "laplacian_variance"
                ),
            "tenengrad_score":
                features.get(
                    "tenengrad_score"
                ),
            "mean_luminance":
                features.get(
                    "mean_luminance"
                ),
            "luminance_std":
                features.get(
                    "luminance_std"
                ),
            "percentile_contrast":
                features.get(
                    "percentile_contrast"
                ),
            "local_context_contrast":
                features.get(
                    "local_context_contrast"
                ),
            "dark_pixel_fraction":
                features.get(
                    "dark_pixel_fraction"
                ),
            "saturated_pixel_fraction":
                features.get(
                    "saturated_pixel_fraction"
                ),
            "num_lidar_pts":
                features.get(
                    "num_lidar_pts"
                ),
            "num_radar_pts":
                features.get(
                    "num_radar_pts"
                ),
            "boundary_clipped":
                features.get(
                    "boundary_clipped"
                ),
            "foreground_overlap_fraction":
                automatic.get(
                    "foreground_overlap_fraction"
                ),
            "estimated_visible_fraction":
                automatic.get(
                    "estimated_visible_fraction"
                ),
            **risk,
        })

    return evaluation


def evaluation_summary(
    rows: list[dict],
) -> dict:
    human_labeled = [
        row
        for row in rows
        if row.get("human_visibility")
    ]

    comparable = [
        row
        for row in human_labeled
        if row.get(
            "automatic_visibility"
        )
    ]

    high_risk = [
        row
        for row in comparable
        if row[
            "high_risk_visibility_failure"
        ]
    ]

    flagged = [
        row
        for row in comparable
        if row[
            "manual_review_required"
        ]
    ]

    flagged_high_risk = [
        row
        for row in high_risk
        if row[
            "manual_review_required"
        ]
    ]

    missed_high_risk = [
        row
        for row in high_risk
        if not row[
            "manual_review_required"
        ]
    ]

    correctly_non_high_risk = [
        row
        for row in comparable
        if not row[
            "high_risk_visibility_failure"
        ]
    ]

    false_flags = [
        row
        for row in correctly_non_high_risk
        if row[
            "manual_review_required"
        ]
    ]

    risk_recall = (
        len(flagged_high_risk)
        / len(high_risk)
        if high_risk
        else None
    )

    manual_review_rate = (
        len(flagged)
        / len(comparable)
        if comparable
        else None
    )

    false_flag_rate = (
        len(false_flags)
        / len(
            correctly_non_high_risk
        )
        if correctly_non_high_risk
        else None
    )

    score_distribution = Counter(
        row["risk_score"]
        for row in comparable
    )

    reason_counts = Counter()

    for row in flagged:
        for reason in row[
            "risk_reasons"
        ]:
            reason_counts[
                reason["reason"]
            ] += 1

    return {
        "human_labeled_count":
            len(human_labeled),
        "comparable_count":
            len(comparable),
        "high_risk_failure_count":
            len(high_risk),
        "high_risk_flagged_count":
            len(flagged_high_risk),
        "high_risk_missed_count":
            len(missed_high_risk),
        "high_risk_recall":
            risk_recall,
        "manual_review_threshold": 4,
        "manual_review_count":
            len(flagged),
        "manual_review_rate":
            manual_review_rate,
        "false_flag_count":
            len(false_flags),
        "false_flag_rate":
            false_flag_rate,
        "risk_score_distribution":
            dict(
                sorted(
                    score_distribution.items()
                )
            ),
        "flag_reason_counts":
            dict(
                reason_counts.most_common()
            ),
        "flagged_high_risk_audit_ids": [
            row["audit_id"]
            for row in flagged_high_risk
        ],
        "missed_high_risk_audit_ids": [
            row["audit_id"]
            for row in missed_high_risk
        ],
        "all_flagged_audit_ids": [
            row["audit_id"]
            for row in flagged
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--human-export",
        type=Path,
        required=True,
        help=(
            "Path to "
            "driveanswer_layer3_visibility_"
            "audit_export.json"
        ),
    )

    parser.add_argument(
        "--reuse-features",
        action="store_true",
        help=(
            "Reuse previously computed "
            "all_404_graph_observation_features."
        ),
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    nusc = NuScenes(
        version="v1.0-mini",
        dataroot=str(NUSCENES_ROOT),
        verbose=False,
    )

    if (
        args.reuse_features
        and ALL_FEATURES_JSONL.exists()
    ):
        print(
            "Reusing previously computed "
            "features."
        )

        all_features = load_jsonl(
            ALL_FEATURES_JSONL
        )

    else:
        print(
            "Extracting unique observations "
            "from all 404 graphs..."
        )

        observations = (
            extract_observation_records()
        )

        print(
            "Unique camera observations:",
            len(observations),
        )

        print(
            "Computing image-quality "
            "features..."
        )

        all_features = (
            compute_all_features(
                observations,
                nusc,
            )
        )

        save_jsonl(
            ALL_FEATURES_JSONL,
            all_features,
        )

        print(
            "Wrote:",
            ALL_FEATURES_JSONL,
        )

    valid_feature_rows = [
        row
        for row in all_features
        if not row.get("feature_error")
    ]

    distributions = (
        descriptive_statistics(
            valid_feature_rows
        )
    )

    distribution_payload = {
        "graph_count":
            len(
                list(
                    GRAPH_DIR.glob(
                        "*.json"
                    )
                )
            ),
        "unique_observation_count":
            len(all_features),
        "valid_feature_count":
            len(valid_feature_rows),
        "failed_feature_count":
            len(all_features)
            - len(valid_feature_rows),
        "quartile_policy": {
            "low_is_risky": (
                "one point when value "
                "is below Q1"
            ),
            "high_is_risky": (
                "one point when value "
                "is above Q3"
            ),
            "manual_review_threshold":
                4,
        },
        "statistics":
            distributions,
    }

    DISTRIBUTION_JSON.write_text(
        json.dumps(
            distribution_payload,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    evaluation = (
        build_audit_evaluation(
            all_features,
            distributions,
            args.human_export,
        )
    )

    save_jsonl(
        AUDIT_EVALUATION_JSONL,
        evaluation,
    )

    summary = evaluation_summary(
        evaluation
    )

    summary["feature_distributions"] = (
        distributions
    )

    EVALUATION_SUMMARY_JSON.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print(
        json.dumps(
            {
                key: value
                for key, value
                in summary.items()
                if key
                != "feature_distributions"
            },
            indent=2,
        )
    )

    print()
    print("Wrote:")
    print(DISTRIBUTION_JSON)
    print(AUDIT_EVALUATION_JSONL)
    print(EVALUATION_SUMMARY_JSON)


if __name__ == "__main__":
    main()
