#!/usr/bin/env python3

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

NUSCENES_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/v1.0-mini"
)

AUDIT_DIR = (
    PROJECT_ROOT / "DriveAnswer_Layer3_Visibility_Audit"
)

MANIFEST = (
    AUDIT_DIR / "layer3_visibility_audit_manifest.jsonl"
)

OUTPUT_JSONL = (
    AUDIT_DIR / "layer3_metadata_image_alignment_report.jsonl"
)

OUTPUT_SUMMARY = (
    AUDIT_DIR / "layer3_metadata_image_alignment_summary.json"
)

CAMERAS = {
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
}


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


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(
                json.dumps(row, ensure_ascii=False)
                + "\n"
            )


def resolve_image(filename: str | None) -> Path | None:
    if not filename:
        return None

    candidate = Path(filename)

    paths = [
        candidate,
        NUSCENES_ROOT / candidate,
        NUSCENES_ROOT.parent / candidate,
        PROJECT_ROOT / candidate,
    ]

    for path in paths:
        if path.exists():
            return path

    return None


def camera_from_filename(filename: str | None) -> str | None:
    if not filename:
        return None

    for camera in CAMERAS:
        if (
            f"/{camera}/" in filename
            or f"__{camera}__" in filename
        ):
            return camera

    return None


def timestamp_from_filename(
    filename: str | None,
) -> int | None:
    if not filename:
        return None

    match = re.search(
        r"__(\d+)\.(?:jpg|jpeg|png)$",
        filename,
        re.IGNORECASE,
    )

    return int(match.group(1)) if match else None


def valid_bbox(bbox) -> bool:
    return (
        isinstance(bbox, list)
        and len(bbox) == 4
        and all(
            isinstance(value, (int, float))
            for value in bbox
        )
    )


def check_record(row: dict) -> dict:
    filename = row.get("filename")
    image_path = resolve_image(filename)

    stored_camera = row.get("camera")
    filename_camera = camera_from_filename(filename)

    stored_timestamp = row.get("timestamp")
    filename_timestamp = timestamp_from_filename(
        filename
    )

    bbox = row.get("bbox_2d")

    checks = {
        "image_exists": image_path is not None,
        "camera_matches_filename": (
            stored_camera == filename_camera
        ),
        "timestamp_matches_filename": (
            stored_timestamp == filename_timestamp
        ),
        "bbox_format_valid": valid_bbox(bbox),
        "bbox_intersects_image": False,
        "bbox_fully_inside_image": False,
        "stored_pixel_size_matches_bbox": False,
    }

    image_width = None
    image_height = None
    derived_pixel_width = None
    derived_pixel_height = None

    if image_path is not None:
        with Image.open(image_path) as image:
            image_width, image_height = image.size

    if valid_bbox(bbox):
        x1, y1, x2, y2 = [
            float(value)
            for value in bbox
        ]

        derived_pixel_width = max(
            0.0,
            x2 - x1,
        )

        derived_pixel_height = max(
            0.0,
            y2 - y1,
        )

        if (
            image_width is not None
            and image_height is not None
        ):
            intersection_width = max(
                0.0,
                min(x2, image_width)
                - max(x1, 0.0),
            )

            intersection_height = max(
                0.0,
                min(y2, image_height)
                - max(y1, 0.0),
            )

            checks["bbox_intersects_image"] = (
                intersection_width > 0
                and intersection_height > 0
            )

            checks["bbox_fully_inside_image"] = (
                0 <= x1 < x2 <= image_width
                and 0 <= y1 < y2 <= image_height
            )

        stored_width = row.get("pixel_width")
        stored_height = row.get("pixel_height")

        if (
            isinstance(stored_width, (int, float))
            and isinstance(
                stored_height,
                (int, float),
            )
        ):
            checks[
                "stored_pixel_size_matches_bbox"
            ] = (
                abs(
                    float(stored_width)
                    - derived_pixel_width
                ) < 1e-3
                and abs(
                    float(stored_height)
                    - derived_pixel_height
                ) < 1e-3
            )

    structural_checks = [
        "image_exists",
        "camera_matches_filename",
        "timestamp_matches_filename",
        "bbox_format_valid",
        "bbox_intersects_image",
        "stored_pixel_size_matches_bbox",
    ]

    alignment_valid = all(
        checks[name]
        for name in structural_checks
    )

    return {
        "audit_id": row.get("audit_id"),
        "graph_id": row.get("graph_id"),
        "state_id": row.get("state_id"),
        "frame_id": row.get("frame_id"),
        "filename": filename,
        "resolved_image_path": (
            str(image_path)
            if image_path is not None
            else None
        ),
        "stored_camera": stored_camera,
        "filename_camera": filename_camera,
        "stored_timestamp": stored_timestamp,
        "filename_timestamp":
            filename_timestamp,
        "image_width": image_width,
        "image_height": image_height,
        "bbox_2d": bbox,
        "stored_pixel_width":
            row.get("pixel_width"),
        "stored_pixel_height":
            row.get("pixel_height"),
        "derived_pixel_width":
            derived_pixel_width,
        "derived_pixel_height":
            derived_pixel_height,
        "visible_fraction_estimate":
            row.get(
                "visible_fraction_estimate"
            ),
        "boundary_clipped":
            row.get("boundary_clipped"),
        "checks": checks,
        "metadata_image_alignment_valid":
            alignment_valid,
    }


def main() -> None:
    rows = load_jsonl(MANIFEST)

    reports = [
        check_record(row)
        for row in rows
    ]

    write_jsonl(
        OUTPUT_JSONL,
        reports,
    )

    failed_checks = Counter()

    for report in reports:
        for check_name, passed in (
            report["checks"].items()
        ):
            if not passed:
                failed_checks[check_name] += 1

    invalid = [
        report
        for report in reports
        if not report[
            "metadata_image_alignment_valid"
        ]
    ]

    suspicious_visibility = [
        report
        for report in reports
        if (
            report.get(
                "visible_fraction_estimate"
            ) == 1.0
            and report.get(
                "metadata_image_alignment_valid"
            )
        )
    ]

    summary = {
        "total_records": len(reports),
        "alignment_valid_count": (
            len(reports) - len(invalid)
        ),
        "alignment_invalid_count":
            len(invalid),
        "failed_check_counts":
            dict(failed_checks),
        "records_with_visible_fraction_1":
            sum(
                report.get(
                    "visible_fraction_estimate"
                ) == 1.0
                for report in reports
            ),
        "structurally_valid_records_with_visible_fraction_1":
            len(suspicious_visibility),
        "important_interpretation": (
            "A structurally valid image/box match "
            "does not validate visible_fraction_estimate. "
            "A value of 1.0 may only mean that the projected "
            "box lies inside the image, not that the object "
            "is unoccluded in the RGB image."
        ),
        "invalid_audit_ids": [
            report["audit_id"]
            for report in invalid
        ],
    }

    OUTPUT_SUMMARY.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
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


if __name__ == "__main__":
    main()
