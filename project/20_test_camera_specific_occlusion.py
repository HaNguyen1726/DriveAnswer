#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import BoxVisibility, view_points


PROJECT_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

NUSCENES_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/v1.0-mini"
)

AUDIT_DIR = (
    PROJECT_ROOT
    / "DriveAnswer_Layer3_Visibility_Audit"
)

MANIFEST = (
    AUDIT_DIR
    / "layer3_visibility_audit_manifest.jsonl"
)

OUTPUT_DIR = (
    AUDIT_DIR
    / "camera_specific_occlusion_test"
)


def load_jsonl(path: Path) -> list[dict]:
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


def convex_hull(
    points: np.ndarray,
) -> list[tuple[float, float]]:
    unique = sorted(
        set(
            (float(x), float(y))
            for x, y in points
        )
    )

    if len(unique) <= 1:
        return unique

    def cross(origin, point_a, point_b):
        return (
            (point_a[0] - origin[0])
            * (point_b[1] - origin[1])
            - (point_a[1] - origin[1])
            * (point_b[0] - origin[0])
        )

    lower = []

    for point in unique:
        while (
            len(lower) >= 2
            and cross(
                lower[-2],
                lower[-1],
                point,
            ) <= 0
        ):
            lower.pop()

        lower.append(point)

    upper = []

    for point in reversed(unique):
        while (
            len(upper) >= 2
            and cross(
                upper[-2],
                upper[-1],
                point,
            ) <= 0
        ):
            upper.pop()

        upper.append(point)

    return lower[:-1] + upper[:-1]


def clip_polygon(
    polygon: list[tuple[float, float]],
    width: int,
    height: int,
) -> list[tuple[float, float]]:
    def clip_edge(
        points,
        inside,
        intersection,
    ):
        if not points:
            return []

        output = []
        previous = points[-1]
        previous_inside = inside(previous)

        for current in points:
            current_inside = inside(current)

            if current_inside:
                if not previous_inside:
                    output.append(
                        intersection(
                            previous,
                            current,
                        )
                    )

                output.append(current)

            elif previous_inside:
                output.append(
                    intersection(
                        previous,
                        current,
                    )
                )

            previous = current
            previous_inside = current_inside

        return output

    points = polygon

    points = clip_edge(
        points,
        lambda point: point[0] >= 0,
        lambda a, b: (
            0.0,
            a[1]
            + (b[1] - a[1])
            * (0.0 - a[0])
            / (b[0] - a[0]),
        ),
    )

    points = clip_edge(
        points,
        lambda point: point[0] <= width - 1,
        lambda a, b: (
            float(width - 1),
            a[1]
            + (b[1] - a[1])
            * ((width - 1) - a[0])
            / (b[0] - a[0]),
        ),
    )

    points = clip_edge(
        points,
        lambda point: point[1] >= 0,
        lambda a, b: (
            a[0]
            + (b[0] - a[0])
            * (0.0 - a[1])
            / (b[1] - a[1]),
            0.0,
        ),
    )

    points = clip_edge(
        points,
        lambda point: point[1] <= height - 1,
        lambda a, b: (
            a[0]
            + (b[0] - a[0])
            * ((height - 1) - a[1])
            / (b[1] - a[1]),
            float(height - 1),
        ),
    )

    return points


def polygon_mask(
    polygon: list[tuple[float, float]],
    width: int,
    height: int,
) -> np.ndarray:
    mask = Image.new(
        "1",
        (width, height),
        0,
    )

    draw = ImageDraw.Draw(mask)

    draw.polygon(
        [
            (
                int(round(x)),
                int(round(y)),
            )
            for x, y in polygon
        ],
        fill=1,
    )

    return np.asarray(
        mask,
        dtype=bool,
    )


def project_box(
    box,
    intrinsic: np.ndarray,
    width: int,
    height: int,
):
    corners = box.corners()

    positive = corners[2, :] > 0.1

    if positive.sum() < 3:
        return None

    projected = view_points(
        corners[:, positive],
        intrinsic,
        normalize=True,
    )[:2, :].T

    polygon = convex_hull(projected)

    clipped_polygon = clip_polygon(
        polygon,
        width,
        height,
    )

    if len(clipped_polygon) < 3:
        return None

    depths = corners[2, positive]

    return {
        "polygon": polygon,
        "clipped_polygon":
            clipped_polygon,
        "median_depth_m":
            float(np.median(depths)),
        "min_depth_m":
            float(np.min(depths)),
    }


def draw_polygon(
    draw: ImageDraw.ImageDraw,
    polygon: list[tuple[float, float]],
    color: tuple[int, int, int],
    width: int = 4,
) -> None:
    if len(polygon) < 2:
        return

    points = [
        (
            int(round(x)),
            int(round(y)),
        )
        for x, y in polygon
    ]

    points.append(points[0])

    draw.line(
        points,
        fill=color,
        width=width,
    )


def get_font(size: int = 20):
    candidates = [
        "/System/Library/Fonts/"
        "Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]

    for candidate in candidates:
        try:
            return ImageFont.truetype(
                candidate,
                size,
            )
        except Exception:
            continue

    return ImageFont.load_default()


def category_name(
    nusc: NuScenes,
    annotation: dict,
) -> str:
    instance = nusc.get(
        "instance",
        annotation["instance_token"],
    )

    category = nusc.get(
        "category",
        instance["category_token"],
    )

    return category["name"]


def raw_visibility(
    nusc: NuScenes,
    annotation: dict,
) -> dict:
    return nusc.get(
        "visibility",
        annotation["visibility_token"],
    )


def analyze_case(
    nusc: NuScenes,
    manifest_row: dict,
) -> dict:
    sample = nusc.get(
        "sample",
        manifest_row["sample_token"],
    )

    sample_data_token = None

    for token in sample["data"].values():
        sample_data = nusc.get(
            "sample_data",
            token,
        )

        if (
            sample_data["filename"]
            == manifest_row["filename"]
        ):
            sample_data_token = token
            break

    if sample_data_token is None:
        raise RuntimeError(
            "Could not resolve sample_data token."
        )

    image_path, boxes, intrinsic = (
        nusc.get_sample_data(
            sample_data_token,
            box_vis_level=BoxVisibility.ANY,
        )
    )

    image = Image.open(
        image_path
    ).convert("RGB")

    image_width, image_height = image.size

    target_annotation = None

    for annotation_token in sample["anns"]:
        annotation = nusc.get(
            "sample_annotation",
            annotation_token,
        )

        if (
            annotation["instance_token"]
            == manifest_row["instance_token"]
        ):
            target_annotation = annotation
            break

    if target_annotation is None:
        raise RuntimeError(
            "Target annotation not found."
        )

    projected = []

    for box in boxes:
        projection = project_box(
            box,
            np.asarray(intrinsic),
            image_width,
            image_height,
        )

        if projection is None:
            continue

        annotation = nusc.get(
            "sample_annotation",
            box.token,
        )

        projected.append({
            "annotation_token":
                box.token,
            "instance_token":
                annotation["instance_token"],
            "category":
                category_name(
                    nusc,
                    annotation,
                ),
            **projection,
        })

    target = next(
        (
            item
            for item in projected
            if item["annotation_token"]
            == target_annotation["token"]
        ),
        None,
    )

    if target is None:
        raise RuntimeError(
            "Target box is not projectable."
        )

    target_mask = polygon_mask(
        target["clipped_polygon"],
        image_width,
        image_height,
    )

    target_pixels = int(
        target_mask.sum()
    )

    nearer_overlap_union = (
        np.zeros_like(
            target_mask,
            dtype=bool,
        )
    )

    overlapping_boxes = []

    for item in projected:
        if (
            item["annotation_token"]
            == target["annotation_token"]
        ):
            continue

        item_mask = polygon_mask(
            item["clipped_polygon"],
            image_width,
            image_height,
        )

        overlap_mask = np.logical_and(
            target_mask,
            item_mask,
        )

        overlap_pixels = int(
            overlap_mask.sum()
        )

        if overlap_pixels == 0:
            continue

        nearer = (
            item["median_depth_m"]
            < target["median_depth_m"]
            - 0.25
        )

        overlap_fraction = (
            overlap_pixels / target_pixels
            if target_pixels > 0
            else 0.0
        )

        overlapping_boxes.append({
            "annotation_token":
                item["annotation_token"],
            "instance_token":
                item["instance_token"],
            "category":
                item["category"],
            "median_depth_m":
                item["median_depth_m"],
            "depth_difference_m": (
                target["median_depth_m"]
                - item["median_depth_m"]
            ),
            "overlap_fraction_of_target":
                overlap_fraction,
            "is_nearer_than_target":
                nearer,
            "polygon":
                item["clipped_polygon"],
        })

        if nearer:
            nearer_overlap_union = (
                np.logical_or(
                    nearer_overlap_union,
                    overlap_mask,
                )
            )

    occluded_pixels = int(
        nearer_overlap_union.sum()
    )

    foreground_overlap_fraction = (
        occluded_pixels / target_pixels
        if target_pixels > 0
        else 0.0
    )

    estimated_visible_fraction = max(
        0.0,
        1.0
        - foreground_overlap_fraction,
    )

    if estimated_visible_fraction >= 0.60:
        geometric_label = "VISIBLE"

    elif estimated_visible_fraction >= 0.20:
        geometric_label = (
            "PARTIALLY_VISIBLE"
        )

    elif estimated_visible_fraction >= 0.05:
        geometric_label = "AMBIGUOUS"

    else:
        geometric_label = "NOT_VISIBLE"

    diagnostic = image.copy()
    draw = ImageDraw.Draw(diagnostic)
    label_font = get_font(20)

    draw_polygon(
        draw,
        target["clipped_polygon"],
        (255, 215, 0),
        width=5,
    )

    for item in overlapping_boxes:
        draw_polygon(
            draw,
            item["polygon"],
            (
                (255, 70, 70)
                if item[
                    "is_nearer_than_target"
                ]
                else (80, 160, 255)
            ),
            width=3,
        )

    raw_visibility_record = (
        raw_visibility(
            nusc,
            target_annotation,
        )
    )

    lines = [
        (
            f"Audit: "
            f"{manifest_row['audit_id']}"
        ),
        (
            f"Target: "
            f"{manifest_row['category']}"
        ),
        (
            "Raw visibility: "
            f"{raw_visibility_record['level']}"
        ),
        (
            "Target depth: "
            f"{target['median_depth_m']:.2f} m"
        ),
        (
            "Foreground overlap: "
            f"{foreground_overlap_fraction:.3f}"
        ),
        (
            "Estimated visible fraction: "
            f"{estimated_visible_fraction:.3f}"
        ),
        (
            "Geometric label: "
            f"{geometric_label}"
        ),
        (
            "Yellow=target, "
            "Red=nearer overlap, "
            "Blue=farther overlap"
        ),
    ]

    text = "\n".join(lines)

    text_box = (
        draw.multiline_textbbox(
            (12, 12),
            text,
            font=label_font,
            spacing=4,
        )
    )

    draw.rectangle(
        text_box,
        fill=(0, 0, 0),
    )

    draw.multiline_text(
        (12, 12),
        text,
        fill=(255, 255, 255),
        font=label_font,
        spacing=4,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_image = (
        OUTPUT_DIR
        / (
            f"{manifest_row['audit_id']}"
            "__occlusion_test.jpg"
        )
    )

    diagnostic.save(
        output_image,
        quality=94,
    )

    return {
        "audit_id":
            manifest_row["audit_id"],
        "image_path":
            str(image_path),
        "diagnostic_overlay":
            str(output_image),
        "target": {
            "annotation_token":
                target_annotation["token"],
            "instance_token":
                target_annotation[
                    "instance_token"
                ],
            "category":
                manifest_row["category"],
            "raw_visibility":
                raw_visibility_record,
            "num_lidar_pts":
                target_annotation.get(
                    "num_lidar_pts"
                ),
            "num_radar_pts":
                target_annotation.get(
                    "num_radar_pts"
                ),
            "median_depth_m":
                target["median_depth_m"],
            "projected_area_pixels":
                target_pixels,
            "camera":
                manifest_row.get("camera"),
            "pixel_height":
                manifest_row.get(
                    "pixel_height"
                ),
            "metadata_visibility":
                manifest_row.get(
                    "metadata_visibility"
                ),
        },
        "overlapping_boxes": sorted(
            overlapping_boxes,
            key=lambda item: (
                not item[
                    "is_nearer_than_target"
                ],
                -item[
                    "overlap_fraction_of_target"
                ],
            ),
        ),
        "foreground_overlap_fraction":
            foreground_overlap_fraction,
        "estimated_visible_fraction":
            estimated_visible_fraction,
        "geometric_visibility_label":
            geometric_label,
        "limitations": [
            (
                "Uses projected 3D-box "
                "polygons, not exact masks."
            ),
            (
                "Only detects occlusion from "
                "annotated objects."
            ),
            (
                "Does not detect glare, "
                "darkness, blur, vegetation, "
                "or unannotated structures."
            ),
            (
                "Loose 3D boxes may "
                "overestimate overlap."
            ),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--audit-id",
        action="append",
        dest="audit_ids",
        help=(
            "Optional audit ID. Repeat this "
            "argument to process selected cases. "
            "If omitted, all manifest cases "
            "are processed."
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Optional limit for testing. "
            "Ignored when explicit audit IDs "
            "are supplied."
        ),
    )

    args = parser.parse_args()

    manifest_rows = load_jsonl(MANIFEST)

    manifest_by_id = {
        row["audit_id"]: row
        for row in manifest_rows
    }

    if args.audit_ids:
        audit_ids = args.audit_ids
    else:
        audit_ids = list(
            manifest_by_id.keys()
        )

        if args.limit is not None:
            audit_ids = audit_ids[
                :args.limit
            ]

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    nusc = NuScenes(
        version="v1.0-mini",
        dataroot=str(NUSCENES_ROOT),
        verbose=False,
    )

    reports = []
    success_count = 0
    failure_count = 0

    for index, audit_id in enumerate(
        audit_ids,
        start=1,
    ):
        row = manifest_by_id.get(
            audit_id
        )

        if row is None:
            reports.append({
                "audit_id": audit_id,
                "error":
                    "AUDIT_ID_NOT_FOUND",
            })

            failure_count += 1
            continue

        try:
            report = analyze_case(
                nusc,
                row,
            )

            reports.append(report)
            success_count += 1

            print(
                f"[{index}/{len(audit_ids)}] "
                f"{audit_id} -> "
                f"{report['geometric_visibility_label']} "
                f"(visible_fraction="
                f"{report['estimated_visible_fraction']:.3f})"
            )

        except Exception as exc:
            reports.append({
                "audit_id": audit_id,
                "error": str(exc),
            })

            failure_count += 1

            print(
                f"[{index}/{len(audit_ids)}] "
                f"{audit_id} ERROR: {exc}"
            )

    output_json = (
        OUTPUT_DIR
        / (
            "camera_specific_occlusion_"
            "all_report.json"
        )
    )

    summary = {
        "requested_count":
            len(audit_ids),
        "success_count":
            success_count,
        "failure_count":
            failure_count,
        "reports":
            reports,
    }

    output_json.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("Completed.")
    print("Success:", success_count)
    print("Failures:", failure_count)
    print("Wrote:", output_json)


if __name__ == "__main__":
    main()
