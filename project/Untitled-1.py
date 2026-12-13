#!/usr/bin/env python3

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


PROJECT_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

REVIEW_DIR = (
    PROJECT_ROOT / "DriveAnswer_Layer4_HTML_Review"
)

ASSETS_DIR = REVIEW_DIR / "assets"

OUTPUT_DIR = (
    PROJECT_ROOT / "meeting_figures_2026_08_03"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


OVERVIEW_CASES = [
    (
        "DEV_SPATIAL_RELATION_PRIMARY_01",
        "Spatial relation",
    ),
    (
        "DEV_MAP_RELATION_PRIMARY_01",
        "Map relation",
    ),
    (
        "DEV_CROSS_VIEW_RECOVERY_PRIMARY_01",
        "Cross-view recovery",
    ),
    (
        "DEV_RELATIVE_MOTION_PRIMARY_01",
        "Ego–target motion",
    ),
    (
        "DEV_PAIRWISE_DISTANCE_CHANGE_PRIMARY_02",
        "Pairwise distance",
    ),
    (
        "DEV_TEMPORAL_RELATION_PERSISTENCE_PRIMARY_02",
        "Relation persistence",
    ),
    (
        "DEV_TEMPORAL_RELATION_TRANSITION_PRIMARY_01",
        "Relation transition",
    ),
]


def find_case_images(case_id: str) -> list[Path]:
    images = sorted(
        path
        for path in ASSETS_DIR.glob(f"{case_id}__*")
        if path.suffix.lower() in {
            ".jpg",
            ".jpeg",
            ".png",
        }
    )

    if not images:
        raise FileNotFoundError(
            f"No overlay images found for {case_id}"
        )

    return images


def load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def select_representative_image(
    case_id: str,
) -> Path:
    images = find_case_images(case_id)

    if len(images) == 1:
        return images[0]

    return images[len(images) // 2]


def build_overview() -> None:
    figure = plt.figure(
        figsize=(15, 12),
        constrained_layout=True,
    )

    grid = figure.add_gridspec(
        3,
        6,
        height_ratios=[1, 1, 1],
    )

    positions = [
        (0, 0, 2),
        (0, 2, 2),
        (0, 4, 2),
        (1, 0, 3),
        (1, 3, 3),
        (2, 0, 3),
        (2, 3, 3),
    ]

    labels = [
        "(a)",
        "(b)",
        "(c)",
        "(d)",
        "(e)",
        "(f)",
        "(g)",
    ]

    for (
        case_id,
        title,
    ), (
        row,
        column,
        width,
    ), panel_label in zip(
        OVERVIEW_CASES,
        positions,
        labels,
    ):
        axis = figure.add_subplot(
            grid[
                row,
                column:column + width,
            ]
        )

        path = select_representative_image(
            case_id
        )

        axis.imshow(load_image(path))
        axis.set_title(
            f"{panel_label} {title}",
            fontsize=13,
            fontweight="bold",
        )
        axis.set_axis_off()

    output = (
        OUTPUT_DIR
        / "figure_layer4_family_overview.png"
    )

    figure.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)

    print("Wrote:", output)


def build_temporal_strip(
    case_id: str,
    subtitle: str,
    output_name: str,
) -> None:
    images = find_case_images(case_id)

    figure, axes = plt.subplots(
        1,
        len(images),
        figsize=(18, 4),
        constrained_layout=True,
    )

    if len(images) == 1:
        axes = [axes]

    for index, (
        axis,
        image_path,
    ) in enumerate(
        zip(axes, images),
        start=1,
    ):
        axis.imshow(load_image(image_path))
        axis.set_title(
            f"t{index}",
            fontsize=12,
        )
        axis.set_axis_off()

    figure.suptitle(
        subtitle,
        fontsize=15,
        fontweight="bold",
    )

    output = OUTPUT_DIR / output_name

    figure.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)

    print("Wrote:", output)


def build_sufficiency_contrast() -> None:
    accepted_case = (
        "DEV_PAIRWISE_DISTANCE_CHANGE_PRIMARY_02"
    )

    insufficient_case = (
        "DEV_RELATIVE_MOTION_PRIMARY_02"
    )

    accepted_images = find_case_images(
        accepted_case
    )

    insufficient_images = find_case_images(
        insufficient_case
    )

    accepted = accepted_images[
        len(accepted_images) // 2
    ]

    insufficient = insufficient_images[
        len(insufficient_images) // 2
    ]

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6),
        constrained_layout=True,
    )

    axes[0].imshow(load_image(accepted))
    axes[0].set_title(
        "(a) Evidence sufficient\n"
        "PAIRWISE_DISTANCE_DECREASING",
        fontsize=14,
        fontweight="bold",
    )
    axes[0].set_axis_off()

    axes[1].imshow(load_image(insufficient))
    axes[1].set_title(
        "(b) Evidence ambiguous\n"
        "Target not visually groundable → ABSTAIN",
        fontsize=14,
        fontweight="bold",
    )
    axes[1].set_axis_off()

    figure.suptitle(
        "World truth does not guarantee "
        "model-visible sufficiency",
        fontsize=16,
        fontweight="bold",
    )

    output = (
        OUTPUT_DIR
        / "figure_sufficient_vs_insufficient.png"
    )

    figure.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)

    print("Wrote:", output)


def build_review_chart() -> None:
    labels = [
        "Accepted",
        "Revise",
        "Rejected",
    ]

    values = [
        14,
        2,
        2,
    ]

    figure, axis = plt.subplots(
        figsize=(7, 4.5),
        constrained_layout=True,
    )

    bars = axis.bar(
        labels,
        values,
    )

    axis.set_ylabel("Cases")
    axis.set_title(
        "Human review outcomes "
        "(18 development cases)"
    )

    axis.set_ylim(0, 16)

    for bar, value in zip(
        bars,
        values,
    ):
        axis.text(
            bar.get_x()
            + bar.get_width() / 2,
            value + 0.3,
            f"{value}\n"
            f"({100 * value / 18:.1f}%)",
            ha="center",
            va="bottom",
        )

    output = (
        OUTPUT_DIR
        / "figure_review_outcomes.png"
    )

    figure.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)

    print("Wrote:", output)


def main() -> None:
    if not ASSETS_DIR.exists():
        raise FileNotFoundError(
            f"Missing overlay directory: "
            f"{ASSETS_DIR}"
        )

    build_overview()

    build_temporal_strip(
        case_id=(
            "DEV_TEMPORAL_RELATION_"
            "PERSISTENCE_PRIMARY_02"
        ),
        subtitle=(
            "Accepted five-frame same-camera "
            "temporal evidence"
        ),
        output_name=(
            "figure_successful_temporal_"
            "grounding.png"
        ),
    )

    build_sufficiency_contrast()
    build_review_chart()

    print()
    print(
        "All meeting figures written to:",
        OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()