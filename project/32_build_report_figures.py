#!/usr/bin/env python3

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math
import shutil


ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

OUTPUT_DIR = ROOT / "report_figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEARCH_DIRS = [
    ROOT
    / "DriveAnswer_Five_Family_Calibration_Review_v2"
    / "assets",

    ROOT
    / "DriveAnswer_Phase1_Temporal_Sequence_Review"
    / "assets",

    ROOT
    / "DriveAnswer_Missing_Three_Family_Review"
    / "assets",
]

# Replace these strings with full or partial case IDs from the HTML.
FIGURE_GROUPS = {
    "visibility_examples": [
        # Clear supported example
        "QF_SPATIAL_RELATION__near",

        # Ambiguous or insufficient example
        "QF_SPATIAL_RELATION__ahead_of",

        # Small, clipped, or occluded example
        "QF_MAP_RELATION__inside",
    ],

    "spatial_relation_contrast": [
        # Accepted spatial-relation case
        "QF_SPATIAL_RELATION__left_of",

        # Insufficient spatial-relation case
        "QF_SPATIAL_RELATION__ahead_of",
    ],

    "map_relation_contrast": [
        # Supported map-relation case
        "QF_MAP_RELATION__assigned_to_lane",

        # Difficult or abstention-oriented map case
        "QF_MAP_RELATION__near_map_element",
    ],

    "temporal_sequence": [
        # Replace with one exact temporal case ID.
        "L3AUDIT_2ca635d63b2aaa40",
    ],
}


def find_images(search_text: str) -> list[Path]:
    search_text = search_text.lower()
    matches = []

    for directory in SEARCH_DIRS:
        if not directory.exists():
            continue

        for path in directory.rglob("*"):
            if (
                path.is_file()
                and path.suffix.lower()
                in {".jpg", ".jpeg", ".png"}
                and search_text in path.name.lower()
            ):
                matches.append(path)

    return sorted(matches)


def load_font(size: int):
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]

    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue

    return ImageFont.load_default()


def fit_image(image: Image.Image, target_width: int) -> Image.Image:
    ratio = target_width / image.width
    target_height = max(1, int(image.height * ratio))

    return image.resize(
        (target_width, target_height),
        Image.Resampling.LANCZOS,
    )


def make_panel(
    image_paths: list[Path],
    output_path: Path,
    title: str,
    columns: int,
) -> None:
    if not image_paths:
        print(f"Skipping {title}: no images found")
        return

    images = [
        Image.open(path).convert("RGB")
        for path in image_paths
    ]

    tile_width = 600
    resized = [
        fit_image(image, tile_width)
        for image in images
    ]

    caption_height = 55
    title_height = 70
    gap = 16

    rows = math.ceil(len(resized) / columns)

    row_heights = []

    for row_index in range(rows):
        row_images = resized[
            row_index * columns:
            (row_index + 1) * columns
        ]

        row_heights.append(
            max(image.height for image in row_images)
            + caption_height
        )

    canvas_width = (
        columns * tile_width
        + (columns + 1) * gap
    )

    canvas_height = (
        title_height
        + sum(row_heights)
        + (rows + 1) * gap
    )

    canvas = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        "white",
    )

    draw = ImageDraw.Draw(canvas)
    title_font = load_font(30)
    caption_font = load_font(18)

    draw.text(
        (gap, 18),
        title,
        fill="black",
        font=title_font,
    )

    y = title_height + gap

    for row_index in range(rows):
        row_start = row_index * columns
        row_end = min(
            row_start + columns,
            len(resized),
        )

        row_images = resized[row_start:row_end]
        row_paths = image_paths[row_start:row_end]
        row_height = row_heights[row_index]

        for column_index, (image, path) in enumerate(
            zip(row_images, row_paths)
        ):
            x = gap + column_index * (
                tile_width + gap
            )

            canvas.paste(image, (x, y))

            caption = path.stem

            if len(caption) > 68:
                caption = caption[:65] + "..."

            draw.text(
                (
                    x,
                    y + image.height + 8,
                ),
                caption,
                fill="black",
                font=caption_font,
            )

        y += row_height + gap

    canvas.save(
        output_path,
        format="PNG",
    )

    print(f"Wrote {output_path}")


def main() -> None:
    selected = {}

    for figure_name, queries in FIGURE_GROUPS.items():
        figure_images = []

        for query in queries:
            matches = find_images(query)

            if not matches:
                print(
                    f"No image found for query: {query}"
                )
                continue

            # Temporal cases may have five images.
            if figure_name == "temporal_sequence":
                figure_images.extend(matches[:5])
            else:
                figure_images.append(matches[0])

        selected[figure_name] = figure_images

    make_panel(
        selected["visibility_examples"],
        OUTPUT_DIR / "visibility_rule_examples.png",
        "Visibility Rule Examples",
        columns=3,
    )

    make_panel(
        selected["spatial_relation_contrast"],
        OUTPUT_DIR / "spatial_relation_contrast.png",
        "Spatial Relation: Sufficient vs. Insufficient Evidence",
        columns=2,
    )

    make_panel(
        selected["map_relation_contrast"],
        OUTPUT_DIR / "map_relation_contrast.png",
        "Map Relation: Supported vs. Difficult Cases",
        columns=2,
    )

    make_panel(
        selected["temporal_sequence"],
        OUTPUT_DIR / "temporal_five_frame_sequence.png",
        "Five-Frame Same-Camera Temporal Evidence",
        columns=5,
    )

    print()
    print("Report figures:")
    for path in sorted(OUTPUT_DIR.glob("*.png")):
        print(path)


if __name__ == "__main__":
    main()
