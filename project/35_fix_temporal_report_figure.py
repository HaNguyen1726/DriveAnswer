#!/usr/bin/env python3

from __future__ import annotations

import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

NUSCENES_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes"
)

OUTPUT_DIR = ROOT / "report_figures_final"
OUTPUT_PATH = OUTPUT_DIR / "figure_temporal_recovery.png"

CANDIDATE_FILES = [
    ROOT
    / "DriveAnswer_Phase1_Temporal_Sequence_Review"
    / "temporal_sequence_review_candidates.jsonl",

    ROOT
    / "DriveAnswer_Phase1_Temporal_Sequence_Review"
    / "temporal_sequence_review_cases.jsonl",

    ROOT
    / "DriveAnswer_Temporal_Sequence_Review"
    / "temporal_sequence_review_candidates.jsonl",
]

CASES = [
    {
        "case_id":
            "L3AUDIT_2ca635d63b2aaa40__QF_RELATIVE_MOTION",
        "display_label":
            "Temporally recoverable",
        "caption": (
            "The five observations are chronological, come from the "
            "same camera, and preserve the target identity. Together, "
            "the frames provide sufficient evidence to answer the "
            "temporal question."
        ),
    },
    {
        "case_id":
            "L3AUDIT_d3bbc91fa64eefe3__QF_RELATIVE_MOTION",
        "display_label":
            "Not recoverable",
        "caption": (
            "The pedestrian remains too blurred to be visually "
            "resolved, and identity persistence is uncertain. "
            "The additional frames do not restore sufficient evidence."
        ),
    },
    {
        "case_id":
            "L3AUDIT_853c4ed9236d4c1b__QF_RELATIVE_MOTION",
        "display_label":
            "Abstain",
        "caption": (
            "Multiple visually similar silver cars make the intended "
            "referent ambiguous across the sequence. Because the target "
            "cannot be distinguished reliably, the correct behavior is "
            "to abstain."
        ),
    },
]


def load_font(size: int, bold: bool = False):
    candidates = []

    if bold:
        candidates.extend([
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ])
    else:
        candidates.extend([
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ])

    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            pass

    return ImageFont.load_default()


TITLE_FONT = load_font(30, bold=True)
ROW_FONT = load_font(24, bold=True)
CAPTION_FONT = load_font(18)
FRAME_FONT = load_font(17, bold=True)


def find_candidate_file() -> Path:
    for path in CANDIDATE_FILES:
        if path.exists():
            return path

    matches = list(
        ROOT.rglob("temporal_sequence_review_candidates.jsonl")
    )

    if matches:
        return matches[0]

    raise FileNotFoundError(
        "Could not find temporal_sequence_review_candidates.jsonl"
    )


def load_jsonl(path: Path) -> list[dict]:
    rows = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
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


def case_identifier(row: dict) -> str:
    return str(
        row.get("case_id")
        or row.get("id")
        or row.get("question_id")
        or ""
    )


def find_case(
    rows: list[dict],
    requested_case_id: str,
) -> dict:
    requested_base = requested_case_id.split("__")[0]

    for row in rows:
        row_id = case_identifier(row)

        if row_id == requested_case_id:
            return row

    for row in rows:
        row_id = case_identifier(row)

        if row_id.split("__")[0] == requested_base:
            return row

    raise KeyError(
        f"Could not find temporal case {requested_case_id}"
    )


def extract_frames(row: dict) -> list[dict]:
    frames = (
        row.get("frames")
        or row.get("temporal_frames")
        or row.get("sequence")
        or row.get("evidence")
        or []
    )

    if not isinstance(frames, list):
        raise RuntimeError(
            f"Frame collection is not a list for {case_identifier(row)}"
        )

    normalized = []

    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            continue

        nested = frame.get("frame")

        if isinstance(nested, dict):
            merged = dict(nested)
            merged.update(frame)
            frame = merged

        normalized.append(dict(frame))

    def sort_key(frame: dict):
        timestamp = frame.get("timestamp")

        if isinstance(timestamp, (int, float)):
            return float(timestamp)

        return float(
            frame.get("timestep_index")
            or frame.get("sequence_index")
            or frame.get("index")
            or 0
        )

    normalized.sort(key=sort_key)

    if len(normalized) < 5:
        raise RuntimeError(
            f"{case_identifier(row)} contains only "
            f"{len(normalized)} frame records."
        )

    return normalized[:5]


def possible_path_values(frame: dict) -> list[str]:
    values = []

    keys = [
        "overlay_path",
        "overlay_relative_path",
        "rendered_path",
        "image_path",
        "path",
        "filename",
        "source_filename",
    ]

    for key in keys:
        value = frame.get(key)

        if isinstance(value, str) and value:
            values.append(value)

    observations = frame.get("observations")

    if isinstance(observations, list):
        for observation in observations:
            if not isinstance(observation, dict):
                continue

            for key in keys:
                value = observation.get(key)

                if isinstance(value, str) and value:
                    values.append(value)

    return values


def resolve_frame_path(
    frame: dict,
    candidate_file: Path,
) -> Path:
    values = possible_path_values(frame)

    candidates = []

    for value in values:
        path = Path(value)

        if path.is_absolute():
            candidates.append(path)
        else:
            candidates.extend([
                candidate_file.parent / path,
                ROOT / path,
                NUSCENES_ROOT / path,
                NUSCENES_ROOT / "v1.0-mini" / path,
            ])

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()

    filename = None

    for value in values:
        if value.lower().endswith(
            (".jpg", ".jpeg", ".png", ".webp")
        ):
            filename = Path(value).name
            break

    if filename:
        matches = list(
            ROOT.rglob(filename)
        )

        if not matches:
            matches = list(
                NUSCENES_ROOT.rglob(filename)
            )

        if matches:
            return matches[0].resolve()

    raise FileNotFoundError(
        "Could not resolve a frame image from:\n"
        + json.dumps(frame, indent=2)
    )


def open_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def fit_image(
    image: Image.Image,
    target_width: int,
    target_height: int,
) -> Image.Image:
    image = image.copy()

    image.thumbnail(
        (target_width, target_height),
        Image.Resampling.LANCZOS,
    )

    canvas = Image.new(
        "RGB",
        (target_width, target_height),
        "white",
    )

    x = (target_width - image.width) // 2
    y = (target_height - image.height) // 2

    canvas.paste(image, (x, y))

    return canvas


def draw_centered(
    draw: ImageDraw.ImageDraw,
    text: str,
    center_x: int,
    y: int,
    font,
    fill="black",
):
    bounds = draw.textbbox(
        (0, 0),
        text,
        font=font,
    )

    width = bounds[2] - bounds[0]

    draw.text(
        (center_x - width // 2, y),
        text,
        font=font,
        fill=fill,
    )


def draw_wrapped_caption(
    draw: ImageDraw.ImageDraw,
    text: str,
    x: int,
    y: int,
    max_width: int,
):
    approximate_chars = max(
        30,
        int(max_width / 10),
    )

    lines = textwrap.wrap(
        text,
        width=approximate_chars,
    )

    for line_number, line in enumerate(lines):
        draw.text(
            (
                x,
                y + line_number * 24,
            ),
            line,
            fill="black",
            font=CAPTION_FONT,
        )


def build_figure(
    records: list[dict],
    candidate_file: Path,
):
    frame_width = 300
    frame_height = 205
    frame_gap = 10

    outer = 24
    title_height = 70
    row_heading_height = 42
    caption_height = 84
    row_gap = 25

    content_width = (
        5 * frame_width
        + 4 * frame_gap
    )

    row_height = (
        row_heading_height
        + frame_height
        + caption_height
    )

    canvas_width = (
        content_width
        + 2 * outer
    )

    canvas_height = (
        title_height
        + len(records) * row_height
        + (len(records) - 1) * row_gap
        + 2 * outer
    )

    canvas = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        "white",
    )

    draw = ImageDraw.Draw(canvas)

    draw_centered(
        draw,
        (
            "Temporal Evidence: Recoverable, "
            "Non-Recoverable, and Abstain"
        ),
        canvas_width // 2,
        18,
        TITLE_FONT,
    )

    y = title_height

    for row_index, item in enumerate(records):
        row = item["record"]
        frames = extract_frames(row)

        if len(frames) != 5:
            raise RuntimeError(
                f"{item['case_id']} did not produce exactly 5 frames."
            )

        draw.text(
            (outer, y),
            (
                f"({chr(97 + row_index)}) "
                f"{item['display_label']}"
            ),
            fill="black",
            font=ROW_FONT,
        )

        image_y = y + row_heading_height

        for frame_index, frame in enumerate(frames):
            path = resolve_frame_path(
                frame,
                candidate_file,
            )

            print(
                item["case_id"],
                f"T{frame_index + 1}:",
                path,
            )

            image = open_image(path)

            tile = fit_image(
                image,
                frame_width,
                frame_height,
            )

            x = outer + frame_index * (
                frame_width + frame_gap
            )

            canvas.paste(
                tile,
                (x, image_y),
            )

            draw.rectangle(
                (
                    x,
                    image_y,
                    x + frame_width - 1,
                    image_y + frame_height - 1,
                ),
                outline="black",
                width=1,
            )

            label = f"T{frame_index + 1}"

            label_bounds = draw.textbbox(
                (0, 0),
                label,
                font=FRAME_FONT,
            )

            label_width = (
                label_bounds[2]
                - label_bounds[0]
            )

            draw.rectangle(
                (
                    x + 5,
                    image_y + 5,
                    x + label_width + 17,
                    image_y + 31,
                ),
                fill="black",
            )

            draw.text(
                (
                    x + 11,
                    image_y + 7,
                ),
                label,
                fill="white",
                font=FRAME_FONT,
            )

        draw_wrapped_caption(
            draw,
            item["caption"],
            outer,
            image_y + frame_height + 12,
            content_width,
        )

        y += row_height + row_gap

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    canvas.save(
        OUTPUT_PATH,
        format="PNG",
    )

    print()
    print("Wrote:")
    print(OUTPUT_PATH)


def main():
    candidate_file = find_candidate_file()

    print("Candidate file:")
    print(candidate_file)
    print()

    rows = load_jsonl(candidate_file)

    records = []

    for item in CASES:
        record = find_case(
            rows,
            item["case_id"],
        )

        records.append({
            **item,
            "record": record,
        })

    build_figure(
        records,
        candidate_file,
    )


if __name__ == "__main__":
    main()
