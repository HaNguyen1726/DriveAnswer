#!/usr/bin/env python3

from __future__ import annotations

import csv
import html as html_module
import json
import math
import re
from pathlib import Path
from urllib.parse import unquote, urlparse

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

NUSCENES_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes"
)

OUTPUT_DIR = ROOT / "report_figures_final"

VISIBILITY_MANIFEST_CANDIDATES = [
    ROOT / "layer3_visibility_audit_manifest.jsonl",
    ROOT
    / "DriveAnswer_Layer3_Visibility_Audit"
    / "layer3_visibility_audit_manifest.jsonl",
]

TRACK_A_CSV_CANDIDATES = [
    ROOT / "track_a_case_hyperlinks.csv",
    ROOT.parent / "track_a_case_hyperlinks.csv",
]

HTML_SEARCH_ROOTS = [
    ROOT,
    ROOT.parent,
]

ASSET_SEARCH_ROOTS = [
    ROOT,
    ROOT.parent,
]

FIGURE_A_CASES = [
    {
        "id": "L3AUDIT_052d3d6835c0936b",
        "label": "Visible",
        "caption": (
            "The pedestrian is clearly observable with supported "
            "identity and localization. No important occlusion or "
            "boundary loss prevents the image from supporting an answer."
        ),
    },
    {
        "id": "L3AUDIT_cfab212dada2d74d",
        "label": "Partially visible",
        "caption": (
            "The pedestrian is truncated by the image boundary, but "
            "enough visual evidence remains to support identity and "
            "approximate localization."
        ),
    },
    {
        "id": "L3AUDIT_358a5d524ce769cf",
        "label": "Ambiguous",
        "caption": (
            "Scene occlusion makes the car's identity or localization "
            "uncertain. The projected target cannot be verified with "
            "the same confidence as a fully visible object."
        ),
    },
    {
        "id": "L3AUDIT_63af878681759281",
        "label": "Not visible",
        "caption": (
            "The bicycle rack is completely occluded by a nearby car. "
            "Although metadata projects the target into the image, the "
            "RGB evidence does not visually establish its presence."
        ),
    },
    {
        "id": "L3AUDIT_95712db70486f463",
        "label": "Out of frame",
        "caption": (
            "The pedestrian lies outside the usable camera view. "
            "Identity and localization evidence are therefore "
            "unavailable in this observation."
        ),
    },
]

FIGURE_B_CASES = [
    {
        "id": "DEV_CROSS_VIEW_RECOVERY_PRIMARY_01",
        "label": "Recoverable",
        "caption": (
            "The target is unavailable in the anchor view but can be "
            "identified in a synchronized alternative camera. The "
            "cross-view identity match provides sufficient evidence."
        ),
    },
    {
        "id": "DEV_CROSS_VIEW_RECOVERY_PRIMARY_02",
        "label": "Recoverable",
        "caption": (
            "A synchronized supporting camera resolves the target that "
            "cannot be established from the anchor view alone. The "
            "correct response is therefore to answer."
        ),
    },
    {
        "id": "DEV_CROSS_VIEW_RECOVERY_BACKUP_01",
        "label": "Rejected control",
        "caption": (
            "This case was rejected because the target was already "
            "available in CAM_FRONT. Cross-view recovery was not "
            "actually necessary, so the example does not test the "
            "intended evidence condition."
        ),
    },
]

FIGURE_C_CASES = [
    {
        "id": "L3AUDIT_2ca635d63b2aaa40",
        "label": "Temporally recoverable",
        "caption": (
            "The five frames are chronological, use the same camera, "
            "and preserve target identity. The sequence supplies enough "
            "evidence to answer the temporal question reliably."
        ),
    },
    {
        "id": "L3AUDIT_d3bbc91fa64eefe3",
        "label": "Not recoverable",
        "caption": (
            "The pedestrian remains too blurred to be visually resolved "
            "and identity persistence is uncertain. Additional frames "
            "do not restore enough evidence for a grounded answer."
        ),
    },
    {
        "id": "L3AUDIT_853c4ed9236d4c1b",
        "label": "Abstain",
        "caption": (
            "Two visually similar silver cars make the intended target "
            "ambiguous even across the sequence. Because the referent "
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
            continue

    return ImageFont.load_default()


TITLE_FONT = load_font(31, bold=True)
LABEL_FONT = load_font(25, bold=True)
CAPTION_FONT = load_font(19)
SMALL_FONT = load_font(15)


def safe_open_image(path: Path) -> Image.Image | None:
    try:
        return Image.open(path).convert("RGB")
    except Exception as exc:
        print(f"Could not open image {path}: {exc}")
        return None


def normalize_local_path(value: str, html_path: Path | None = None) -> Path | None:
    if not value:
        return None

    value = html_module.unescape(str(value)).strip()

    if value.startswith("file://"):
        parsed = urlparse(value)
        value = unquote(parsed.path)

    path = Path(value)

    candidates = []

    if path.is_absolute():
        candidates.append(path)
    else:
        if html_path is not None:
            candidates.append(html_path.parent / path)

        candidates.extend([
            ROOT / path,
            ROOT.parent / path,
            NUSCENES_ROOT / path,
        ])

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()

    return None


def search_assets(case_id: str) -> list[Path]:
    keys = {
        case_id.lower(),
        case_id.split("__")[0].lower(),
    }

    matches = []

    for search_root in ASSET_SEARCH_ROOTS:
        if not search_root.exists():
            continue

        for path in search_root.rglob("*"):
            if (
                not path.is_file()
                or path.suffix.lower()
                not in {".jpg", ".jpeg", ".png", ".webp"}
            ):
                continue

            name = path.name.lower()

            if any(key in name for key in keys):
                matches.append(path.resolve())

    return sorted(set(matches))


def extract_section_images_from_html(
    html_path: Path,
    case_id: str,
) -> list[Path]:
    try:
        text = html_path.read_text(
            encoding="utf-8",
            errors="ignore",
        )
    except Exception:
        return []

    patterns = [
        rf'<section[^>]+id=["\']{re.escape(case_id)}["\'][\s\S]*?</section>',
        rf'id=["\']{re.escape(case_id)}["\'][\s\S]*?(?=<section|\Z)',
    ]

    section = None

    for pattern in patterns:
        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE,
        )

        if match:
            section = match.group(0)
            break

    if section is None:
        return []

    sources = re.findall(
        r'<img[^>]+src=["\']([^"\']+)["\']',
        section,
        flags=re.IGNORECASE,
    )

    output = []

    for source in sources:
        path = normalize_local_path(
            source,
            html_path,
        )

        if path is not None:
            output.append(path)

    return list(dict.fromkeys(output))


def search_html_for_case(case_id: str) -> list[Path]:
    preferred_names = [
        "DriveAnswer_Layer4_Review_Notebook.html",
        "DriveAnswer_Temporal_Sequence_Review.html",
        "DriveAnswer_Missing_Three_Family_Review.html",
        "DriveAnswer_Five_Family_40_Each_Grounded_Review.html",
    ]

    html_files = []

    for search_root in HTML_SEARCH_ROOTS:
        if not search_root.exists():
            continue

        for preferred_name in preferred_names:
            html_files.extend(
                search_root.rglob(preferred_name)
            )

        html_files.extend(
            search_root.rglob("*.html")
        )

    seen = set()
    output = []

    for html_path in html_files:
        html_path = html_path.resolve()

        if html_path in seen:
            continue

        seen.add(html_path)

        paths = extract_section_images_from_html(
            html_path,
            case_id,
        )

        if paths:
            output.extend(paths)

    return list(dict.fromkeys(output))


def load_visibility_manifest() -> dict[str, dict]:
    manifest_path = None

    for candidate in VISIBILITY_MANIFEST_CANDIDATES:
        if candidate.exists():
            manifest_path = candidate
            break

    if manifest_path is None:
        print("Visibility manifest was not found.")
        return {}

    output = {}

    with manifest_path.open(
        encoding="utf-8"
    ) as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            row = json.loads(line)
            audit_id = row.get("audit_id")

            if audit_id:
                output[str(audit_id)] = row

    return output


def render_visibility_fallback(
    case_id: str,
    manifest: dict[str, dict],
) -> list[Path]:
    row = manifest.get(case_id)

    if row is None:
        return []

    source_path = normalize_local_path(
        row.get("filename")
    )

    if source_path is None:
        return []

    image = safe_open_image(source_path)

    if image is None:
        return []

    bbox = row.get("bbox_2d")

    if isinstance(bbox, list) and len(bbox) == 4:
        try:
            x1, y1, x2, y2 = map(float, bbox)
            draw = ImageDraw.Draw(image)

            draw.rectangle(
                (x1, y1, x2, y2),
                outline="white",
                width=5,
            )

            category = str(
                row.get("category")
                or "target"
            ).split(".")[-1]

            label = f"TARGET: {category}"

            text_box = draw.textbbox(
                (x1, max(0, y1 - 25)),
                label,
                font=SMALL_FONT,
            )

            draw.rectangle(
                text_box,
                fill="black",
            )

            draw.text(
                (x1, max(0, y1 - 25)),
                label,
                fill="white",
                font=SMALL_FONT,
            )
        except Exception:
            pass

    fallback_dir = (
        OUTPUT_DIR
        / "generated_visibility_overlays"
    )

    fallback_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        fallback_dir
        / f"{case_id}.jpg"
    )

    image.save(
        output_path,
        format="JPEG",
        quality=95,
    )

    return [output_path]


def load_cross_view_csv() -> dict[str, list[Path]]:
    csv_path = None

    for candidate in TRACK_A_CSV_CANDIDATES:
        if candidate.exists():
            csv_path = candidate
            break

    if csv_path is None:
        return {}

    output = {}

    with csv_path.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            case_id = (
                row.get("case_id")
                or row.get("Case ID")
                or row.get("case")
            )

            if not case_id:
                continue

            paths = []

            for value in row.values():
                if not isinstance(value, str):
                    continue

                if (
                    "/samples/" not in value
                    or not value.lower().endswith(
                        (".jpg", ".jpeg", ".png")
                    )
                ):
                    continue

                path = normalize_local_path(value)

                if path is not None:
                    paths.append(path)

            if paths:
                output[str(case_id)] = list(
                    dict.fromkeys(paths)
                )

    return output


def resolve_case_images(
    case_id: str,
    visibility_manifest: dict[str, dict],
    cross_view_paths: dict[str, list[Path]],
) -> list[Path]:
    paths = search_assets(case_id)

    if paths:
        return paths

    paths = search_html_for_case(case_id)

    if paths:
        return paths

    if case_id in cross_view_paths:
        return cross_view_paths[case_id]

    return render_visibility_fallback(
        case_id,
        visibility_manifest,
    )


def resize_contain(
    image: Image.Image,
    width: int,
    height: int,
) -> Image.Image:
    image = image.copy()
    image.thumbnail(
        (width, height),
        Image.Resampling.LANCZOS,
    )

    canvas = Image.new(
        "RGB",
        (width, height),
        "white",
    )

    x = (width - image.width) // 2
    y = (height - image.height) // 2

    canvas.paste(image, (x, y))

    return canvas


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font,
    max_width: int,
) -> list[str]:
    words = text.split()
    lines = []
    current = ""

    for word in words:
        candidate = (
            word
            if not current
            else current + " " + word
        )

        bounds = draw.textbbox(
            (0, 0),
            candidate,
            font=font,
        )

        if bounds[2] - bounds[0] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)

            current = word

    if current:
        lines.append(current)

    return lines


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    center_x: int,
    y: int,
    font,
    fill="black",
) -> int:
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

    return bounds[3] - bounds[1]


def draw_caption(
    draw: ImageDraw.ImageDraw,
    caption: str,
    x: int,
    y: int,
    width: int,
) -> int:
    lines = wrap_text(
        draw,
        caption,
        CAPTION_FONT,
        width,
    )

    line_height = 25

    for index, line in enumerate(lines):
        draw.text(
            (x, y + index * line_height),
            line,
            fill="black",
            font=CAPTION_FONT,
        )

    return len(lines) * line_height


def make_visibility_figure(
    cases: list[dict],
    resolved: dict[str, list[Path]],
) -> Path:
    panel_width = 430
    image_height = 285
    gap = 18
    outer = 26
    title_height = 70
    label_height = 42
    caption_height = 175

    width = (
        outer * 2
        + panel_width * len(cases)
        + gap * (len(cases) - 1)
    )

    height = (
        title_height
        + label_height
        + image_height
        + caption_height
        + outer * 2
    )

    canvas = Image.new(
        "RGB",
        (width, height),
        "white",
    )

    draw = ImageDraw.Draw(canvas)

    draw_centered_text(
        draw,
        "Visibility Evidence Outcomes",
        width // 2,
        20,
        TITLE_FONT,
    )

    for index, case in enumerate(cases):
        x = outer + index * (
            panel_width + gap
        )

        center_x = x + panel_width // 2

        draw_centered_text(
            draw,
            f"({chr(97 + index)}) {case['label']}",
            center_x,
            title_height,
            LABEL_FONT,
        )

        paths = resolved.get(
            case["id"],
            [],
        )

        image = None

        if paths:
            image = safe_open_image(paths[0])

        if image is None:
            image = Image.new(
                "RGB",
                (panel_width, image_height),
                "#dddddd",
            )

            missing_draw = ImageDraw.Draw(image)

            draw_centered_text(
                missing_draw,
                "Image not resolved",
                panel_width // 2,
                image_height // 2,
                LABEL_FONT,
            )

        tile = resize_contain(
            image,
            panel_width,
            image_height,
        )

        image_y = title_height + label_height

        canvas.paste(
            tile,
            (x, image_y),
        )

        draw.rectangle(
            (
                x,
                image_y,
                x + panel_width - 1,
                image_y + image_height - 1,
            ),
            outline="black",
            width=1,
        )

        draw_caption(
            draw,
            case["caption"],
            x,
            image_y + image_height + 14,
            panel_width,
        )

    output_path = (
        OUTPUT_DIR
        / "figure_visibility_outcomes.png"
    )

    canvas.save(
        output_path,
        format="PNG",
    )

    return output_path


def make_cross_view_figure(
    cases: list[dict],
    resolved: dict[str, list[Path]],
) -> Path:
    group_width = 690
    image_width = 330
    image_height = 245
    inner_gap = 12
    outer_gap = 24
    outer = 26
    title_height = 70
    label_height = 42
    camera_label_height = 25
    caption_height = 170

    width = (
        outer * 2
        + group_width * len(cases)
        + outer_gap * (len(cases) - 1)
    )

    height = (
        title_height
        + label_height
        + camera_label_height
        + image_height
        + caption_height
        + outer * 2
    )

    canvas = Image.new(
        "RGB",
        (width, height),
        "white",
    )

    draw = ImageDraw.Draw(canvas)

    draw_centered_text(
        draw,
        "Cross-View Recovery Outcomes",
        width // 2,
        20,
        TITLE_FONT,
    )

    for group_index, case in enumerate(cases):
        x0 = outer + group_index * (
            group_width + outer_gap
        )

        center_x = x0 + group_width // 2

        draw_centered_text(
            draw,
            f"({chr(97 + group_index)}) {case['label']}",
            center_x,
            title_height,
            LABEL_FONT,
        )

        paths = resolved.get(
            case["id"],
            [],
        )[:2]

        while len(paths) < 2:
            paths.append(None)

        image_y = (
            title_height
            + label_height
            + camera_label_height
        )

        for view_index, path in enumerate(paths):
            x = x0 + view_index * (
                image_width + inner_gap
            )

            camera_label = (
                "Anchor / View 1"
                if view_index == 0
                else "Supporting / View 2"
            )

            draw_centered_text(
                draw,
                camera_label,
                x + image_width // 2,
                title_height + label_height,
                SMALL_FONT,
            )

            image = (
                safe_open_image(path)
                if path is not None
                else None
            )

            if image is None:
                image = Image.new(
                    "RGB",
                    (image_width, image_height),
                    "#dddddd",
                )

                missing_draw = ImageDraw.Draw(
                    image
                )

                draw_centered_text(
                    missing_draw,
                    "Image not resolved",
                    image_width // 2,
                    image_height // 2,
                    SMALL_FONT,
                )

            tile = resize_contain(
                image,
                image_width,
                image_height,
            )

            canvas.paste(
                tile,
                (x, image_y),
            )

            draw.rectangle(
                (
                    x,
                    image_y,
                    x + image_width - 1,
                    image_y + image_height - 1,
                ),
                outline="black",
                width=1,
            )

        draw_caption(
            draw,
            case["caption"],
            x0,
            image_y + image_height + 15,
            group_width,
        )

    output_path = (
        OUTPUT_DIR
        / "figure_cross_view_recovery.png"
    )

    canvas.save(
        output_path,
        format="PNG",
    )

    return output_path


def make_temporal_figure(
    cases: list[dict],
    resolved: dict[str, list[Path]],
) -> Path:
    frames_per_case = 5
    frame_width = 300
    frame_height = 205
    frame_gap = 10
    outer = 26
    row_gap = 24
    title_height = 68
    label_height = 42
    caption_height = 95

    content_width = (
        frame_width * frames_per_case
        + frame_gap * (frames_per_case - 1)
    )

    row_height = (
        label_height
        + frame_height
        + caption_height
    )

    width = content_width + outer * 2

    height = (
        title_height
        + len(cases) * row_height
        + (len(cases) - 1) * row_gap
        + outer * 2
    )

    canvas = Image.new(
        "RGB",
        (width, height),
        "white",
    )

    draw = ImageDraw.Draw(canvas)

    draw_centered_text(
        draw,
        "Temporal Evidence: Recoverable, Non-Recoverable, and Abstain",
        width // 2,
        18,
        TITLE_FONT,
    )

    y = title_height

    for row_index, case in enumerate(cases):
        draw.text(
            (outer, y),
            f"({chr(97 + row_index)}) {case['label']}",
            fill="black",
            font=LABEL_FONT,
        )

        paths = resolved.get(
            case["id"],
            [],
        )

        paths = paths[:frames_per_case]

        while len(paths) < frames_per_case:
            paths.append(None)

        image_y = y + label_height

        for frame_index, path in enumerate(paths):
            x = outer + frame_index * (
                frame_width + frame_gap
            )

            image = (
                safe_open_image(path)
                if path is not None
                else None
            )

            if image is None:
                image = Image.new(
                    "RGB",
                    (frame_width, frame_height),
                    "#dddddd",
                )

                missing_draw = ImageDraw.Draw(
                    image
                )

                draw_centered_text(
                    missing_draw,
                    "Image not resolved",
                    frame_width // 2,
                    frame_height // 2,
                    SMALL_FONT,
                )

            tile = resize_contain(
                image,
                frame_width,
                frame_height,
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

            draw_centered_text(
                draw,
                f"T{frame_index + 1}",
                x + frame_width // 2,
                image_y + 5,
                SMALL_FONT,
                fill="white",
            )

        draw_caption(
            draw,
            case["caption"],
            outer,
            image_y + frame_height + 12,
            content_width,
        )

        y += row_height + row_gap

    output_path = (
        OUTPUT_DIR
        / "figure_temporal_recovery.png"
    )

    canvas.save(
        output_path,
        format="PNG",
    )

    return output_path


def write_caption_file() -> Path:
    output_path = (
        OUTPUT_DIR
        / "report_figure_captions.txt"
    )

    text = """FIGURE A — VISIBILITY OUTCOMES

Representative visibility outcomes from the Layer-3 evidence audit. A target may be fully visible, partially visible, ambiguous, visually absent despite a valid geometric projection, or outside the usable camera view. These examples illustrate why projection metadata alone is insufficient for determining whether a question is answerable.


FIGURE B — CROSS-VIEW RECOVERY

Examples of cross-view evidence calibration. In the accepted cases, the target is unavailable in the anchor view but can be recovered from a synchronized supporting camera. The rejected control is excluded because the target was already visible in the anchor camera, so cross-view recovery was unnecessary.


FIGURE C — TEMPORAL RECOVERY

Examples of temporal evidence outcomes using five chronological frames from one camera. The recoverable example preserves identity and supplies sufficient temporal evidence; the non-recoverable example remains too blurred to resolve; and the abstention example contains multiple visually similar candidates, preventing reliable reference resolution even across time.
"""

    output_path.write_text(
        text,
        encoding="utf-8",
    )

    return output_path


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    visibility_manifest = (
        load_visibility_manifest()
    )

    cross_view_paths = (
        load_cross_view_csv()
    )

    all_cases = (
        FIGURE_A_CASES
        + FIGURE_B_CASES
        + FIGURE_C_CASES
    )

    resolved = {}

    print("Resolving report cases...")

    for case in all_cases:
        case_id = case["id"]

        paths = resolve_case_images(
            case_id,
            visibility_manifest,
            cross_view_paths,
        )

        resolved[case_id] = paths

        print(
            f"{case_id}: "
            f"{len(paths)} image(s)"
        )

        for path in paths[:6]:
            print(f"  {path}")

    figure_a = make_visibility_figure(
        FIGURE_A_CASES,
        resolved,
    )

    figure_b = make_cross_view_figure(
        FIGURE_B_CASES,
        resolved,
    )

    figure_c = make_temporal_figure(
        FIGURE_C_CASES,
        resolved,
    )

    captions = write_caption_file()

    resolution_manifest = {
        case_id: [
            str(path)
            for path in paths
        ]
        for case_id, paths
        in resolved.items()
    }

    manifest_path = (
        OUTPUT_DIR
        / "resolved_report_images.json"
    )

    manifest_path.write_text(
        json.dumps(
            resolution_manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("Wrote:")
    print(figure_a)
    print(figure_b)
    print(figure_c)
    print(captions)
    print(manifest_path)


if __name__ == "__main__":
    main()
