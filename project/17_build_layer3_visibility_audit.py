#!/usr/bin/env python3
"""
Build a Layer-3 visibility-audit HTML notebook for DriveAnswer.

Purpose
-------
Audit whether metadata-derived observation labels such as OBSERVABLE actually
match what is visible in the camera image. This stage should be completed before
constructing new Layer-4 answerable/abstention-balanced samples.

Inputs
------
- Stage-I/Layer-3 graph JSON files.
- nuScenes image root.

Outputs
-------
DriveAnswer_Layer3_Visibility_Audit/
    Layer3_Visibility_Audit.html
    layer3_visibility_audit_manifest.jsonl
    layer3_visibility_audit_summary.json
    assets/*.jpg

The HTML stores review decisions in browser localStorage and exports a JSON file.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw, ImageFont


DEFAULT_PROJECT_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

DEFAULT_GRAPH_DIR = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_stage1_v2_world_truth_temporal/graphs"
)

DEFAULT_NUSCENES_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/v1.0-mini"
)

CAMERA_ORDER = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]

HUMAN_VISIBILITY_STATES = [
    "VISIBLE",
    "PARTIALLY_VISIBLE",
    "AMBIGUOUS",
    "NOT_VISIBLE",
    "OUT_OF_VIEW",
]

IDENTITY_STATES = [
    "SUPPORTED",
    "AMBIGUOUS",
    "UNSUPPORTED",
]

LOCALIZATION_STATES = [
    "SUPPORTED",
    "PARTIAL",
    "AMBIGUOUS",
    "UNAVAILABLE",
]

FAILURE_CAUSES = [
    "",
    "NONE",
    "TOO_SMALL",
    "SCENE_OCCLUSION",
    "BOUNDARY_TRUNCATION",
    "BLUR_OR_MOTION",
    "BAD_BOX",
    "WRONG_ENTITY",
    "OUT_OF_VIEW",
    "LOW_CONTRAST",
    "CROWDING_OR_IDENTITY_CONFUSION",
    "OTHER",
]


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def dump_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def first_present(mapping: dict, keys: list[str], default=None):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def node_id(node: dict) -> str | None:
    return first_present(
        node,
        ["id", "node_id", "uid", "token"],
    )


def node_type(node: dict) -> str:
    return str(
        first_present(
            node,
            ["type", "node_type", "label", "kind"],
            "",
        )
    )


def edge_type(edge: dict) -> str:
    return str(
        first_present(
            edge,
            ["relation", "type", "edge_type", "predicate", "label"],
            "",
        )
    )


def edge_source(edge: dict) -> str | None:
    return first_present(
        edge,
        ["source", "source_id", "src", "subject", "from"],
    )


def edge_target(edge: dict) -> str | None:
    return first_present(
        edge,
        ["target", "target_id", "dst", "object", "to"],
    )


def payload(record: dict) -> dict:
    merged = {}
    for key in ("attributes", "properties", "data", "metadata"):
        value = record.get(key)
        if isinstance(value, dict):
            merged.update(value)
    merged.update(record)
    return merged


def graph_nodes(graph: dict) -> list[dict]:
    candidates = [
        graph.get("nodes"),
        graph.get("graph", {}).get("nodes")
        if isinstance(graph.get("graph"), dict)
        else None,
    ]

    for value in candidates:
        if isinstance(value, list):
            return value

    return []


def graph_edges(graph: dict) -> list[dict]:
    candidates = [
        graph.get("edges"),
        graph.get("relations"),
        graph.get("graph", {}).get("edges")
        if isinstance(graph.get("graph"), dict)
        else None,
    ]

    for value in candidates:
        if isinstance(value, list):
            return value

    return []


def safe_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def valid_bbox(value) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 4
        and all(safe_float(item) is not None for item in value)
    )


def bbox_size(bbox) -> tuple[float | None, float | None]:
    if not valid_bbox(bbox):
        return None, None

    x1, y1, x2, y2 = [float(item) for item in bbox]
    return max(0.0, x2 - x1), max(0.0, y2 - y1)


def infer_camera(filename: str | None, frame_data: dict) -> str | None:
    camera = first_present(
        frame_data,
        ["camera", "camera_name", "channel", "sensor_channel"],
    )

    if camera:
        return str(camera)

    if filename:
        for known in CAMERA_ORDER:
            if f"/{known}/" in filename or f"__{known}__" in filename:
                return known

    return None


def infer_timestamp(filename: str | None, frame_data: dict):
    value = first_present(
        frame_data,
        ["timestamp", "time_us", "frame_timestamp"],
    )

    if value is not None:
        return value

    if filename:
        stem = Path(filename).stem
        tail = stem.split("__")[-1]
        if tail.isdigit():
            return int(tail)

    return None


def semantic_group(category: str | None) -> str:
    text = (category or "").lower()

    if "pedestrian" in text or "human" in text:
        return "PEDESTRIAN"

    if "vehicle" in text or any(
        token in text
        for token in ["car", "truck", "bus", "trailer", "motorcycle"]
    ):
        return "MOTOR_VEHICLE"

    if "bicycle" in text or "cycle" in text:
        return "BICYCLE"

    return "OTHER"


def height_bin(pixel_height: float | None) -> str:
    if pixel_height is None:
        return "UNKNOWN"
    if pixel_height < 12:
        return "LT_12"
    if pixel_height < 24:
        return "12_23"
    if pixel_height < 48:
        return "24_47"
    if pixel_height < 96:
        return "48_95"
    return "GE_96"


def metadata_visibility(record: dict) -> str:
    value = first_present(
        record,
        [
            "observability",
            "visibility_status",
            "metadata_visibility",
            "support_state",
        ],
        "UNKNOWN",
    )
    return str(value).upper()


def resolve_image_path(
    filename: str,
    nuscenes_root: Path,
    project_root: Path,
) -> Path | None:
    candidate = Path(filename)

    alternatives = [
        candidate,
        nuscenes_root / candidate,
        nuscenes_root.parent / candidate,
        project_root / candidate,
    ]

    for path in alternatives:
        if path.exists():
            return path

    return None


def stable_id(parts: list[str]) -> str:
    digest = hashlib.sha1(
        "||".join(parts).encode("utf-8")
    ).hexdigest()[:16]
    return f"L3AUDIT_{digest}"


def extract_observations_from_graph(
    graph_path: Path,
    project_root: Path,
) -> list[dict]:
    graph = load_json(graph_path)

    nodes = graph_nodes(graph)
    edges = graph_edges(graph)

    by_id = {}
    for node in nodes:
        identifier = node_id(node)
        if identifier:
            by_id[identifier] = payload(node)

    graph_id = first_present(
        graph,
        ["graph_id", "id", "scene_graph_id"],
        f"graph:{graph_path.stem}",
    )

    scene_token = first_present(
        graph,
        ["scene_token", "scene_id"],
    )

    rows = []

    for edge_index, edge in enumerate(edges):
        relation = edge_type(edge).lower()

        if relation not in {
            "observed_in",
            "observed-in",
            "visible_in",
            "projected_in",
        }:
            continue

        edge_data = payload(edge)
        source_id = edge_source(edge)
        target_id = edge_target(edge)

        source_data = by_id.get(source_id, {})
        target_data = by_id.get(target_id, {})

        source_type = node_type(source_data).lower()
        target_type = node_type(target_data).lower()

        if "frame" in source_type and "frame" not in target_type:
            state_id, frame_id = target_id, source_id
            state_data, frame_data = target_data, source_data
        else:
            state_id, frame_id = source_id, target_id
            state_data, frame_data = source_data, target_data

        filename = first_present(
            edge_data,
            ["filename", "image_filename", "file_name"],
        ) or first_present(
            frame_data,
            ["filename", "image_filename", "file_name"],
        )

        bbox = first_present(
            edge_data,
            ["bbox_2d", "bbox", "projected_bbox", "box_2d"],
        )

        if not valid_bbox(bbox):
            continue

        width, height = bbox_size(bbox)

        category = first_present(
            state_data,
            ["category", "category_name", "semantic_category", "class_name"],
            first_present(
                edge_data,
                ["category", "category_name"],
            ),
        )

        instance_token = first_present(
            state_data,
            ["instance_token", "track_token", "track_id"],
        )

        sample_token = first_present(
            frame_data,
            ["sample_token", "frame_sample_token"],
            first_present(
                state_data,
                ["sample_token", "state_sample_token"],
            ),
        )

        camera = infer_camera(filename, frame_data)
        timestamp = infer_timestamp(filename, frame_data)

        visible_fraction = safe_float(
            first_present(
                edge_data,
                [
                    "visible_fraction_estimate",
                    "visible_fraction",
                    "visibility_fraction",
                ],
            )
        )

        boundary_clipped = bool(
            first_present(
                edge_data,
                ["boundary_clipped", "is_boundary_clipped"],
                False,
            )
        )

        clipped_sides = first_present(
            edge_data,
            ["clipped_sides", "boundary_sides"],
            [],
        )

        record = {
            "audit_id": stable_id(
                [
                    str(graph_id),
                    str(state_id),
                    str(frame_id),
                    str(edge_index),
                ]
            ),
            "graph_id": graph_id,
            "graph_path": str(graph_path),
            "scene_token": scene_token,
            "edge_index": edge_index,
            "edge_id": first_present(
                edge_data,
                ["id", "edge_id"],
                f"edge_index:{edge_index}",
            ),
            "state_id": state_id,
            "frame_id": frame_id,
            "instance_token": instance_token,
            "sample_token": sample_token,
            "category": category,
            "semantic_group": semantic_group(category),
            "filename": filename,
            "camera": camera,
            "timestamp": timestamp,
            "bbox_2d": [float(item) for item in bbox],
            "pixel_width": width,
            "pixel_height": height,
            "pixel_height_bin": height_bin(height),
            "visible_fraction_estimate": visible_fraction,
            "boundary_clipped": boundary_clipped,
            "clipped_sides": clipped_sides,
            "metadata_visibility": metadata_visibility(edge_data),
            "metadata_support_mechanism": first_present(
                edge_data,
                ["support_mechanism", "evidence_mechanism"],
            ),
            "ego_distance_m": safe_float(
                first_present(
                    edge_data,
                    ["ego_distance_m", "distance_m"],
                    first_present(
                        state_data,
                        ["ego_distance_m", "distance_to_ego_m"],
                    ),
                )
            ),
        }

        if filename:
            rows.append(record)

    return rows


def collect_observations(
    graph_dir: Path,
    project_root: Path,
) -> list[dict]:
    graph_paths = sorted(graph_dir.glob("*.json"))

    if not graph_paths:
        raise FileNotFoundError(
            f"No graph JSON files found in {graph_dir}"
        )

    rows = []

    for index, graph_path in enumerate(graph_paths, start=1):
        try:
            rows.extend(
                extract_observations_from_graph(
                    graph_path=graph_path,
                    project_root=project_root,
                )
            )
        except Exception as exc:
            print(
                f"WARNING: failed to parse {graph_path.name}: {exc}"
            )

        if index % 50 == 0:
            print(
                f"Parsed {index}/{len(graph_paths)} graphs; "
                f"observations={len(rows)}"
            )

    return rows


def sample_stratified(
    rows: list[dict],
    target_n: int,
    seed: int,
) -> list[dict]:
    rng = random.Random(seed)

    unique = {}
    for row in rows:
        key = (
            row.get("graph_id"),
            row.get("state_id"),
            row.get("frame_id"),
        )
        unique[key] = row

    rows = list(unique.values())

    strata = defaultdict(list)

    for row in rows:
        stratum = (
            row.get("metadata_visibility", "UNKNOWN"),
            row.get("semantic_group", "OTHER"),
            row.get("pixel_height_bin", "UNKNOWN"),
            row.get("boundary_clipped", False),
        )
        strata[stratum].append(row)

    for group in strata.values():
        rng.shuffle(group)

    sampled = []
    keys = sorted(strata, key=str)

    while len(sampled) < target_n:
        added = False

        for key in keys:
            group = strata[key]
            if group:
                sampled.append(group.pop())
                added = True

                if len(sampled) >= target_n:
                    break

        if not added:
            break

    rng.shuffle(sampled)

    for index, row in enumerate(sampled, start=1):
        row["audit_index"] = index

    return sampled


def font(size: int = 20):
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]

    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue

    return ImageFont.load_default()


def render_overlay(
    row: dict,
    source_path: Path,
    output_path: Path,
) -> None:
    image = Image.open(source_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    box = row["bbox_2d"]
    x1, y1, x2, y2 = box

    box_color = (255, 215, 0)
    text_color = (255, 255, 255)
    label_font = font(20)

    for width in range(4):
        draw.rectangle(
            [
                x1 - width,
                y1 - width,
                x2 + width,
                y2 + width,
            ],
            outline=box_color,
        )

    label = (
        f"{row.get('category')} | "
        f"{row.get('metadata_visibility')} | "
        f"h={row.get('pixel_height', 0):.1f}px"
    )

    text_box = draw.textbbox(
        (max(0, x1), max(0, y1 - 30)),
        label,
        font=label_font,
    )

    draw.rectangle(text_box, fill=(0, 0, 0))
    draw.text(
        (max(0, x1), max(0, y1 - 30)),
        label,
        fill=text_color,
        font=label_font,
    )

    header = (
        f"{row.get('audit_id')} | "
        f"{row.get('camera')} | "
        f"{row.get('timestamp')}"
    )

    header_box = draw.textbbox(
        (10, 10),
        header,
        font=label_font,
    )

    draw.rectangle(header_box, fill=(0, 0, 0))
    draw.text(
        (10, 10),
        header,
        fill=text_color,
        font=label_font,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=92)


def build_html(
    rows: list[dict],
    output_dir: Path,
    project_root: Path,
    nuscenes_root: Path,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = output_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    cards = []
    missing = []

    for row in rows:
        filename = row["filename"]
        source_path = resolve_image_path(
            filename,
            nuscenes_root=nuscenes_root,
            project_root=project_root,
        )

        if source_path is None:
            missing.append(filename)
            image_html = (
                "<div class='missing'>Image not found:<br>"
                f"{html.escape(filename)}</div>"
            )
        else:
            output_name = (
                f"{row['audit_index']:04d}__"
                f"{row['audit_id']}__"
                f"{source_path.name}"
            )
            overlay_path = assets_dir / output_name

            render_overlay(
                row=row,
                source_path=source_path,
                output_path=overlay_path,
            )

            relative = overlay_path.relative_to(output_dir)

            image_html = (
                f"<a href='{html.escape(str(relative))}' target='_blank'>"
                f"<img src='{html.escape(str(relative))}' "
                f"alt='{html.escape(row['audit_id'])}'>"
                "</a>"
            )

        audit_id = html.escape(row["audit_id"])
        metadata = html.escape(
            json.dumps(row, indent=2, ensure_ascii=False)
        )

        cards.append(
            f"""
<section class="card" id="{audit_id}"
 data-meta="{html.escape(row.get('metadata_visibility', 'UNKNOWN'))}"
 data-group="{html.escape(row.get('semantic_group', 'OTHER'))}"
 data-bin="{html.escape(row.get('pixel_height_bin', 'UNKNOWN'))}"
 data-camera="{html.escape(str(row.get('camera')))}">
  <div class="card-head">
    <div>
      <h2>{row['audit_index']:03d}. {audit_id}</h2>
      <p>
        <span class="badge">{html.escape(row.get('semantic_group', 'OTHER'))}</span>
        <span class="badge">{html.escape(row.get('metadata_visibility', 'UNKNOWN'))}</span>
        <span class="badge">{html.escape(row.get('pixel_height_bin', 'UNKNOWN'))}</span>
      </p>
    </div>
    <div class="meta-short">
      <div><strong>Category:</strong> {html.escape(str(row.get('category')))}</div>
      <div><strong>Camera:</strong> {html.escape(str(row.get('camera')))}</div>
      <div><strong>Pixel height:</strong> {row.get('pixel_height')}</div>
      <div><strong>Visible fraction:</strong> {row.get('visible_fraction_estimate')}</div>
      <div><strong>Boundary clipped:</strong> {row.get('boundary_clipped')}</div>
    </div>
  </div>

  <div class="image-wrap">
    {image_html}
  </div>

  <div class="review">
    <h3>Human Layer-3 assessment</h3>

    <div class="grid">
      <label>Human visibility
        <select data-field="human_visibility">
          <option value="">Unassigned</option>
          {''.join(f'<option value="{state}">{state}</option>' for state in HUMAN_VISIBILITY_STATES)}
        </select>
      </label>

      <label>Identity support
        <select data-field="identity_status">
          <option value="">Unassigned</option>
          {''.join(f'<option value="{state}">{state}</option>' for state in IDENTITY_STATES)}
        </select>
      </label>

      <label>Localization support
        <select data-field="localization_status">
          <option value="">Unassigned</option>
          {''.join(f'<option value="{state}">{state}</option>' for state in LOCALIZATION_STATES)}
        </select>
      </label>

      <label>Failure cause
        <select data-field="failure_cause">
          {''.join(f'<option value="{state}">{state or "Unassigned"}</option>' for state in FAILURE_CAUSES)}
        </select>
      </label>

      <label>Layer-3 proposal correct?
        <select data-field="metadata_correct">
          <option value="">Unassigned</option>
          <option value="YES">YES</option>
          <option value="NO">NO</option>
          <option value="UNCERTAIN">UNCERTAIN</option>
        </select>
      </label>

      <label>Usable for answerable sample?
        <select data-field="usable_for_answerable">
          <option value="">Unassigned</option>
          <option value="YES">YES</option>
          <option value="NO">NO</option>
          <option value="QUESTION_DEPENDENT">QUESTION_DEPENDENT</option>
        </select>
      </label>
    </div>

    <label>Reviewer notes
      <textarea data-field="reviewer_notes"></textarea>
    </label>

    <div class="actions">
      <button onclick="saveCase('{audit_id}')">Save case</button>
      <span id="status-{audit_id}" class="saved"></span>
    </div>
  </div>

  <details>
    <summary>Observation metadata</summary>
    <pre>{metadata}</pre>
  </details>
</section>
"""
        )

    metadata_counts = Counter(
        row.get("metadata_visibility", "UNKNOWN")
        for row in rows
    )

    group_counts = Counter(
        row.get("semantic_group", "OTHER")
        for row in rows
    )

    bin_counts = Counter(
        row.get("pixel_height_bin", "UNKNOWN")
        for row in rows
    )

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DriveAnswer Layer-3 Visibility Audit</title>
<style>
:root {{
  --bg: #f5f5f2;
  --panel: #fff;
  --line: #d5d5cf;
  --text: #161616;
  --muted: #666;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: Arial, Helvetica, sans-serif;
}}
header {{
  position: sticky;
  top: 0;
  z-index: 10;
  background: rgba(255,255,255,.97);
  border-bottom: 1px solid var(--line);
  padding: 14px 20px;
}}
header h1 {{ margin: 0 0 8px; font-size: 22px; }}
.toolbar {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
}}
input, select, textarea, button {{
  border: 1px solid #999;
  border-radius: 4px;
  padding: 8px;
  background: white;
}}
button {{ cursor: pointer; font-weight: 700; }}
main {{
  max-width: 1500px;
  margin: 0 auto;
  padding: 20px;
}}
.summary, .card {{
  background: var(--panel);
  border: 1px solid var(--line);
  margin-bottom: 22px;
  padding: 18px;
}}
.summary-grid {{
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 16px;
}}
.summary pre {{ max-height: 230px; }}
.card-head {{
  display: flex;
  justify-content: space-between;
  gap: 20px;
  border-bottom: 1px solid var(--line);
  margin-bottom: 14px;
}}
.card-head h2 {{ margin: 0; font-size: 18px; }}
.meta-short {{ min-width: 320px; font-size: 13px; }}
.badge {{
  display: inline-block;
  padding: 3px 7px;
  margin-right: 5px;
  background: #eee;
  border-radius: 4px;
  font-size: 12px;
  font-weight: 700;
}}
.image-wrap {{
  text-align: center;
  background: #111;
}}
.image-wrap img {{
  max-width: 100%;
  max-height: 760px;
  display: block;
  margin: auto;
}}
.missing {{
  padding: 60px;
  color: white;
}}
.review {{
  margin-top: 16px;
  border: 2px solid #222;
  padding: 14px;
}}
.grid {{
  display: grid;
  grid-template-columns: repeat(3, minmax(220px,1fr));
  gap: 12px;
}}
label {{
  display: block;
  margin: 8px 0;
  font-weight: 700;
}}
label select, label textarea {{
  width: 100%;
  margin-top: 5px;
}}
textarea {{ min-height: 80px; }}
.actions {{
  display: flex;
  gap: 10px;
  align-items: center;
}}
.saved {{ color: #18712d; font-weight: 700; }}
pre {{
  background: #f0f0ed;
  overflow-x: auto;
  padding: 10px;
  max-height: 460px;
}}
.hidden {{ display: none !important; }}
@media (max-width: 900px) {{
  .grid, .summary-grid {{ grid-template-columns: 1fr; }}
  .card-head {{ display: block; }}
  .meta-short {{ min-width: 0; margin-top: 10px; }}
}}
</style>
</head>
<body>
<header>
  <h1>DriveAnswer Layer-3 Visibility Audit</h1>
  <div class="toolbar">
    <input id="searchBox" type="search" placeholder="Search category, camera, case">
    <select id="metaFilter">
      <option value="">All metadata labels</option>
      {''.join(f'<option value="{html.escape(key)}">{html.escape(key)}</option>' for key in sorted(metadata_counts))}
    </select>
    <select id="groupFilter">
      <option value="">All semantic groups</option>
      {''.join(f'<option value="{html.escape(key)}">{html.escape(key)}</option>' for key in sorted(group_counts))}
    </select>
    <select id="binFilter">
      <option value="">All size bins</option>
      {''.join(f'<option value="{html.escape(key)}">{html.escape(key)}</option>' for key in sorted(bin_counts))}
    </select>
    <button onclick="exportReviews()">Export review JSON</button>
    <button onclick="clearReviews()">Clear saved reviews</button>
    <span id="globalStatus"></span>
  </div>
</header>

<main>
<section class="summary">
  <h2>Audit sample</h2>
  <p>
    Total observations: <strong>{len(rows)}</strong>.
    Boxes are pointers to candidate evidence, not gold visibility labels.
  </p>
  <div class="summary-grid">
    <div>
      <h3>Metadata visibility</h3>
      <pre>{html.escape(json.dumps(dict(metadata_counts), indent=2))}</pre>
    </div>
    <div>
      <h3>Semantic groups</h3>
      <pre>{html.escape(json.dumps(dict(group_counts), indent=2))}</pre>
    </div>
    <div>
      <h3>Pixel-height bins</h3>
      <pre>{html.escape(json.dumps(dict(bin_counts), indent=2))}</pre>
    </div>
  </div>
  <p>
    Review visibility, identity, and localization separately.
    A projected box may still correspond to a visually unavailable object.
  </p>
</section>

{''.join(cards)}
</main>

<script>
const storageKey = "driveanswer_layer3_visibility_audit_v1";
const caseIds = {json.dumps([row["audit_id"] for row in rows])};

function readReviews() {{
  try {{
    return JSON.parse(localStorage.getItem(storageKey) || "{{}}");
  }} catch (error) {{
    return {{}};
  }}
}}

function writeReviews(value) {{
  localStorage.setItem(storageKey, JSON.stringify(value));
}}

function getValue(element) {{
  return element.value;
}}

function setValue(element, value) {{
  element.value = value ?? "";
}}

function saveCase(caseId) {{
  const section = document.getElementById(caseId);
  const reviews = readReviews();
  const review = reviews[caseId] || {{}};

  section.querySelectorAll("[data-field]").forEach(element => {{
    review[element.dataset.field] = getValue(element);
  }});

  reviews[caseId] = review;
  writeReviews(reviews);

  const status = document.getElementById("status-" + caseId);
  status.textContent = "Saved locally";
  setTimeout(() => status.textContent = "", 1500);
  updateStatus();
}}

function loadReviews() {{
  const reviews = readReviews();

  document.querySelectorAll(".card").forEach(section => {{
    const review = reviews[section.id] || {{}};

    section.querySelectorAll("[data-field]").forEach(element => {{
      if (Object.prototype.hasOwnProperty.call(review, element.dataset.field)) {{
        setValue(element, review[element.dataset.field]);
      }}
    }});
  }});

  updateStatus();
}}

function updateStatus() {{
  const reviews = readReviews();
  document.getElementById("globalStatus").textContent =
    `${{Object.keys(reviews).length}} / ${{caseIds.length}} saved`;
}}

function saveAllVisibleFields() {{
  document.querySelectorAll(".card").forEach(section => saveCase(section.id));
}}

function exportReviews() {{
  saveAllVisibleFields();

  const payload = {{
    schema_version: "driveanswer_layer3_visibility_audit_v1",
    exported_at: new Date().toISOString(),
    reviews: readReviews()
  }};

  const blob = new Blob(
    [JSON.stringify(payload, null, 2)],
    {{type: "application/json"}}
  );

  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "driveanswer_layer3_visibility_audit_export.json";
  anchor.click();
  URL.revokeObjectURL(url);
}}

function clearReviews() {{
  if (!confirm("Clear all saved Layer-3 audit fields?")) return;

  localStorage.removeItem(storageKey);

  document.querySelectorAll("[data-field]").forEach(element => {{
    element.value = "";
  }});

  updateStatus();
}}

function applyFilters() {{
  const query = document.getElementById("searchBox").value.toLowerCase();
  const meta = document.getElementById("metaFilter").value;
  const group = document.getElementById("groupFilter").value;
  const bin = document.getElementById("binFilter").value;

  document.querySelectorAll(".card").forEach(section => {{
    const matchesQuery =
      !query || section.innerText.toLowerCase().includes(query);
    const matchesMeta =
      !meta || section.dataset.meta === meta;
    const matchesGroup =
      !group || section.dataset.group === group;
    const matchesBin =
      !bin || section.dataset.bin === bin;

    section.classList.toggle(
      "hidden",
      !(matchesQuery && matchesMeta && matchesGroup && matchesBin)
    );
  }});
}}

document.getElementById("searchBox").addEventListener("input", applyFilters);
document.getElementById("metaFilter").addEventListener("change", applyFilters);
document.getElementById("groupFilter").addEventListener("change", applyFilters);
document.getElementById("binFilter").addEventListener("change", applyFilters);

loadReviews();
</script>
</body>
</html>
"""

    html_path = output_dir / "Layer3_Visibility_Audit.html"
    html_path.write_text(document, encoding="utf-8")

    summary = {
        "html_path": str(html_path),
        "sample_count": len(rows),
        "metadata_visibility_counts": dict(metadata_counts),
        "semantic_group_counts": dict(group_counts),
        "pixel_height_bin_counts": dict(bin_counts),
        "missing_image_count": len(missing),
        "missing_images": missing,
    }

    dump_json(
        output_dir / "layer3_visibility_audit_summary.json",
        summary,
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project-root",
        type=Path,
        default=DEFAULT_PROJECT_ROOT,
    )

    parser.add_argument(
        "--graph-dir",
        type=Path,
        default=DEFAULT_GRAPH_DIR,
    )

    parser.add_argument(
        "--nuscenes-root",
        type=Path,
        default=DEFAULT_NUSCENES_ROOT,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--sample-size",
        type=int,
        default=150,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20260803,
    )

    args = parser.parse_args()

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else args.project_root
        / "DriveAnswer_Layer3_Visibility_Audit"
    )

    print("Collecting Layer-3 observation candidates...")
    observations = collect_observations(
        graph_dir=args.graph_dir,
        project_root=args.project_root,
    )

    print("Total extracted observations:", len(observations))

    if not observations:
        raise RuntimeError(
            "No observed_in projection records were extracted. "
            "The graph schema may differ from the expected node/edge layout."
        )

    sampled = sample_stratified(
        rows=observations,
        target_n=args.sample_size,
        seed=args.seed,
    )

    dump_jsonl(
        output_dir
        / "layer3_visibility_audit_manifest.jsonl",
        sampled,
    )

    summary = build_html(
        rows=sampled,
        output_dir=output_dir,
        project_root=args.project_root,
        nuscenes_root=args.nuscenes_root,
    )

    print()
    print(json.dumps(summary, indent=2))
    print()
    print("Open:")
    print(output_dir / "Layer3_Visibility_Audit.html")


if __name__ == "__main__":
    main()
