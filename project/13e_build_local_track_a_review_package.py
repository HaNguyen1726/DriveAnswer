#!/usr/bin/env python3

import argparse
import csv
import html
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path


FAMILY_ORDER = [
    "QF_SPATIAL_RELATION",
    "QF_MAP_RELATION",
    "QF_MOTION_STATE",
    "QF_TEMPORAL_RELATION_CHANGE",
    "QF_CROSS_VIEW_RECOVERY",
]

FAMILY_NAMES = {
    "QF_SPATIAL_RELATION": "Spatial Relation",
    "QF_MAP_RELATION": "Map Relation",
    "QF_MOTION_STATE": "Motion State",
    "QF_TEMPORAL_RELATION_CHANGE": "Temporal Relation Change",
    "QF_CROSS_VIEW_RECOVERY": "Cross-View Recovery",
}

FAMILY_INSTRUCTIONS = {
    "QF_SPATIAL_RELATION": [
        "Review only the anchor image.",
        "Confirm both entities are correctly grounded.",
        "Judge the relation at this timestamp only.",
        "Do not use earlier or later frames.",
    ],
    "QF_MAP_RELATION": [
        "Review the anchor image and graph/map record.",
        "Confirm the entity and map element.",
        "Judge whether the proposed map relation is correct.",
        "Use NOT_VISUALLY_VERIFIABLE when the camera view alone cannot establish the map element.",
    ],
    "QF_MOTION_STATE": [
        "Review every image in sequence order.",
        "Confirm that all observations belong to the same track.",
        "Judge whether the proposed motion state is supported.",
    ],
    "QF_TEMPORAL_RELATION_CHANGE": [
        "Review every image in sequence order.",
        "Confirm identity continuity for both endpoints.",
        "Verify the relation at the start and end.",
        "Then verify the proposed transition label.",
    ],
    "QF_CROSS_VIEW_RECOVERY": [
        "Review the anchor and supporting camera images.",
        "Confirm the target is unsupported in the anchor view.",
        "Confirm the same target is visible in a supporting view.",
        "Judge whether cross-view recovery is valid.",
    ],
}

COMMON_OPTIONS = {
    "grounding": ["", "CORRECT", "INCORRECT", "AMBIGUOUS"],
    "relation": [
        "",
        "CORRECT",
        "INCORRECT",
        "AMBIGUOUS",
        "NOT_APPLICABLE",
    ],
    "identity": [
        "",
        "CORRECT",
        "INCORRECT",
        "AMBIGUOUS",
        "NOT_APPLICABLE",
    ],
    "evidence": ["", "SUPPORTED", "AMBIGUOUS", "UNAVAILABLE"],
    "sufficiency": [
        "",
        "SUFFICIENT",
        "AMBIGUOUS",
        "INSUFFICIENT",
        "UNAVAILABLE",
    ],
    "final": [
        "",
        "ACCEPTED",
        "REPLACE",
        "NEEDS_ADJUDICATION",
    ],
    "yes_no_ambiguous": ["", "YES", "NO", "AMBIGUOUS"],
    "recovery": [
        "",
        "RECOVERABLE",
        "NOT_RECOVERABLE",
        "AMBIGUOUS",
    ],
    "temporal_evidence": [
        "",
        "SUFFICIENT",
        "PARTIAL",
        "UNAVAILABLE",
    ],
    "sequence": ["", "CORRECT", "INCORRECT"],
    "map_element": [
        "",
        "CORRECT",
        "INCORRECT",
        "AMBIGUOUS",
        "NOT_VISUALLY_VERIFIABLE",
    ],
}

FAMILY_FIELDS = {
    "QF_SPATIAL_RELATION": [
        ("entity_a_grounding", "Entity A grounding", "grounding"),
        ("entity_b_grounding", "Entity B grounding", "grounding"),
        ("relation_judgment", "Relation judgment", "relation"),
        (
            "temporal_leakage_absent",
            "Temporal leakage absent",
            "yes_no_ambiguous",
        ),
        ("evidence_support", "Evidence support", "evidence"),
        ("sufficiency_label", "Sufficiency", "sufficiency"),
        ("final_status", "Final status", "final"),
        ("notes", "Notes", None),
    ],
    "QF_MAP_RELATION": [
        ("entity_grounding", "Entity grounding", "grounding"),
        (
            "map_element_grounding",
            "Map element grounding",
            "map_element",
        ),
        ("map_relation", "Map relation", "relation"),
        ("evidence_support", "Evidence support", "evidence"),
        ("sufficiency_label", "Sufficiency", "sufficiency"),
        ("final_status", "Final status", "final"),
        ("replacement_case_id", "Replacement case ID", None),
        ("notes", "Notes", None),
    ],
    "QF_MOTION_STATE": [
        ("track_identity", "Track identity", "identity"),
        ("sequence_order", "Sequence order", "sequence"),
        ("motion_state", "Motion state", "relation"),
        (
            "temporal_evidence",
            "Temporal evidence",
            "temporal_evidence",
        ),
        ("sufficiency_label", "Sufficiency", "sufficiency"),
        ("final_status", "Final status", "final"),
        ("replacement_case_id", "Replacement case ID", None),
        ("notes", "Notes", None),
    ],
    "QF_TEMPORAL_RELATION_CHANGE": [
        ("endpoint_a_identity", "Endpoint A identity", "identity"),
        ("endpoint_b_identity", "Endpoint B identity", "identity"),
        ("relation_t0", "Relation at t0", "relation"),
        ("relation_t1", "Relation at t1", "relation"),
        ("transition_label", "Transition label", "relation"),
        ("sufficiency_label", "Sufficiency", "sufficiency"),
        ("final_status", "Final status", "final"),
        ("notes", "Notes", None),
    ],
    "QF_CROSS_VIEW_RECOVERY": [
        (
            "unsupported_in_anchor",
            "Unsupported in anchor",
            "yes_no_ambiguous",
        ),
        (
            "visible_in_support_view",
            "Visible in support view",
            "yes_no_ambiguous",
        ),
        (
            "same_entity_across_views",
            "Same entity across views",
            "yes_no_ambiguous",
        ),
        ("recovery_label", "Recovery label", "recovery"),
        ("evidence_support", "Evidence support", "evidence"),
        ("final_status", "Final status", "final"),
        ("replacement_case_id", "Replacement case ID", None),
        ("notes", "Notes", None),
    ],
}


def load_jsonl(path):
    records = []

    with Path(path).open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON on line {line_number} of {path}: {exc}"
                ) from exc

    return records


def safe_name(value):
    value = str(value or "unknown")
    return "".join(
        char if char.isalnum() or char in "._-" else "_"
        for char in value
    )


def find_graph_path(record, graph_dir, project_root):
    scene_context = record.get("scene_context", {})
    graph_path = scene_context.get("graph_path")
    graph_id = scene_context.get("graph_id")

    candidates = []

    if graph_path:
        raw = Path(graph_path).expanduser()

        if raw.is_absolute():
            candidates.append(raw)
        else:
            candidates.append(project_root / raw)
            candidates.append(Path.cwd() / raw)

    if graph_id:
        candidates.append(graph_dir / f"{graph_id}.json")

    for candidate in candidates:
        resolved = candidate.resolve()

        if resolved.exists():
            return resolved

    return None


def collect_images(record, nuscenes_root):
    material = record.get("manual_review_material", {})
    values = []

    values.extend(material.get("image_filenames", []) or [])

    temporal_trace = material.get("temporal_trace", {})

    for observation in temporal_trace.get(
        "observation_records",
        [],
    ) or []:
        filename = observation.get("filename")

        if filename:
            values.append(filename)

    unique = []
    seen = set()

    for value in values:
        if not value:
            continue

        value = str(value)

        if value in seen:
            continue

        seen.add(value)

        raw = Path(value).expanduser()

        if raw.is_absolute():
            path = raw.resolve()
        else:
            path = (nuscenes_root / raw).resolve()

        unique.append(path)

    return unique


def create_link_or_copy(source, destination, mode):
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() or destination.is_symlink():
        destination.unlink()

    if mode == "copy":
        shutil.copy2(source, destination)
        return "COPIED"

    try:
        relative_source = os.path.relpath(
            source,
            start=destination.parent,
        )
        destination.symlink_to(relative_source)
        return "SYMLINKED"
    except OSError:
        shutil.copy2(source, destination)
        return "COPIED_FALLBACK"


def option_html(values):
    return "".join(
        f'<option value="{html.escape(value)}">'
        f"{html.escape(value or '— Select —')}"
        "</option>"
        for value in values
    )


def render_field(case_id, field_name, option_key):
    storage_key = f"{case_id}::{field_name}"

    if option_key is None:
        return (
            f'<textarea class="annotation-input" '
            f'data-key="{html.escape(storage_key)}" '
            f'placeholder="Enter text"></textarea>'
        )

    return (
        f'<select class="annotation-input" '
        f'data-key="{html.escape(storage_key)}">'
        f"{option_html(COMMON_OPTIONS[option_key])}"
        "</select>"
    )


def render_case_row(case):
    family = case["question_family"]
    case_id = case["development_case_id"]

    graph_link = ""

    if case["packaged_graph"]:
        graph_link = (
            f'<a href="{html.escape(case["packaged_graph"])}" '
            f'target="_blank">Open graph</a>'
        )
    else:
        graph_link = '<span class="missing">Missing</span>'

    image_links = []

    for image in case["packaged_images"]:
        image_links.append(
            '<div class="image-link">'
            f'<a href="{html.escape(image["relative_path"])}" '
            f'target="_blank">'
            f'{html.escape(image["label"])}'
            "</a>"
            "</div>"
        )

    if not image_links:
        image_links.append('<span class="missing">No images</span>')

    details = case["details"]

    metadata_cells = [
        f"<td class='sticky-id'>{html.escape(case_id)}</td>",
        f"<td>{html.escape(case['selection_role'])}</td>",
        f"<td>{html.escape(str(details.get('label', '')))}</td>",
        f"<td>{html.escape(str(details.get('semantic_signature', '')))}</td>",
        f"<td>{html.escape(str(details.get('distance_bucket', '')))}</td>",
        f"<td>{html.escape(str(details.get('evidence_route', '')))}</td>",
        f"<td>{graph_link}</td>",
        f"<td class='images-cell'>{''.join(image_links)}</td>",
    ]

    annotation_cells = []

    for field_name, label, option_key in FAMILY_FIELDS[family]:
        annotation_cells.append(
            "<td>"
            f"<div class='field-label'>{html.escape(label)}</div>"
            f"{render_field(case_id, field_name, option_key)}"
            "</td>"
        )

    return "<tr>" + "".join(metadata_cells + annotation_cells) + "</tr>"


def build_html(cases, audit):
    grouped = defaultdict(list)

    for case in cases:
        grouped[case["question_family"]].append(case)

    tab_buttons = [
        '<button class="tab-button active" '
        'onclick="openTab(event, \'README\')">README</button>',
        '<button class="tab-button" '
        'onclick="openTab(event, \'CODEBOOK\')">Codebook</button>',
    ]

    for family in FAMILY_ORDER:
        tab_buttons.append(
            '<button class="tab-button" '
            f'onclick="openTab(event, \'{family}\')">'
            f"{html.escape(FAMILY_NAMES[family])}"
            "</button>"
        )

    readme = f"""
    <section id="README" class="tab-content active">
      <h1>DriveAnswer Track A Review</h1>
      <p>
        This package uses relative links and does not depend on Excel
        permissions. Open every image required for the case, complete the
        dropdowns, and export the annotations when finished.
      </p>

      <div class="summary-grid">
        <div><strong>Cases</strong><br>{audit["case_count"]}</div>
        <div><strong>Graphs</strong><br>{audit["graph_count"]}</div>
        <div><strong>Images</strong><br>{audit["image_count"]}</div>
        <div><strong>Missing files</strong><br>{audit["missing_count"]}</div>
      </div>

      <h2>Workflow</h2>
      <ol>
        <li>Select a question-family tab.</li>
        <li>Open the graph and every listed image.</li>
        <li>Review only the evidence permitted for that family.</li>
        <li>Fill the dropdowns and notes.</li>
        <li>Click <strong>Export annotations CSV</strong>.</li>
      </ol>

      <p>
        Entries are saved automatically in this browser using local storage.
        The export button creates a CSV that can later be merged into JSONL.
      </p>

      <button onclick="exportAnnotations()">
        Export annotations CSV
      </button>

      <button onclick="clearAnnotations()" class="danger-button">
        Clear saved annotations
      </button>
    </section>
    """

    codebook_rows = [
        (
            "Grounding status",
            "CORRECT",
            "The intended entity is clearly identified.",
        ),
        (
            "Grounding status",
            "INCORRECT",
            "The grounding points to the wrong or missing entity.",
        ),
        (
            "Grounding status",
            "AMBIGUOUS",
            "The entity cannot be identified confidently.",
        ),
        (
            "Relation status",
            "CORRECT",
            "The proposed relation is supported.",
        ),
        (
            "Relation status",
            "INCORRECT",
            "The proposed relation is contradicted.",
        ),
        (
            "Relation status",
            "AMBIGUOUS",
            "The relation cannot be determined confidently.",
        ),
        (
            "Evidence support",
            "SUPPORTED",
            "The required evidence unit is supported.",
        ),
        (
            "Evidence support",
            "AMBIGUOUS",
            "Evidence exists but is unclear or partial.",
        ),
        (
            "Evidence support",
            "UNAVAILABLE",
            "The required evidence unit is absent.",
        ),
        (
            "Sufficiency",
            "SUFFICIENT",
            "All mandatory evidence needed to answer is available.",
        ),
        (
            "Sufficiency",
            "AMBIGUOUS",
            "Evidence is present but uncertainty remains too high.",
        ),
        (
            "Sufficiency",
            "INSUFFICIENT",
            "At least one mandatory evidence unit is missing.",
        ),
        (
            "Sufficiency",
            "UNAVAILABLE",
            "Required evidence is entirely absent.",
        ),
        (
            "Final status",
            "ACCEPTED",
            "The case is valid.",
        ),
        (
            "Final status",
            "REPLACE",
            "Replace the case with a backup.",
        ),
        (
            "Final status",
            "NEEDS_ADJUDICATION",
            "A second reviewer is needed.",
        ),
    ]

    codebook_html = "".join(
        "<tr>"
        f"<td>{html.escape(field)}</td>"
        f"<td><code>{html.escape(value)}</code></td>"
        f"<td>{html.escape(meaning)}</td>"
        "</tr>"
        for field, value, meaning in codebook_rows
    )

    codebook = f"""
    <section id="CODEBOOK" class="tab-content">
      <h1>Annotation Codebook</h1>
      <table class="codebook-table">
        <thead>
          <tr>
            <th>Field</th>
            <th>Value</th>
            <th>Meaning</th>
          </tr>
        </thead>
        <tbody>
          {codebook_html}
        </tbody>
      </table>
    </section>
    """

    family_sections = []

    for family in FAMILY_ORDER:
        instructions = "".join(
            f"<li>{html.escape(item)}</li>"
            for item in FAMILY_INSTRUCTIONS[family]
        )

        headers = [
            "Case ID",
            "Role",
            "Provisional label",
            "Semantic signature",
            "Distance",
            "Evidence route",
            "Graph",
            "Images",
        ]

        headers.extend(
            label
            for _, label, _ in FAMILY_FIELDS[family]
        )

        header_html = "".join(
            f"<th>{html.escape(header)}</th>"
            for header in headers
        )

        rows_html = "".join(
            render_case_row(case)
            for case in grouped[family]
        )

        family_sections.append(
            f"""
            <section id="{family}" class="tab-content">
              <h1>{html.escape(FAMILY_NAMES[family])}</h1>
              <div class="instruction-box">
                <strong>Review instructions</strong>
                <ul>{instructions}</ul>
              </div>

              <div class="table-wrapper">
                <table class="review-table">
                  <thead>
                    <tr>{header_html}</tr>
                  </thead>
                  <tbody>{rows_html}</tbody>
                </table>
              </div>
            </section>
            """
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DriveAnswer Track A Review</title>
<style>
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI",
      Arial, sans-serif;
    color: #1f2937;
    background: #f4f7fa;
  }}

  .tabs {{
    position: sticky;
    top: 0;
    z-index: 100;
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    padding: 10px;
    background: #17365d;
  }}

  .tab-button {{
    border: none;
    padding: 10px 14px;
    background: #dbeafe;
    color: #17365d;
    border-radius: 5px;
    cursor: pointer;
    font-weight: 600;
  }}

  .tab-button.active {{
    background: white;
  }}

  .tab-content {{
    display: none;
    padding: 24px;
  }}

  .tab-content.active {{
    display: block;
  }}

  .summary-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(120px, 1fr));
    gap: 12px;
    margin: 20px 0;
  }}

  .summary-grid div {{
    padding: 18px;
    border-radius: 8px;
    background: white;
    box-shadow: 0 1px 4px rgba(0,0,0,.12);
  }}

  .instruction-box {{
    background: #e8f1fb;
    border-left: 5px solid #2f75b5;
    padding: 12px 18px;
    margin-bottom: 18px;
  }}

  .table-wrapper {{
    overflow-x: auto;
    background: white;
    box-shadow: 0 1px 5px rgba(0,0,0,.12);
  }}

  table {{
    border-collapse: collapse;
    width: max-content;
    min-width: 100%;
  }}

  th {{
    position: sticky;
    top: 54px;
    z-index: 5;
    background: #5b9bd5;
    color: white;
    padding: 9px;
    border: 1px solid #d1d5db;
    min-width: 135px;
  }}

  td {{
    vertical-align: top;
    padding: 8px;
    border: 1px solid #d1d5db;
    background: white;
    min-width: 135px;
  }}

  .sticky-id {{
    position: sticky;
    left: 0;
    z-index: 3;
    min-width: 290px;
    background: #e2f0d9;
    font-weight: 600;
  }}

  .images-cell {{
    min-width: 260px;
  }}

  .image-link {{
    margin-bottom: 6px;
  }}

  a {{
    color: #0563c1;
    text-decoration: underline;
  }}

  select,
  textarea {{
    box-sizing: border-box;
    width: 100%;
    min-width: 170px;
    padding: 6px;
    border: 1px solid #d6b656;
    background: #fff2cc;
  }}

  textarea {{
    min-height: 75px;
    resize: vertical;
  }}

  .field-label {{
    display: none;
  }}

  .missing {{
    color: #b91c1c;
    font-weight: 600;
  }}

  button {{
    padding: 10px 16px;
    margin-right: 8px;
    border: none;
    border-radius: 5px;
    background: #2f75b5;
    color: white;
    cursor: pointer;
  }}

  .danger-button {{
    background: #a61b1b;
  }}

  .codebook-table {{
    width: 100%;
  }}

  .codebook-table th {{
    position: static;
  }}
</style>
</head>

<body>
<nav class="tabs">
  {''.join(tab_buttons)}
</nav>

{readme}
{codebook}
{''.join(family_sections)}

<script>
function openTab(event, tabId) {{
  document.querySelectorAll(".tab-content").forEach(element => {{
    element.classList.remove("active");
  }});

  document.querySelectorAll(".tab-button").forEach(element => {{
    element.classList.remove("active");
  }});

  document.getElementById(tabId).classList.add("active");
  event.currentTarget.classList.add("active");
}}

function loadAnnotations() {{
  document.querySelectorAll(".annotation-input").forEach(element => {{
    const key = "driveanswer::" + element.dataset.key;
    const saved = localStorage.getItem(key);

    if (saved !== null) {{
      element.value = saved;
    }}

    element.addEventListener("change", () => {{
      localStorage.setItem(key, element.value);
    }});

    element.addEventListener("input", () => {{
      localStorage.setItem(key, element.value);
    }});
  }});
}}

function csvEscape(value) {{
  const text = String(value ?? "");

  if (
    text.includes(",") ||
    text.includes('"') ||
    text.includes("\\n")
  ) {{
    return '"' + text.replaceAll('"', '""') + '"';
  }}

  return text;
}}

function exportAnnotations() {{
  const rows = [[
    "development_case_id",
    "field_name",
    "value"
  ]];

  document.querySelectorAll(".annotation-input").forEach(element => {{
    const parts = element.dataset.key.split("::");

    rows.push([
      parts[0],
      parts.slice(1).join("::"),
      element.value
    ]);
  }});

  const csv = rows
    .map(row => row.map(csvEscape).join(","))
    .join("\\n");

  const blob = new Blob([csv], {{
    type: "text/csv;charset=utf-8"
  }});

  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");

  link.href = url;
  link.download = "track_a_review_annotations.csv";
  document.body.appendChild(link);
  link.click();
  link.remove();

  URL.revokeObjectURL(url);
}}

function clearAnnotations() {{
  const confirmed = window.confirm(
    "Delete all saved annotation selections and notes?"
  );

  if (!confirmed) {{
    return;
  }}

  Object.keys(localStorage)
    .filter(key => key.startsWith("driveanswer::"))
    .forEach(key => localStorage.removeItem(key));

  document.querySelectorAll(".annotation-input").forEach(element => {{
    element.value = "";
  }});
}}

loadAnnotations();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--development-dir",
        default="driveanswer_layer4_development_set",
    )

    parser.add_argument(
        "--nuscenes-root",
        default=str(
            Path.home()
            / "Desktop"
            / "nuscenes"
            / "v1.0-mini"
        ),
    )

    parser.add_argument(
        "--graph-dir",
        default=str(
            Path.home()
            / "Desktop"
            / "nuscenes"
            / "driveanswer_stage1_v2_world_truth_temporal"
            / "graphs"
        ),
    )

    parser.add_argument(
        "--project-root",
        default=str(
            Path.home()
            / "Desktop"
            / "nuscenes"
            / "driveanswer_world_truth_completion"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default="DriveAnswer_Track_A_Review_Package",
    )

    parser.add_argument(
        "--mode",
        choices=["symlink", "copy"],
        default="symlink",
        help=(
            "symlink uses almost no extra disk space; "
            "copy creates a fully independent package."
        ),
    )

    args = parser.parse_args()

    development_dir = Path(
        args.development_dir
    ).expanduser().resolve()

    nuscenes_root = Path(
        args.nuscenes_root
    ).expanduser().resolve()

    graph_dir = Path(
        args.graph_dir
    ).expanduser().resolve()

    project_root = Path(
        args.project_root
    ).expanduser().resolve()

    output_dir = Path(
        args.output_dir
    ).expanduser().resolve()

    package_files_dir = output_dir / "review_files"

    output_dir.mkdir(parents=True, exist_ok=True)
    package_files_dir.mkdir(parents=True, exist_ok=True)

    input_files = [
        development_dir
        / "layer4_primary_10_annotations_final.jsonl",
        development_dir
        / "layer4_backup_5_annotations_final.jsonl",
    ]

    records = []

    for input_file in input_files:
        if not input_file.exists():
            raise FileNotFoundError(
                f"Missing annotation file:\n{input_file}"
            )

        records.extend(load_jsonl(input_file))

    cases = []
    audit_rows = []
    missing = []

    for record in records:
        case_id = record.get("development_case_id")

        if not case_id:
            raise RuntimeError(
                "A record is missing development_case_id."
            )

        family = record.get("question_family")

        if family not in FAMILY_NAMES:
            raise RuntimeError(
                f"Unsupported question family: {family}"
            )

        role = (
            record.get("selection_role")
            or (
                "BACKUP"
                if "BACKUP" in case_id
                else "PRIMARY"
            )
        )

        case_dir = (
            package_files_dir
            / safe_name(case_id)
        )

        case_dir.mkdir(parents=True, exist_ok=True)

        graph_source = find_graph_path(
            record,
            graph_dir=graph_dir,
            project_root=project_root,
        )

        packaged_graph = None

        if graph_source and graph_source.exists():
            graph_destination = case_dir / "graph.json"

            create_link_or_copy(
                graph_source,
                graph_destination,
                args.mode,
            )

            packaged_graph = str(
                graph_destination.relative_to(output_dir)
            )
        else:
            missing.append(
                {
                    "case_id": case_id,
                    "type": "GRAPH",
                    "source": (
                        str(graph_source)
                        if graph_source
                        else None
                    ),
                }
            )

        image_sources = collect_images(
            record,
            nuscenes_root=nuscenes_root,
        )

        packaged_images = []

        for index, image_source in enumerate(
            image_sources,
            start=1,
        ):
            if not image_source.exists():
                missing.append(
                    {
                        "case_id": case_id,
                        "type": "IMAGE",
                        "source": str(image_source),
                    }
                )
                continue

            suffix = image_source.suffix.lower() or ".jpg"

            image_destination = (
                case_dir
                / f"image_{index:02d}{suffix}"
            )

            link_status = create_link_or_copy(
                image_source,
                image_destination,
                args.mode,
            )

            camera = (
                image_source.parent.name
                if image_source.parent.name.startswith("CAM_")
                else ""
            )

            packaged_images.append(
                {
                    "sequence_index": index,
                    "camera": camera,
                    "source_path": str(image_source),
                    "relative_path": str(
                        image_destination.relative_to(
                            output_dir
                        )
                    ),
                    "label": (
                        f"{index:02d} — {camera}"
                        if camera
                        else f"Image {index:02d}"
                    ),
                    "link_status": link_status,
                }
            )

        material = record.get(
            "manual_review_material",
            {},
        )

        details = {
            "label": record.get(
                "provisional_target_label",
                "",
            ),
            "semantic_signature": (
                record.get("semantic_signature")
                or record.get(
                    "source_candidate",
                    {},
                ).get("semantic_signature")
                or ""
            ),
            "distance_bucket": (
                record.get("distance_bucket")
                or record.get(
                    "source_candidate",
                    {},
                ).get("distance_bucket")
                or ""
            ),
            "evidence_route": (
                record.get(
                    "source_candidate",
                    {},
                ).get(
                    "development_evidence_route"
                )
                or material.get(
                    "spatial_evidence_policy",
                    {},
                ).get("evidence_route")
                or record.get("evidence_route")
                or ""
            ),
        }

        cases.append(
            {
                "development_case_id": case_id,
                "question_family": family,
                "selection_role": role,
                "details": details,
                "packaged_graph": packaged_graph,
                "packaged_images": packaged_images,
            }
        )

        audit_rows.append(
            {
                "development_case_id": case_id,
                "question_family": family,
                "selection_role": role,
                "graph_packaged": bool(packaged_graph),
                "expected_image_count": len(
                    image_sources
                ),
                "packaged_image_count": len(
                    packaged_images
                ),
                "status": (
                    "PASS"
                    if (
                        packaged_graph
                        and len(image_sources)
                        == len(packaged_images)
                    )
                    else "CHECK"
                ),
            }
        )

    family_rank = {
        family: index
        for index, family in enumerate(FAMILY_ORDER)
    }

    cases.sort(
        key=lambda case: (
            family_rank[case["question_family"]],
            0
            if case["selection_role"] == "PRIMARY"
            else 1,
            case["development_case_id"],
        )
    )

    audit = {
        "package_root": str(output_dir),
        "mode": args.mode,
        "case_count": len(cases),
        "graph_count": sum(
            bool(case["packaged_graph"])
            for case in cases
        ),
        "image_count": sum(
            len(case["packaged_images"])
            for case in cases
        ),
        "missing_count": len(missing),
        "missing_files": missing,
        "cases": audit_rows,
    }

    html_content = build_html(cases, audit)

    notebook_path = output_dir / "DriveAnswer_Track_A_Review.html"

    notebook_path.write_text(
        html_content,
        encoding="utf-8",
    )

    audit_path = output_dir / "package_audit.json"

    audit_path.write_text(
        json.dumps(audit, indent=2),
        encoding="utf-8",
    )

    csv_path = output_dir / "package_audit.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        fieldnames = [
            "development_case_id",
            "question_family",
            "selection_role",
            "graph_packaged",
            "expected_image_count",
            "packaged_image_count",
            "status",
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(audit_rows)

    print(json.dumps(audit, indent=2))

    print("\nPackage created:")
    print(output_dir)

    print("\nOpen the notebook with:")
    print(f'open "{notebook_path}"')


if __name__ == "__main__":
    main()
