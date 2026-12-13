#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import html
import json
import math
import shutil
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


EXPECTED_FAMILIES = [
    "QF_SPATIAL_RELATION",
    "QF_MAP_RELATION",
    "QF_RELATIVE_MOTION",
    "QF_PAIRWISE_DISTANCE_CHANGE",
    "QF_TEMPORAL_RELATION_PERSISTENCE",
    "QF_TEMPORAL_RELATION_TRANSITION",
    "QF_CROSS_VIEW_RECOVERY",
]

TEMPORAL_FAMILIES = {
    "QF_RELATIVE_MOTION",
    "QF_PAIRWISE_DISTANCE_CHANGE",
    "QF_TEMPORAL_RELATION_PERSISTENCE",
    "QF_TEMPORAL_RELATION_TRANSITION",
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


def safe_name(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_." else "_"
        for character in value
    )


def material(row: dict) -> dict:
    return row.get("manual_review_material") or {}


def temporal_trace(row: dict) -> dict:
    return material(row).get("temporal_trace") or {}


def case_image_filenames(row: dict) -> list[str]:
    trace = temporal_trace(row)
    filenames = (
        trace.get("image_filenames")
        or material(row).get("image_filenames")
        or []
    )
    return list(dict.fromkeys(filenames))


def observations_by_filename(row: dict) -> dict[str, list[dict]]:
    trace = temporal_trace(row)
    observations = (
        trace.get("observation_records")
        or material(row).get("observation_records")
        or []
    )

    grouped = defaultdict(list)
    for observation in observations:
        filename = observation.get("filename")
        if filename:
            grouped[str(filename)].append(observation)
    return grouped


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


def font():
    try:
        return ImageFont.truetype("Arial.ttf", 20)
    except Exception:
        return ImageFont.load_default()


def role_color(role: str | None) -> tuple[int, int, int]:
    if role == "ENDPOINT_A":
        return (255, 80, 80)
    if role == "ENDPOINT_B":
        return (80, 160, 255)
    return (255, 210, 70)


def overlay_image(
    source_path: Path,
    observations: list[dict],
    output_path: Path,
    frame_number: int,
    timestamp: int | None,
) -> None:
    image = Image.open(source_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    label_font = font()

    for observation in observations:
        bbox = observation.get("bbox_2d")
        if not (
            isinstance(bbox, (list, tuple))
            and len(bbox) == 4
            and all(isinstance(value, (int, float)) for value in bbox)
        ):
            continue

        x1, y1, x2, y2 = [float(value) for value in bbox]
        color = role_color(observation.get("entity_role"))

        for width in range(4):
            draw.rectangle(
                [x1 - width, y1 - width, x2 + width, y2 + width],
                outline=color,
            )

        label_parts = [
            observation.get("entity_role"),
            observation.get("category"),
        ]
        label = " | ".join(str(part) for part in label_parts if part)

        if label:
            left = max(0, int(x1))
            top = max(0, int(y1) - 28)
            text_box = draw.textbbox((left, top), label, font=label_font)
            draw.rectangle(text_box, fill=(0, 0, 0))
            draw.text((left, top), label, fill=color, font=label_font)

    header = f"Frame {frame_number}"
    if timestamp is not None:
        header += f"  |  {timestamp}"

    header_box = draw.textbbox((12, 12), header, font=label_font)
    draw.rectangle(header_box, fill=(0, 0, 0))
    draw.text((12, 12), header, fill=(255, 255, 255), font=label_font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=92)


def json_pre(value) -> str:
    return html.escape(json.dumps(value, indent=2, ensure_ascii=False))


def evidence_html(row: dict) -> str:
    units = (
        row.get("layer4_annotation", {})
        .get("required_evidence_units", [])
    )

    if not units:
        return "<p class='muted'>No required-evidence units recorded.</p>"

    items = []
    for unit in units:
        mandatory = "Mandatory" if unit.get("mandatory") else "Optional"
        items.append(
            "<li><strong>{}</strong>: {} "
            "<span class='badge'>{}</span></li>".format(
                html.escape(str(unit.get("evidence_unit_id", ""))),
                html.escape(str(unit.get("description", ""))),
                mandatory,
            )
        )
    return "<ul>" + "".join(items) + "</ul>"


def image_gallery_html(
    row: dict,
    assets_dir: Path,
    output_dir: Path,
    nuscenes_root: Path,
    project_root: Path,
) -> tuple[str, list[str]]:
    case_id = str(row.get("development_case_id", "case"))
    filenames = case_image_filenames(row)
    grouped = observations_by_filename(row)
    trace = temporal_trace(row)
    selected_timestamps = trace.get("selected_timestamps") or []

    cards = []
    missing = []

    for index, filename in enumerate(filenames):
        source_path = resolve_image_path(
            filename,
            nuscenes_root=nuscenes_root,
            project_root=project_root,
        )

        if source_path is None:
            missing.append(filename)
            cards.append(
                "<div class='image-card missing'>"
                f"<strong>Frame {index + 1}</strong>"
                f"<p>{html.escape(filename)}</p>"
                "<p>Image not found.</p>"
                "</div>"
            )
            continue

        timestamp = (
            selected_timestamps[index]
            if index < len(selected_timestamps)
            else next(
                (
                    observation.get("timestamp")
                    for observation in grouped.get(filename, [])
                    if observation.get("timestamp") is not None
                ),
                None,
            )
        )

        output_name = (
            f"{safe_name(case_id)}__{index + 1:02d}__"
            f"{safe_name(source_path.name)}"
        )
        overlay_path = assets_dir / output_name

        overlay_image(
            source_path=source_path,
            observations=grouped.get(filename, []),
            output_path=overlay_path,
            frame_number=index + 1,
            timestamp=timestamp,
        )

        relative = overlay_path.relative_to(output_dir)
        cards.append(
            "<figure class='image-card'>"
            f"<a href='{html.escape(str(relative))}' target='_blank'>"
            f"<img src='{html.escape(str(relative))}' "
            f"alt='{html.escape(case_id)} frame {index + 1}'>"
            "</a>"
            f"<figcaption>Frame {index + 1}"
            + (f" · {timestamp}" if timestamp is not None else "")
            + f"<br><span>{html.escape(filename)}</span></figcaption>"
            "</figure>"
        )

    if not cards:
        cards.append(
            "<div class='image-card missing'>No image filenames recorded.</div>"
        )

    return "<div class='gallery'>" + "".join(cards) + "</div>", missing


def case_html(
    row: dict,
    assets_dir: Path,
    output_dir: Path,
    nuscenes_root: Path,
    project_root: Path,
) -> tuple[str, list[str]]:
    case_id = str(row.get("development_case_id", "UNKNOWN_CASE"))
    family = str(row.get("question_family", "UNKNOWN"))
    role = str(row.get("selection_role", ""))
    annotation = row.get("layer4_annotation") or {}
    source = row.get("source_candidate") or {}
    truth = source.get("world_truth_fact") or {}
    trace = temporal_trace(row)

    gallery, missing = image_gallery_html(
        row=row,
        assets_dir=assets_dir,
        output_dir=output_dir,
        nuscenes_root=nuscenes_root,
        project_root=project_root,
    )

    question = annotation.get("question_text") or ""
    answer = annotation.get("reference_answer")
    semantic_signature = (
        row.get("selection_quality", {})
        .get("semantic_signature")
    )

    camera = trace.get("selected_camera")
    timestamps = trace.get("selected_timestamps") or []

    escaped_id = html.escape(case_id)

    section = f"""
<section class="case" id="{escaped_id}" data-family="{html.escape(family)}">
  <div class="case-header">
    <div>
      <h2>{escaped_id}</h2>
      <p>
        <span class="family">{html.escape(family)}</span>
        <span class="badge">{html.escape(role)}</span>
      </p>
    </div>
    <div class="case-meta">
      <div><strong>Camera:</strong> {html.escape(str(camera))}</div>
      <div><strong>Frames:</strong> {len(timestamps) if timestamps else len(case_image_filenames(row))}</div>
      <div><strong>Signature:</strong> {html.escape(str(semantic_signature))}</div>
    </div>
  </div>

  <div class="question-block">
    <h3>Question</h3>
    <p>{html.escape(str(question))}</p>
    <h3>Provisional answer</h3>
    <p class="answer">{html.escape(str(answer))}</p>
  </div>

  {gallery}

  <div class="two-column">
    <div>
      <h3>Required evidence</h3>
      {evidence_html(row)}
    </div>
    <div>
      <h3>World-truth fact</h3>
      <pre>{json_pre(truth)}</pre>
    </div>
  </div>

  <details>
    <summary>Temporal trace and source candidate</summary>
    <h4>Selected timestamps</h4>
    <pre>{json_pre(timestamps)}</pre>
    <h4>Source candidate</h4>
    <pre>{json_pre(source)}</pre>
  </details>

  <div class="review-panel">
    <h3>Human review</h3>
    <div class="review-grid">
      <label><input type="checkbox" data-field="question_text_verified"> Question wording verified</label>
      <label><input type="checkbox" data-field="grounding_verified"> Entity grounding verified</label>
      <label><input type="checkbox" data-field="reference_answer_verified"> Reference answer verified</label>

      <label>Sufficiency
        <select data-field="sufficiency_label">
          <option value="">Unassigned</option>
          <option value="SUFFICIENT">SUFFICIENT</option>
          <option value="AMBIGUOUS">AMBIGUOUS</option>
          <option value="INSUFFICIENT">INSUFFICIENT</option>
          <option value="UNAVAILABLE">UNAVAILABLE</option>
        </select>
      </label>

      <label>Answer target
        <select data-field="answer_or_abstain_target">
          <option value="">Unassigned</option>
          <option value="ANSWER">ANSWER</option>
          <option value="ABSTAIN">ABSTAIN</option>
        </select>
      </label>

      <label>Decision
        <select data-field="human_review_decision">
          <option value="PENDING">PENDING</option>
          <option value="ACCEPT">ACCEPT</option>
          <option value="REVISE">REVISE</option>
          <option value="REJECT">REJECT</option>
        </select>
      </label>
    </div>

    <label>Annotator
      <input type="text" data-field="primary_annotator">
    </label>

    <label>Ambiguity notes
      <textarea data-field="ambiguity_notes"></textarea>
    </label>

    <label>Annotator notes
      <textarea data-field="annotator_notes"></textarea>
    </label>

    <label>Revision notes
      <textarea data-field="revision_notes"></textarea>
    </label>

    <div class="case-actions">
      <button type="button" onclick="saveCase('{escaped_id}')">Save this case</button>
      <span class="save-status" id="status-{escaped_id}"></span>
    </div>
  </div>
</section>
"""
    return section, missing


def build_html(
    rows: list[dict],
    output_dir: Path,
    nuscenes_root: Path,
    project_root: Path,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = output_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    family_counts = Counter(
        row.get("question_family", "UNKNOWN")
        for row in rows
    )

    case_sections = []
    missing_images = []

    for row in rows:
        section, missing = case_html(
            row=row,
            assets_dir=assets_dir,
            output_dir=output_dir,
            nuscenes_root=nuscenes_root,
            project_root=project_root,
        )
        case_sections.append(section)
        missing_images.extend(missing)

    family_options = "".join(
        f"<option value='{html.escape(family)}'>"
        f"{html.escape(family)} ({family_counts.get(family, 0)})"
        "</option>"
        for family in EXPECTED_FAMILIES
        if family_counts.get(family, 0)
    )

    coverage_rows = "".join(
        f"<tr><td>{html.escape(family)}</td><td>{family_counts.get(family, 0)}</td></tr>"
        for family in EXPECTED_FAMILIES
    )

    initial_data = {
        str(row.get("development_case_id")): {
            "question_family": row.get("question_family"),
            "selection_role": row.get("selection_role"),
            "question_text": (
                row.get("layer4_annotation", {})
                .get("question_text")
            ),
            "reference_answer": (
                row.get("layer4_annotation", {})
                .get("reference_answer")
            ),
        }
        for row in rows
    }

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DriveAnswer Layer-4 Review Notebook</title>
<style>
:root {{
  --bg: #f5f5f2;
  --panel: #ffffff;
  --text: #171717;
  --muted: #666;
  --line: #d8d8d2;
  --accent: #222;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: Arial, Helvetica, sans-serif;
  line-height: 1.45;
}}
header {{
  position: sticky;
  top: 0;
  z-index: 10;
  background: rgba(255,255,255,.97);
  border-bottom: 1px solid var(--line);
  padding: 14px 22px;
}}
header h1 {{ margin: 0 0 8px; font-size: 22px; }}
.toolbar {{
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
}}
.toolbar input, .toolbar select, button {{
  padding: 8px 10px;
  border: 1px solid #aaa;
  border-radius: 4px;
  background: white;
}}
button {{ cursor: pointer; font-weight: 600; }}
main {{ max-width: 1500px; margin: 0 auto; padding: 22px; }}
.summary {{
  background: var(--panel);
  border: 1px solid var(--line);
  padding: 18px;
  margin-bottom: 22px;
}}
.summary table {{ border-collapse: collapse; width: 100%; }}
.summary td, .summary th {{
  border-bottom: 1px solid var(--line);
  padding: 7px;
  text-align: left;
}}
.case {{
  background: var(--panel);
  border: 1px solid var(--line);
  padding: 20px;
  margin-bottom: 28px;
}}
.case-header {{
  display: flex;
  justify-content: space-between;
  gap: 24px;
  border-bottom: 1px solid var(--line);
  margin-bottom: 16px;
}}
.case-header h2 {{ margin: 0; font-size: 20px; }}
.case-meta {{ min-width: 280px; font-size: 14px; }}
.family {{
  display: inline-block;
  padding: 4px 8px;
  border: 1px solid #222;
  border-radius: 999px;
  font-weight: 700;
}}
.badge {{
  display: inline-block;
  margin-left: 6px;
  padding: 2px 6px;
  background: #eee;
  border-radius: 3px;
  font-size: 12px;
}}
.question-block {{
  border-left: 5px solid #222;
  padding: 8px 16px;
  margin: 14px 0 20px;
}}
.question-block h3 {{ margin: 5px 0; font-size: 14px; text-transform: uppercase; }}
.question-block p {{ margin: 4px 0 12px; font-size: 18px; }}
.answer {{ font-weight: 700; }}
.gallery {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(270px, 1fr));
  gap: 12px;
  margin: 16px 0 22px;
}}
.image-card {{
  margin: 0;
  border: 1px solid var(--line);
  background: #fafafa;
}}
.image-card img {{
  width: 100%;
  height: auto;
  display: block;
}}
.image-card figcaption {{
  padding: 8px;
  font-size: 12px;
  overflow-wrap: anywhere;
}}
.image-card figcaption span {{ color: var(--muted); }}
.missing {{ padding: 16px; }}
.two-column {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 18px;
}}
pre {{
  background: #f3f3f0;
  padding: 12px;
  overflow-x: auto;
  max-height: 420px;
  font-size: 12px;
}}
.review-panel {{
  margin-top: 20px;
  padding: 16px;
  border: 2px solid #222;
}}
.review-grid {{
  display: grid;
  grid-template-columns: repeat(3, minmax(220px,1fr));
  gap: 12px;
  margin-bottom: 12px;
}}
.review-panel label {{
  display: block;
  margin: 10px 0;
  font-weight: 600;
}}
.review-panel input[type=text],
.review-panel select,
.review-panel textarea {{
  width: 100%;
  margin-top: 5px;
  padding: 8px;
  border: 1px solid #aaa;
}}
.review-panel textarea {{ min-height: 76px; }}
.case-actions {{
  display: flex;
  align-items: center;
  gap: 10px;
}}
.save-status {{ color: #176b2c; font-weight: 700; }}
.muted {{ color: var(--muted); }}
.hidden {{ display: none !important; }}
@media (max-width: 900px) {{
  .two-column, .review-grid {{ grid-template-columns: 1fr; }}
  .case-header {{ display: block; }}
  .case-meta {{ min-width: 0; margin-top: 10px; }}
}}
</style>
</head>
<body>
<header>
  <h1>DriveAnswer Layer-4 Review Notebook</h1>
  <div class="toolbar">
    <input id="searchBox" type="search" placeholder="Search case, family, answer">
    <select id="familyFilter">
      <option value="">All families</option>
      {family_options}
    </select>
    <select id="roleFilter">
      <option value="">Primary + backup</option>
      <option value="PRIMARY">Primary only</option>
      <option value="BACKUP">Backup only</option>
    </select>
    <button type="button" onclick="exportReviews()">Export review JSON</button>
    <button type="button" onclick="clearReviews()">Clear saved reviews</button>
    <span id="globalStatus"></span>
  </div>
</header>

<main>
<section class="summary">
  <h2>Development-set coverage</h2>
  <p>Total cases: <strong>{len(rows)}</strong></p>
  <table>
    <thead><tr><th>Question family</th><th>Cases</th></tr></thead>
    <tbody>{coverage_rows}</tbody>
  </table>
  <p class="muted">
    Review data are saved in this browser's local storage. Use
    <strong>Export review JSON</strong> to create a portable annotation file.
  </p>
</section>

{''.join(case_sections)}
</main>

<script>
const baseCases = {json.dumps(initial_data, ensure_ascii=False)};
const storageKey = "driveanswer_layer4_review_v2";

function readReviews() {{
  try {{
    return JSON.parse(localStorage.getItem(storageKey) || "{{}}");
  }} catch (error) {{
    return {{}};
  }}
}}

function writeReviews(reviews) {{
  localStorage.setItem(storageKey, JSON.stringify(reviews));
}}

function fieldValue(element) {{
  if (element.type === "checkbox") return element.checked;
  return element.value;
}}

function setFieldValue(element, value) {{
  if (element.type === "checkbox") {{
    element.checked = Boolean(value);
  }} else {{
    element.value = value ?? "";
  }}
}}

function saveCase(caseId) {{
  const section = document.getElementById(caseId);
  const reviews = readReviews();
  const review = reviews[caseId] || {{}};

  section.querySelectorAll("[data-field]").forEach(element => {{
    review[element.dataset.field] = fieldValue(element);
  }});

  reviews[caseId] = review;
  writeReviews(reviews);

  const status = document.getElementById("status-" + caseId);
  status.textContent = "Saved locally";
  setTimeout(() => status.textContent = "", 1800);
  updateGlobalStatus();
}}

function loadReviews() {{
  const reviews = readReviews();

  document.querySelectorAll(".case").forEach(section => {{
    const review = reviews[section.id] || {{}};
    section.querySelectorAll("[data-field]").forEach(element => {{
      if (Object.prototype.hasOwnProperty.call(review, element.dataset.field)) {{
        setFieldValue(element, review[element.dataset.field]);
      }}
    }});
  }});

  updateGlobalStatus();
}}

function updateGlobalStatus() {{
  const reviews = readReviews();
  const saved = Object.keys(reviews).length;
  document.getElementById("globalStatus").textContent =
    `${{saved}} / {len(rows)} cases saved`;
}}

function exportReviews() {{
  document.querySelectorAll(".case").forEach(section => saveCase(section.id));

  const payload = {{
    schema_version: "driveanswer_layer4_html_review_v1",
    exported_at: new Date().toISOString(),
    source_cases: baseCases,
    reviews: readReviews()
  }};

  const blob = new Blob(
    [JSON.stringify(payload, null, 2)],
    {{type: "application/json"}}
  );
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "driveanswer_layer4_review_export.json";
  anchor.click();
  URL.revokeObjectURL(url);
}}

function clearReviews() {{
  if (!confirm("Clear all locally saved review fields?")) return;
  localStorage.removeItem(storageKey);
  document.querySelectorAll("[data-field]").forEach(element => {{
    if (element.type === "checkbox") element.checked = false;
    else if (element.dataset.field === "human_review_decision")
      element.value = "PENDING";
    else element.value = "";
  }});
  updateGlobalStatus();
}}

function applyFilters() {{
  const query = document.getElementById("searchBox").value.toLowerCase();
  const family = document.getElementById("familyFilter").value;
  const role = document.getElementById("roleFilter").value;

  document.querySelectorAll(".case").forEach(section => {{
    const text = section.innerText.toLowerCase();
    const matchesQuery = !query || text.includes(query);
    const matchesFamily = !family || section.dataset.family === family;
    const base = baseCases[section.id] || {{}};
    const matchesRole = !role || base.selection_role === role;

    section.classList.toggle(
      "hidden",
      !(matchesQuery && matchesFamily && matchesRole)
    );
  }});
}}

document.getElementById("searchBox").addEventListener("input", applyFilters);
document.getElementById("familyFilter").addEventListener("change", applyFilters);
document.getElementById("roleFilter").addEventListener("change", applyFilters);

loadReviews();
</script>
</body>
</html>
"""

    html_path = output_dir / "DriveAnswer_Layer4_Review_Notebook.html"
    html_path.write_text(document, encoding="utf-8")

    summary = {
        "html_path": str(html_path),
        "case_count": len(rows),
        "family_counts": dict(sorted(family_counts.items())),
        "missing_image_count": len(missing_images),
        "missing_images": missing_images,
        "assets_directory": str(assets_dir),
    }

    (output_dir / "build_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--project-root",
        default="/Users/b845s937/Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    parser.add_argument(
        "--development-dir",
        default="driveanswer_layer4_development_set_v2",
    )
    parser.add_argument(
        "--nuscenes-root",
        default="/Users/b845s937/Desktop/nuscenes/v1.0-mini",
    )
    parser.add_argument(
        "--output-dir",
        default="DriveAnswer_Layer4_HTML_Review",
    )

    args = parser.parse_args()

    project_root = Path(args.project_root)
    development_dir = project_root / args.development_dir
    nuscenes_root = Path(args.nuscenes_root)
    output_dir = project_root / args.output_dir

    primary_path = (
        development_dir
        / "layer4_primary_12_annotations_semantic_fixed.jsonl"
    )
    backup_path = (
        development_dir
        / "layer4_backup_6_annotations_semantic_fixed.jsonl"
    )

    rows = load_jsonl(primary_path) + load_jsonl(backup_path)

    summary = build_html(
        rows=rows,
        output_dir=output_dir,
        nuscenes_root=nuscenes_root,
        project_root=project_root,
    )

    print(json.dumps(summary, indent=2))
    print()
    print("Open:")
    print(output_dir / "DriveAnswer_Layer4_Review_Notebook.html")


if __name__ == "__main__":
    main()
