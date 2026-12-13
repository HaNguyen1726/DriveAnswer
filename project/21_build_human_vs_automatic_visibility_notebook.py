#!/usr/bin/env python3

from __future__ import annotations

import argparse
import html
import json
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

AUDIT_DIR = (
    PROJECT_ROOT
    / "DriveAnswer_Layer3_Visibility_Audit"
)

MANIFEST = (
    AUDIT_DIR
    / "layer3_visibility_audit_manifest.jsonl"
)

HUMAN_EXPORT = (
    PROJECT_ROOT
    / "driveanswer_layer3_visibility_audit_export.json"
)

AUTOMATIC_REPORT = (
    AUDIT_DIR
    / "camera_specific_occlusion_test"
    / "camera_specific_occlusion_all_report.json"
)

OUTPUT_DIR = (
    AUDIT_DIR
    / "human_vs_automatic_visibility"
)

OUTPUT_HTML = (
    OUTPUT_DIR
    / "Human_vs_Automatic_Visibility.html"
)

OUTPUT_JOINED = (
    OUTPUT_DIR
    / "human_vs_automatic_visibility_joined.jsonl"
)

OUTPUT_SUMMARY = (
    OUTPUT_DIR
    / "human_vs_automatic_visibility_summary.json"
)


LABELS = [
    "VISIBLE",
    "PARTIALLY_VISIBLE",
    "AMBIGUOUS",
    "NOT_VISIBLE",
    "OUT_OF_VIEW",
]


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(path: Path):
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


def normalized_human_label(
    review: dict,
) -> str | None:
    value = (
        review.get("human_visibility")
        or ""
    ).strip()

    return value or None


def normalized_auto_label(
    report: dict,
) -> str | None:
    value = (
        report.get(
            "geometric_visibility_label"
        )
        or ""
    ).strip()

    return value or None


def labels_agree(
    human_label: str | None,
    auto_label: str | None,
) -> bool | None:
    if (
        human_label is None
        or auto_label is None
    ):
        return None

    if human_label == "OUT_OF_VIEW":
        return auto_label == "NOT_VISIBLE"

    return human_label == auto_label


def coarse_label(label: str | None):
    if label is None:
        return None

    if label in {
        "VISIBLE",
        "PARTIALLY_VISIBLE",
    }:
        return "ANSWERABLE_VISIBILITY"

    if label == "AMBIGUOUS":
        return "AMBIGUOUS_VISIBILITY"

    if label in {
        "NOT_VISIBLE",
        "OUT_OF_VIEW",
    }:
        return "UNAVAILABLE_VISIBILITY"

    return label


def relative_overlay_path(
    overlay_path: str | None,
) -> str | None:
    if not overlay_path:
        return None

    path = Path(overlay_path)

    try:
        return str(
            path.relative_to(OUTPUT_DIR)
        )
    except ValueError:
        try:
            return str(
                Path("..")
                / path.relative_to(
                    AUDIT_DIR
                )
            )
        except ValueError:
            return str(path)


def build_joined_rows() -> list[dict]:
    manifest_rows = load_jsonl(MANIFEST)

    manifest_by_id = {
        row["audit_id"]: row
        for row in manifest_rows
    }

    human_payload = load_json(
        HUMAN_EXPORT
    )

    human_reviews = (
        human_payload.get("reviews")
        or {}
    )

    automatic_payload = load_json(
        AUTOMATIC_REPORT
    )

    automatic_reports = (
        automatic_payload.get("reports")
        or []
    )

    automatic_by_id = {
        report["audit_id"]: report
        for report in automatic_reports
        if report.get("audit_id")
    }

    joined = []

    for audit_id, manifest in (
        manifest_by_id.items()
    ):
        human_review = (
            human_reviews.get(audit_id)
            or {}
        )

        automatic = (
            automatic_by_id.get(audit_id)
            or {}
        )

        human_label = (
            normalized_human_label(
                human_review
            )
        )

        auto_label = (
            normalized_auto_label(
                automatic
            )
        )

        agreement = labels_agree(
            human_label,
            auto_label,
        )

        coarse_human = coarse_label(
            human_label
        )

        coarse_auto = coarse_label(
            auto_label
        )

        joined.append({
            "audit_id": audit_id,
            "audit_index":
                manifest.get(
                    "audit_index"
                ),
            "category":
                manifest.get("category"),
            "semantic_group":
                manifest.get(
                    "semantic_group"
                ),
            "camera":
                manifest.get("camera"),
            "filename":
                manifest.get("filename"),
            "pixel_height":
                manifest.get(
                    "pixel_height"
                ),
            "pixel_height_bin":
                manifest.get(
                    "pixel_height_bin"
                ),
            "metadata_visibility":
                manifest.get(
                    "metadata_visibility"
                ),
            "raw_visibility":
                (
                    automatic.get(
                        "target",
                        {},
                    ).get(
                        "raw_visibility"
                    )
                ),
            "human_visibility":
                human_label,
            "automatic_visibility":
                auto_label,
            "human_coarse_visibility":
                coarse_human,
            "automatic_coarse_visibility":
                coarse_auto,
            "exact_agreement":
                agreement,
            "coarse_agreement": (
                (
                    coarse_human
                    == coarse_auto
                )
                if (
                    coarse_human
                    is not None
                    and coarse_auto
                    is not None
                )
                else None
            ),
            "foreground_overlap_fraction":
                automatic.get(
                    "foreground_overlap_fraction"
                ),
            "estimated_visible_fraction":
                automatic.get(
                    "estimated_visible_fraction"
                ),
            "num_lidar_pts":
                (
                    automatic.get(
                        "target",
                        {},
                    ).get(
                        "num_lidar_pts"
                    )
                ),
            "num_radar_pts":
                (
                    automatic.get(
                        "target",
                        {},
                    ).get(
                        "num_radar_pts"
                    )
                ),
            "human_identity_status":
                human_review.get(
                    "identity_status"
                ),
            "human_localization_status":
                human_review.get(
                    "localization_status"
                ),
            "human_failure_cause":
                human_review.get(
                    "failure_cause"
                ),
            "human_metadata_correct":
                human_review.get(
                    "metadata_correct"
                ),
            "human_usable_for_answerable":
                human_review.get(
                    "usable_for_answerable"
                ),
            "reviewer_notes":
                human_review.get(
                    "reviewer_notes"
                ),
            "diagnostic_overlay":
                automatic.get(
                    "diagnostic_overlay"
                ),
            "automatic_error":
                automatic.get("error"),
        })

    return joined


def confusion_matrix(
    rows: list[dict],
    human_field: str,
    automatic_field: str,
    labels: list[str],
) -> dict:
    matrix = {
        human: {
            automatic: 0
            for automatic in labels
        }
        for human in labels
    }

    for row in rows:
        human = row.get(human_field)
        automatic = row.get(
            automatic_field
        )

        if (
            human in matrix
            and automatic
            in matrix[human]
        ):
            matrix[human][automatic] += 1

    return matrix


def matrix_html(
    matrix: dict,
    labels: list[str],
) -> str:
    header = "".join(
        f"<th>{html.escape(label)}</th>"
        for label in labels
    )

    body = []

    for human in labels:
        cells = []

        for automatic in labels:
            value = matrix[
                human
            ][automatic]

            css_class = (
                "diagonal"
                if human == automatic
                else ""
            )

            cells.append(
                f"<td class='{css_class}'>"
                f"{value}</td>"
            )

        body.append(
            "<tr>"
            f"<th>{html.escape(human)}</th>"
            + "".join(cells)
            + "</tr>"
        )

    return (
        "<table class='matrix'>"
        "<thead><tr>"
        "<th>Human \\ Automatic</th>"
        f"{header}"
        "</tr></thead>"
        "<tbody>"
        + "".join(body)
        + "</tbody></table>"
    )


def create_summary(
    rows: list[dict],
) -> dict:
    labeled = [
        row
        for row in rows
        if row.get(
            "human_visibility"
        )
    ]

    comparable = [
        row
        for row in labeled
        if row.get(
            "automatic_visibility"
        )
    ]

    exact_matches = sum(
        row.get("exact_agreement")
        is True
        for row in comparable
    )

    coarse_matches = sum(
        row.get("coarse_agreement")
        is True
        for row in comparable
    )

    exact_accuracy = (
        exact_matches
        / len(comparable)
        if comparable
        else None
    )

    coarse_accuracy = (
        coarse_matches
        / len(comparable)
        if comparable
        else None
    )

    human_counts = Counter(
        row.get("human_visibility")
        for row in labeled
    )

    automatic_counts = Counter(
        row.get(
            "automatic_visibility"
        )
        for row in comparable
    )

    disagreement_causes = Counter(
        row.get(
            "human_failure_cause"
        )
        for row in comparable
        if (
            row.get("exact_agreement")
            is False
        )
    )

    by_group = {}

    for group in sorted(
        {
            row.get("semantic_group")
            for row in comparable
        }
    ):
        group_rows = [
            row
            for row in comparable
            if row.get(
                "semantic_group"
            ) == group
        ]

        group_matches = sum(
            row.get("exact_agreement")
            is True
            for row in group_rows
        )

        by_group[group] = {
            "count": len(group_rows),
            "exact_accuracy": (
                group_matches
                / len(group_rows)
                if group_rows
                else None
            ),
        }

    by_pixel_bin = {}

    for size_bin in sorted(
        {
            row.get(
                "pixel_height_bin"
            )
            for row in comparable
        }
    ):
        bin_rows = [
            row
            for row in comparable
            if row.get(
                "pixel_height_bin"
            ) == size_bin
        ]

        bin_matches = sum(
            row.get("exact_agreement")
            is True
            for row in bin_rows
        )

        by_pixel_bin[size_bin] = {
            "count": len(bin_rows),
            "exact_accuracy": (
                bin_matches
                / len(bin_rows)
                if bin_rows
                else None
            ),
        }

    return {
        "manifest_count":
            len(rows),
        "human_labeled_count":
            len(labeled),
        "automatic_success_count":
            len(
                [
                    row
                    for row in rows
                    if row.get(
                        "automatic_visibility"
                    )
                ]
            ),
        "comparable_count":
            len(comparable),
        "exact_match_count":
            exact_matches,
        "exact_accuracy":
            exact_accuracy,
        "coarse_match_count":
            coarse_matches,
        "coarse_accuracy":
            coarse_accuracy,
        "human_label_counts":
            dict(human_counts),
        "automatic_label_counts":
            dict(automatic_counts),
        "disagreement_failure_causes":
            dict(
                disagreement_causes
            ),
        "accuracy_by_semantic_group":
            by_group,
        "accuracy_by_pixel_height_bin":
            by_pixel_bin,
    }


def case_html(row: dict) -> str:
    audit_id = html.escape(
        str(row["audit_id"])
    )

    overlay = row.get(
        "diagnostic_overlay"
    )

    if overlay:
        overlay_path = (
            relative_overlay_path(
                overlay
            )
        )

        image_html = (
            f"<a href='{html.escape(overlay_path)}' "
            "target='_blank'>"
            f"<img src='{html.escape(overlay_path)}' "
            f"alt='{audit_id}'>"
            "</a>"
        )
    else:
        image_html = (
            "<div class='missing'>"
            "No automatic overlay available."
            "</div>"
        )

    exact = row.get(
        "exact_agreement"
    )

    if exact is True:
        status_class = "agree"
        status_text = "EXACT AGREEMENT"

    elif exact is False:
        status_class = "disagree"
        status_text = "DISAGREEMENT"

    else:
        status_class = "unlabeled"
        status_text = "NOT COMPARABLE"

    human_label = (
        row.get("human_visibility")
        or "UNLABELED"
    )

    auto_label = (
        row.get(
            "automatic_visibility"
        )
        or "NO RESULT"
    )

    raw_visibility = (
        row.get("raw_visibility")
        or {}
    )

    raw_level = (
        raw_visibility.get("level")
        or "UNKNOWN"
    )

    notes = (
        row.get("reviewer_notes")
        or ""
    )

    return f"""
<section class="case {status_class}"
 id="{audit_id}"
 data-agreement="{status_class}"
 data-human="{html.escape(human_label)}"
 data-auto="{html.escape(auto_label)}"
 data-group="{html.escape(str(row.get('semantic_group')))}"
 data-bin="{html.escape(str(row.get('pixel_height_bin')))}">

  <div class="case-header">
    <div>
      <h2>
        {html.escape(str(row.get('audit_index')))}.
        {audit_id}
      </h2>

      <p>
        <span class="badge">
          {html.escape(str(row.get('semantic_group')))}
        </span>

        <span class="badge">
          {html.escape(str(row.get('pixel_height_bin')))}
        </span>

        <span class="status {status_class}">
          {status_text}
        </span>
      </p>
    </div>

    <div class="metadata">
      <div>
        <strong>Category:</strong>
        {html.escape(str(row.get('category')))}
      </div>

      <div>
        <strong>Camera:</strong>
        {html.escape(str(row.get('camera')))}
      </div>

      <div>
        <strong>Pixel height:</strong>
        {html.escape(str(row.get('pixel_height')))}
      </div>

      <div>
        <strong>Raw visibility:</strong>
        {html.escape(str(raw_level))}
      </div>
    </div>
  </div>

  <div class="comparison">
    <div class="label-box human">
      <h3>Human annotation</h3>
      <div class="large-label">
        {html.escape(human_label)}
      </div>

      <p>
        Identity:
        <strong>
          {html.escape(str(row.get('human_identity_status')))}
        </strong>
      </p>

      <p>
        Localization:
        <strong>
          {html.escape(str(row.get('human_localization_status')))}
        </strong>
      </p>

      <p>
        Failure cause:
        <strong>
          {html.escape(str(row.get('human_failure_cause')))}
        </strong>
      </p>
    </div>

    <div class="label-box automatic">
      <h3>Automatic geometric label</h3>
      <div class="large-label">
        {html.escape(auto_label)}
      </div>

      <p>
        Foreground overlap:
        <strong>
          {html.escape(str(row.get('foreground_overlap_fraction')))}
        </strong>
      </p>

      <p>
        Estimated visible fraction:
        <strong>
          {html.escape(str(row.get('estimated_visible_fraction')))}
        </strong>
      </p>

      <p>
        LiDAR points:
        <strong>
          {html.escape(str(row.get('num_lidar_pts')))}
        </strong>
      </p>
    </div>
  </div>

  <div class="image-wrap">
    {image_html}
  </div>

  <div class="notes">
    <strong>Human notes:</strong>
    {html.escape(notes)}
  </div>

  <details>
    <summary>Full joined record</summary>
    <pre>
{html.escape(json.dumps(row, indent=2, ensure_ascii=False))}
    </pre>
  </details>
</section>
"""


def build_html(
    rows: list[dict],
    summary: dict,
) -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    exact_matrix = confusion_matrix(
        rows,
        "human_visibility",
        "automatic_visibility",
        LABELS,
    )

    coarse_labels = [
        "ANSWERABLE_VISIBILITY",
        "AMBIGUOUS_VISIBILITY",
        "UNAVAILABLE_VISIBILITY",
    ]

    coarse_matrix = confusion_matrix(
        rows,
        "human_coarse_visibility",
        "automatic_coarse_visibility",
        coarse_labels,
    )

    cards = "".join(
        case_html(row)
        for row in rows
    )

    exact_accuracy = (
        f"{100 * summary['exact_accuracy']:.1f}%"
        if summary.get(
            "exact_accuracy"
        ) is not None
        else "N/A"
    )

    coarse_accuracy = (
        f"{100 * summary['coarse_accuracy']:.1f}%"
        if summary.get(
            "coarse_accuracy"
        ) is not None
        else "N/A"
    )

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport"
 content="width=device-width,initial-scale=1">

<title>
DriveAnswer Human vs Automatic Visibility
</title>

<style>
:root {{
  --bg: #f4f4f1;
  --panel: #ffffff;
  --line: #d7d7d1;
  --text: #171717;
  --agree: #176b2c;
  --disagree: #a51f1f;
  --unknown: #666;
}}

* {{
  box-sizing: border-box;
}}

body {{
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family:
    Arial,
    Helvetica,
    sans-serif;
}}

header {{
  position: sticky;
  top: 0;
  z-index: 10;
  padding: 14px 20px;
  background: rgba(255,255,255,.97);
  border-bottom: 1px solid var(--line);
}}

header h1 {{
  margin: 0 0 8px;
  font-size: 22px;
}}

.toolbar {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}}

input,
select {{
  padding: 8px;
  border: 1px solid #999;
  background: white;
}}

main {{
  max-width: 1500px;
  margin: 0 auto;
  padding: 20px;
}}

.summary,
.case {{
  background: var(--panel);
  border: 1px solid var(--line);
  margin-bottom: 22px;
  padding: 18px;
}}

.metrics {{
  display: grid;
  grid-template-columns:
    repeat(4, minmax(180px, 1fr));
  gap: 12px;
}}

.metric {{
  border: 1px solid var(--line);
  padding: 14px;
}}

.metric .number {{
  display: block;
  font-size: 27px;
  font-weight: 700;
}}

.matrices {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 18px;
  margin-top: 18px;
}}

.matrix {{
  border-collapse: collapse;
  width: 100%;
}}

.matrix th,
.matrix td {{
  border: 1px solid var(--line);
  padding: 7px;
  text-align: center;
}}

.matrix .diagonal {{
  background: #e2f3e6;
  font-weight: 700;
}}

.case {{
  border-left-width: 7px;
}}

.case.agree {{
  border-left-color: var(--agree);
}}

.case.disagree {{
  border-left-color: var(--disagree);
}}

.case.unlabeled {{
  border-left-color: var(--unknown);
}}

.case-header {{
  display: flex;
  justify-content: space-between;
  gap: 20px;
  border-bottom: 1px solid var(--line);
  margin-bottom: 14px;
}}

.case-header h2 {{
  margin: 0;
  font-size: 18px;
}}

.metadata {{
  min-width: 310px;
  font-size: 13px;
}}

.badge,
.status {{
  display: inline-block;
  margin-right: 6px;
  padding: 3px 7px;
  border-radius: 4px;
  background: #eee;
  font-size: 12px;
  font-weight: 700;
}}

.status.agree {{
  background: #dff1e3;
  color: var(--agree);
}}

.status.disagree {{
  background: #f4dddd;
  color: var(--disagree);
}}

.status.unlabeled {{
  color: var(--unknown);
}}

.comparison {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 14px;
}}

.label-box {{
  border: 1px solid var(--line);
  padding: 14px;
}}

.label-box h3 {{
  margin-top: 0;
}}

.large-label {{
  font-size: 22px;
  font-weight: 700;
  margin-bottom: 12px;
}}

.image-wrap {{
  background: #111;
  text-align: center;
  margin-top: 14px;
}}

.image-wrap img {{
  display: block;
  max-width: 100%;
  max-height: 800px;
  margin: auto;
}}

.missing {{
  color: white;
  padding: 80px;
}}

.notes {{
  margin-top: 12px;
  padding: 10px;
  background: #f2f2ef;
}}

pre {{
  overflow-x: auto;
  max-height: 460px;
  background: #f0f0ed;
  padding: 10px;
}}

.hidden {{
  display: none !important;
}}

@media (max-width: 900px) {{
  .metrics,
  .matrices,
  .comparison {{
    grid-template-columns: 1fr;
  }}

  .case-header {{
    display: block;
  }}

  .metadata {{
    min-width: 0;
    margin-top: 10px;
  }}
}}
</style>
</head>

<body>
<header>
  <h1>
    DriveAnswer Human vs Automatic Visibility
  </h1>

  <div class="toolbar">
    <input
      id="searchBox"
      type="search"
      placeholder="Search audit ID, category, notes">

    <select id="agreementFilter">
      <option value="">
        All comparison states
      </option>
      <option value="agree">
        Exact agreement
      </option>
      <option value="disagree">
        Disagreement
      </option>
      <option value="unlabeled">
        Not comparable
      </option>
    </select>

    <select id="humanFilter">
      <option value="">
        All human labels
      </option>
      {
        ''.join(
            f"<option value='{label}'>"
            f"{label}</option>"
            for label in LABELS
        )
      }
    </select>

    <select id="autoFilter">
      <option value="">
        All automatic labels
      </option>
      {
        ''.join(
            f"<option value='{label}'>"
            f"{label}</option>"
            for label in LABELS
        )
      }
    </select>
  </div>
</header>

<main>
<section class="summary">
  <h2>Comparison summary</h2>

  <div class="metrics">
    <div class="metric">
      <span class="number">
        {summary['human_labeled_count']}
      </span>
      Human-labeled observations
    </div>

    <div class="metric">
      <span class="number">
        {summary['comparable_count']}
      </span>
      Comparable observations
    </div>

    <div class="metric">
      <span class="number">
        {exact_accuracy}
      </span>
      Exact-label agreement
    </div>

    <div class="metric">
      <span class="number">
        {coarse_accuracy}
      </span>
      Coarse answerability agreement
    </div>
  </div>

  <div class="matrices">
    <div>
      <h3>Exact visibility confusion matrix</h3>
      {matrix_html(exact_matrix, LABELS)}
    </div>

    <div>
      <h3>
        Coarse answerability confusion matrix
      </h3>
      {
        matrix_html(
            coarse_matrix,
            coarse_labels,
        )
      }
    </div>
  </div>

  <details>
    <summary>Full numerical summary</summary>
    <pre>
{html.escape(json.dumps(summary, indent=2))}
    </pre>
  </details>
</section>

{cards}
</main>

<script>
function applyFilters() {{
  const query =
    document
      .getElementById("searchBox")
      .value
      .toLowerCase();

  const agreement =
    document
      .getElementById(
        "agreementFilter"
      )
      .value;

  const human =
    document
      .getElementById(
        "humanFilter"
      )
      .value;

  const automatic =
    document
      .getElementById(
        "autoFilter"
      )
      .value;

  document
    .querySelectorAll(".case")
    .forEach(section => {{
      const matchesQuery =
        !query
        || section
          .innerText
          .toLowerCase()
          .includes(query);

      const matchesAgreement =
        !agreement
        || section.dataset.agreement
          === agreement;

      const matchesHuman =
        !human
        || section.dataset.human
          === human;

      const matchesAuto =
        !automatic
        || section.dataset.auto
          === automatic;

      section.classList.toggle(
        "hidden",
        !(
          matchesQuery
          && matchesAgreement
          && matchesHuman
          && matchesAuto
        )
      );
    }});
}}

document
  .getElementById("searchBox")
  .addEventListener(
    "input",
    applyFilters
  );

document
  .getElementById("agreementFilter")
  .addEventListener(
    "change",
    applyFilters
  );

document
  .getElementById("humanFilter")
  .addEventListener(
    "change",
    applyFilters
  );

document
  .getElementById("autoFilter")
  .addEventListener(
    "change",
    applyFilters
  );
</script>
</body>
</html>
"""

    OUTPUT_HTML.write_text(
        document,
        encoding="utf-8",
    )


def main() -> None:
    global HUMAN_EXPORT
    global AUTOMATIC_REPORT

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--human-export",
        type=Path,
        default=HUMAN_EXPORT,
    )

    parser.add_argument(
        "--automatic-report",
        type=Path,
        default=AUTOMATIC_REPORT,
    )

    args = parser.parse_args()

    HUMAN_EXPORT = args.human_export
    AUTOMATIC_REPORT = (
        args.automatic_report
    )

    rows = build_joined_rows()

    summary = create_summary(rows)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_jsonl(
        OUTPUT_JOINED,
        rows,
    )

    OUTPUT_SUMMARY.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    build_html(
        rows,
        summary,
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print()
    print("Wrote:")
    print(OUTPUT_HTML)
    print(OUTPUT_JOINED)
    print(OUTPUT_SUMMARY)


if __name__ == "__main__":
    main()
