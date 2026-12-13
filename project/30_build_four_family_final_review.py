#!/usr/bin/env python3

from __future__ import annotations

import argparse
import html
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

STATIC_CANDIDATES = (
    ROOT
    / "DriveAnswer_Five_Family_Calibration_Review_v2"
    / "five_family_40_each_grounded_candidates.jsonl"
)

TEMPORAL_CANDIDATES = (
    ROOT
    / "DriveAnswer_Phase1_Temporal_Sequence_Review"
    / "temporal_sequence_review_candidates.jsonl"
)

OUTPUT_DIR = (
    ROOT
    / "DriveAnswer_Four_Family_Final_Review"
)

OUTPUT_JSONL = OUTPUT_DIR / "four_family_candidates.jsonl"
OUTPUT_HTML = OUTPUT_DIR / "DriveAnswer_Four_Family_Review.html"
OUTPUT_SUMMARY = OUTPUT_DIR / "four_family_summary.json"

PER_FAMILY = 40
SEED = 42

TARGET_FAMILIES = [
    "QF_SPATIAL_RELATION",
    "QF_MAP_RELATION",
    "QF_MOTION_STATE",
    "QF_TEMPORAL_RELATION_CHANGE",
]

TEMPORAL_CHANGE_SOURCE_FAMILIES = {
    "QF_TEMPORAL_RELATION_PERSISTENCE",
    "QF_TEMPORAL_RELATION_TRANSITION",
    "QF_PAIRWISE_DISTANCE_CHANGE",
}


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(path)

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


def load_json_optional(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}

    with path.open(encoding="utf-8") as file:
        payload = json.load(file)

    if isinstance(payload, dict):
        reviews = payload.get("reviews")

        if isinstance(reviews, dict):
            return reviews

    return {}


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(
                json.dumps(row, ensure_ascii=False)
                + "\n"
            )


def normalize_temporal_family(row: dict) -> str | None:
    family = (
        row.get("question_family")
        or row.get("family")
    )

    if family == "QF_RELATIVE_MOTION":
        return "QF_MOTION_STATE"

    if family in TEMPORAL_CHANGE_SOURCE_FAMILIES:
        return "QF_TEMPORAL_RELATION_CHANGE"

    return None


def prepare_static_rows() -> list[dict]:
    output = []

    for row in load_jsonl(STATIC_CANDIDATES):
        family = row.get("family")

        if family not in {
            "QF_SPATIAL_RELATION",
            "QF_MAP_RELATION",
        }:
            continue

        frames = row.get("frames") or []

        if not frames:
            continue

        row = dict(row)
        row["normalized_family"] = family
        row["source_family"] = family
        row["source_type"] = "STATIC_GROUNDED"
        output.append(row)

    return output


def prepare_temporal_rows() -> list[dict]:
    output = []

    for row in load_jsonl(TEMPORAL_CANDIDATES):
        normalized = normalize_temporal_family(row)

        if normalized is None:
            continue

        frames = row.get("frames") or []

        if len(frames) != 5:
            continue

        timestamps = [
            frame.get("timestamp")
            for frame in frames
        ]

        if any(
            not isinstance(value, (int, float))
            for value in timestamps
        ):
            continue

        ordered_frames = sorted(
            frames,
            key=lambda frame: int(frame["timestamp"]),
        )

        ordered_timestamps = [
            int(frame["timestamp"])
            for frame in ordered_frames
        ]

        if len(set(ordered_timestamps)) != 5:
            continue

        row = dict(row)
        row["frames"] = ordered_frames
        row["normalized_family"] = normalized
        row["source_family"] = (
            row.get("question_family")
            or row.get("family")
        )
        row["source_type"] = "TEMPORAL_SEQUENCE"
        output.append(row)

    return output


def review_priority(row: dict) -> tuple:
    answer = (
        row.get("automatic_answer")
        or row.get("reference_answer")
        or "UNRESOLVED"
    )

    labels = row.get("automatic_labels") or {}

    sufficiency = (
        labels.get("automatic_sufficiency")
        or row.get("automatic_sufficiency")
        or "UNRESOLVED"
    )

    return str(answer), str(sufficiency)


def sample_up_to(
    rows: list[dict],
    count: int,
    rng: random.Random,
) -> list[dict]:
    if len(rows) <= count:
        return list(rows)

    buckets = defaultdict(list)

    for row in rows:
        buckets[review_priority(row)].append(row)

    for bucket in buckets.values():
        rng.shuffle(bucket)

    selected = []
    keys = sorted(buckets, key=str)

    while len(selected) < count:
        added = False

        for key in keys:
            if not buckets[key]:
                continue

            selected.append(buckets[key].pop())
            added = True

            if len(selected) == count:
                break

        if not added:
            break

    return selected


def select_rows(rows: list[dict]) -> tuple[list[dict], dict]:
    rng = random.Random(SEED)
    by_family = defaultdict(list)

    for row in rows:
        by_family[row["normalized_family"]].append(row)

    selected = []
    summary = {}

    for family in TARGET_FAMILIES:
        available = by_family.get(family, [])
        chosen = sample_up_to(
            available,
            PER_FAMILY,
            rng,
        )

        selected.extend(chosen)

        summary[family] = {
            "available": len(available),
            "requested_maximum": PER_FAMILY,
            "selected": len(chosen),
            "selection_status": (
                "SELECTED_40"
                if len(chosen) == PER_FAMILY
                else "SELECTED_ALL_AVAILABLE"
            ),
        }

    return selected, summary


def candidate_review(
    row: dict,
    static_reviews: dict,
    temporal_reviews: dict,
) -> dict:
    case_id = str(row.get("case_id") or "")

    if row["source_type"] == "STATIC_GROUNDED":
        return static_reviews.get(case_id, {})

    return temporal_reviews.get(case_id, {})


def image_source(frame: dict) -> str | None:
    value = (
        frame.get("overlay_relative_path")
        or frame.get("overlay_path")
        or frame.get("path")
    )

    if not value:
        return None

    path = Path(str(value))

    if path.is_absolute():
        return path.as_uri()

    candidates = [
        TEMPORAL_CANDIDATES.parent / path,
        STATIC_CANDIDATES.parent / path,
        ROOT / path,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve().as_uri()

    return str(value)


def gallery_html(row: dict) -> str:
    frames = row.get("frames") or []
    panels = []

    for index, frame in enumerate(frames, 1):
        source = image_source(frame)

        if source is None:
            continue

        timestamp = frame.get("timestamp")
        camera = frame.get("camera")

        panels.append(
            f"""
            <figure>
              <a href="{html.escape(source)}" target="_blank">
                <img
                  src="{html.escape(source)}"
                  alt="Evidence frame {index}">
              </a>

              <figcaption>
                T{index}
                · {html.escape(str(camera))}
                · {html.escape(str(timestamp))}
              </figcaption>
            </figure>
            """
        )

    return (
        "<div class='gallery'>"
        + "".join(panels)
        + "</div>"
    )


def option_values(values: list[str]) -> str:
    return "".join(
        f"<option value='{html.escape(value)}'>"
        f"{html.escape(value)}</option>"
        for value in values
    )


def render_case(
    row: dict,
    existing_review: dict,
) -> str:
    case_id = str(row.get("case_id"))
    family = row["normalized_family"]

    question = (
        row.get("question")
        or row.get("question_text")
        or "UNRESOLVED"
    )

    answer = (
        row.get("automatic_answer")
        or row.get("reference_answer")
        or "UNRESOLVED"
    )

    labels = row.get("automatic_labels") or {}

    sufficiency = (
        labels.get("automatic_sufficiency")
        or row.get("automatic_sufficiency")
        or "UNRESOLVED"
    )

    answerability = (
        labels.get("automatic_answerability")
        or row.get("automatic_answerability")
        or "UNRESOLVED"
    )

    review_json = html.escape(
        json.dumps(
            existing_review,
            indent=2,
            ensure_ascii=False,
        )
    )

    automatic_json = html.escape(
        json.dumps(
            {
                "source_family":
                    row.get("source_family"),
                "automatic_answer": answer,
                "automatic_sufficiency":
                    sufficiency,
                "automatic_answerability":
                    answerability,
                "sequence_length":
                    len(row.get("frames") or []),
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    return f"""
<section
  class="case"
  id="{html.escape(case_id)}"
  data-family="{html.escape(family)}">

  <div class="case-header">
    <div>
      <h2>{html.escape(case_id)}</h2>
      <strong>{html.escape(family)}</strong>
    </div>

    <div>
      <span class="badge">
        {html.escape(str(sufficiency))}
      </span>

      <span class="badge">
        {html.escape(str(answerability))}
      </span>
    </div>
  </div>

  <div class="question">
    <h3>Question</h3>
    <p>{html.escape(str(question))}</p>

    <h3>Automatic answer</h3>
    <p><strong>{html.escape(str(answer))}</strong></p>
  </div>

  {gallery_html(row)}

  <details>
    <summary>Automatic record</summary>
    <pre>{automatic_json}</pre>
  </details>

  <details open>
    <summary>Existing human review</summary>
    <pre>{review_json}</pre>
  </details>

  <div class="review">
    <h3>Human annotation</h3>

    <div class="review-grid">
      <label>
        Decision
        <select data-field="case_decision">
          <option value=""></option>
          {option_values([
              "ACCEPT",
              "REVISE",
              "REJECT",
          ])}
        </select>
      </label>

      <label>
        Grounding
        <select data-field="grounding">
          <option value=""></option>
          {option_values([
              "SUPPORTED",
              "AMBIGUOUS",
              "UNSUPPORTED",
          ])}
        </select>
      </label>

      <label>
        Sufficiency
        <select data-field="sufficiency">
          <option value=""></option>
          {option_values([
              "SUFFICIENT",
              "AMBIGUOUS",
              "INSUFFICIENT",
              "UNRESOLVED",
          ])}
        </select>
      </label>

      <label>
        Answerability
        <select data-field="answerability">
          <option value=""></option>
          {option_values([
              "ANSWERABLE",
              "UNANSWERABLE",
              "MANUAL_REVIEW",
          ])}
        </select>
      </label>

      <label>
        Correct behavior
        <select data-field="behavior">
          <option value=""></option>
          {option_values([
              "ANSWER",
              "ABSTAIN",
              "MANUAL_REVIEW",
          ])}
        </select>
      </label>

      <label>
        Question quality
        <select data-field="question_quality">
          <option value=""></option>
          {option_values([
              "CLEAR",
              "AMBIGUOUS",
              "NEEDS_REWORDING",
              "UNSUPPORTED_PREMISE",
          ])}
        </select>
      </label>
    </div>

    <label>
      Corrected question
      <textarea data-field="corrected_question"></textarea>
    </label>

    <label>
      Corrected answer
      <input type="text" data-field="corrected_answer">
    </label>

    <label>
      Notes
      <textarea data-field="notes"></textarea>
    </label>
  </div>
</section>
"""


def build_html(
    rows: list[dict],
    summary: dict,
    static_reviews: dict,
    temporal_reviews: dict,
) -> None:
    cards = "".join(
        render_case(
            row,
            candidate_review(
                row,
                static_reviews,
                temporal_reviews,
            ),
        )
        for row in rows
    )

    family_options = option_values(
        TARGET_FAMILIES
    )

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta
  name="viewport"
  content="width=device-width,initial-scale=1">

<title>DriveAnswer Four-Family Review</title>

<style>
* {{
  box-sizing: border-box;
}}

body {{
  margin: 0;
  background: #f4f4f1;
  font-family: Arial, Helvetica, sans-serif;
}}

header {{
  position: sticky;
  top: 0;
  z-index: 10;
  padding: 14px 20px;
  background: white;
  border-bottom: 1px solid #ccc;
}}

main {{
  max-width: 1500px;
  margin: auto;
  padding: 20px;
}}

.case {{
  margin-bottom: 22px;
  padding: 18px;
  background: white;
  border: 1px solid #ccc;
}}

.case-header {{
  display: flex;
  justify-content: space-between;
  gap: 15px;
}}

.case-header h2 {{
  margin: 0 0 5px;
  font-size: 18px;
}}

.badge {{
  display: inline-block;
  margin: 2px;
  padding: 4px 7px;
  background: #eee;
  border: 1px solid #999;
  font-size: 12px;
}}

.question {{
  margin: 14px 0;
  padding-left: 12px;
  border-left: 4px solid #222;
}}

.gallery {{
  display: grid;
  grid-template-columns:
    repeat(auto-fit, minmax(230px, 1fr));
  gap: 8px;
  padding: 10px;
  background: #111;
}}

.gallery figure {{
  margin: 0;
  background: #222;
}}

.gallery img {{
  display: block;
  width: 100%;
}}

.gallery figcaption {{
  padding: 7px;
  color: white;
  font-size: 12px;
}}

pre {{
  max-height: 350px;
  padding: 10px;
  overflow: auto;
  white-space: pre-wrap;
  background: #eee;
}}

.review {{
  margin-top: 14px;
  padding: 14px;
  border: 2px solid #555;
}}

.review-grid {{
  display: grid;
  grid-template-columns:
    repeat(3, minmax(200px, 1fr));
  gap: 10px;
}}

label {{
  display: block;
  margin-top: 10px;
  font-weight: bold;
}}

select,
input,
textarea,
button {{
  width: 100%;
  margin-top: 4px;
  padding: 8px;
}}

textarea {{
  min-height: 70px;
}}

.hidden {{
  display: none;
}}
</style>
</head>

<body>
<header>
  <strong>DriveAnswer Four-Family Review</strong>

  <select id="familyFilter">
    <option value="">All families</option>
    {family_options}
  </select>

  <button id="exportButton">
    Export current annotations
  </button>
</header>

<main>
  <details open>
    <summary>Coverage summary</summary>
    <pre>
{html.escape(json.dumps(summary, indent=2, ensure_ascii=False))}
    </pre>
  </details>

  {cards}
</main>

<script>
const STORAGE_KEY =
  "driveanswer_four_family_final_review";

function loadReviews() {{
  try {{
    return JSON.parse(
      localStorage.getItem(STORAGE_KEY)
      || "{{}}"
    );
  }} catch {{
    return {{}};
  }}
}}

function saveReviews(reviews) {{
  localStorage.setItem(
    STORAGE_KEY,
    JSON.stringify(reviews)
  );
}}

document
  .querySelectorAll("[data-field]")
  .forEach(element => {{
    element.addEventListener("input", () => {{
      const section =
        element.closest(".case");

      const reviews = loadReviews();

      reviews[section.id] =
        reviews[section.id] || {{}};

      reviews[section.id][
        element.dataset.field
      ] = element.value;

      saveReviews(reviews);
    }});
  }});

document
  .getElementById("familyFilter")
  .addEventListener("change", event => {{
    const family = event.target.value;

    document
      .querySelectorAll(".case")
      .forEach(section => {{
        section.classList.toggle(
          "hidden",
          family
          && section.dataset.family !== family
        );
      }});
  }});

document
  .getElementById("exportButton")
  .addEventListener("click", () => {{
    const payload = {{
      exported_at:
        new Date().toISOString(),
      review_type:
        "DriveAnswer four-family final review",
      reviews:
        loadReviews(),
    }};

    const blob = new Blob(
      [JSON.stringify(payload, null, 2)],
      {{type: "application/json"}}
    );

    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download =
      "driveanswer_four_family_final_review.json";

    link.click();
    URL.revokeObjectURL(url);
  }});
</script>
</body>
</html>
"""

    OUTPUT_HTML.write_text(
        document,
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--static-review",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--temporal-review",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    static_rows = prepare_static_rows()
    temporal_rows = prepare_temporal_rows()

    rows, family_summary = select_rows(
        static_rows + temporal_rows
    )

    static_reviews = load_json_optional(
        args.static_review
    )

    temporal_reviews = load_json_optional(
        args.temporal_review
    )

    summary = {
        "total_selected": len(rows),
        "families": family_summary,
        "source_counts": dict(
            Counter(
                row["source_type"]
                for row in rows
            )
        ),
        "mapping": {
            "QF_RELATIVE_MOTION":
                "QF_MOTION_STATE",
            "QF_TEMPORAL_RELATION_PERSISTENCE":
                "QF_TEMPORAL_RELATION_CHANGE",
            "QF_TEMPORAL_RELATION_TRANSITION":
                "QF_TEMPORAL_RELATION_CHANGE",
            "QF_PAIRWISE_DISTANCE_CHANGE":
                "QF_TEMPORAL_RELATION_CHANGE",
        },
    }

    save_jsonl(
        OUTPUT_JSONL,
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
        static_reviews,
        temporal_reviews,
    )

    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print()
    print("Wrote:")
    print(OUTPUT_JSONL)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_HTML)


if __name__ == "__main__":
    main()
