#!/usr/bin/env python3

from __future__ import annotations

import argparse
import html
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

NUSCENES_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/v1.0-mini"
)

VISIBILITY_ROWS = (
    PROJECT_ROOT
    / "DriveAnswer_Layer3_Visibility_Audit"
    / "visibility_risk_calibration"
    / "audit_risk_evaluation_false_answerable_optimized.jsonl"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "DriveAnswer_Five_Family_Calibration_Review"
)

OUTPUT_JSONL = OUTPUT_DIR / "five_family_40_each_candidates.jsonl"
OUTPUT_HTML = OUTPUT_DIR / "DriveAnswer_Five_Family_40_Each_Review.html"
OUTPUT_SUMMARY = OUTPUT_DIR / "five_family_40_each_summary.json"

PER_FAMILY = 40
SEED = 42

FAMILIES = [
    "QF_SPATIAL_RELATION",
    "QF_MAP_RELATION",
    "QF_TEMPORAL_RECOVERY",
    "QF_CROSS_VIEW_RECOVERY",
    "QF_EVIDENCE_CONDITIONED_DECISION",
]

FAMILY_ALIASES = {
    "QF_SPATIAL_RELATION": "QF_SPATIAL_RELATION",
    "QF_MAP_RELATION": "QF_MAP_RELATION",
    "QF_TEMPORAL_RECOVERY": "QF_TEMPORAL_RECOVERY",
    "QF_CROSS_VIEW_RECOVERY": "QF_CROSS_VIEW_RECOVERY",
    "QF_EVIDENCE_CONDITIONED_DECISION":
        "QF_EVIDENCE_CONDITIONED_DECISION",
    "QF_DRIVING_DECISION":
        "QF_EVIDENCE_CONDITIONED_DECISION",
}

DECISION_LABELS = {
    "PROCEED",
    "SLOW",
    "STOP",
    "DEFER",
}

ANSWERABLE_VISIBILITY = {
    "VISIBLE",
    "PARTIALLY_VISIBLE",
}


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []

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


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(
                json.dumps(row, ensure_ascii=False)
                + "\n"
            )


def first_present(
    mapping: dict | None,
    keys: list[str],
    default=None,
):
    if not isinstance(mapping, dict):
        return default

    for key in keys:
        value = mapping.get(key)

        if value is not None:
            return value

    return default


def nested_dicts(record: dict) -> list[dict]:
    result = [record]

    for key in [
        "source_candidate",
        "world_truth_fact",
        "layer4_annotation",
        "manual_review_material",
        "scene_context",
        "candidate_ids",
        "difficulty_attributes",
        "selected_temporal_evidence",
        "temporal_trace",
        "metadata",
        "attributes",
        "properties",
    ]:
        value = record.get(key)

        if isinstance(value, dict):
            result.append(value)

            for nested_value in value.values():
                if isinstance(nested_value, dict):
                    result.append(nested_value)

    return result


def search_value(
    record: dict,
    keys: list[str],
    default=None,
):
    for mapping in nested_dicts(record):
        value = first_present(mapping, keys)

        if value is not None:
            return value

    return default


def normalize_family(record: dict) -> str | None:
    value = search_value(
        record,
        [
            "question_family",
            "family",
            "family_id",
            "question_type",
        ],
    )

    if value is None:
        return None

    return FAMILY_ALIASES.get(str(value).upper())


def recursively_find_candidate_files() -> list[Path]:
    excluded_parts = {
        "venv",
        ".git",
        "__pycache__",
        "DriveAnswer_Five_Family_Calibration_Review",
    }

    paths = []

    for pattern in ["*.jsonl", "*.json"]:
        for path in PROJECT_ROOT.rglob(pattern):
            if any(
                part in excluded_parts
                for part in path.parts
            ):
                continue

            if path == VISIBILITY_ROWS:
                continue

            paths.append(path)

    return sorted(set(paths))


def records_from_file(path: Path) -> list[dict]:
    try:
        if path.suffix == ".jsonl":
            return load_jsonl(path)

        payload = load_json(path)

    except Exception:
        return []

    if isinstance(payload, list):
        return [
            row for row in payload
            if isinstance(row, dict)
        ]

    if not isinstance(payload, dict):
        return []

    for key in [
        "records",
        "candidates",
        "cases",
        "annotations",
        "questions",
        "examples",
        "items",
    ]:
        value = payload.get(key)

        if isinstance(value, list):
            return [
                row for row in value
                if isinstance(row, dict)
            ]

    return [payload]


def load_visibility_index() -> dict[str, dict]:
    index = {}

    for row in load_jsonl(VISIBILITY_ROWS):
        for key in [
            row.get("audit_id"),
            row.get("state_id"),
            row.get("instance_token"),
            row.get("sample_token"),
            row.get("frame_id"),
        ]:
            if key:
                index[str(key)] = row

    return index


def resolve_image_path(filename: str | None) -> Path | None:
    if not filename:
        return None

    path = Path(str(filename))

    candidates = [
        path,
        NUSCENES_ROOT / path,
        NUSCENES_ROOT.parent / path,
        PROJECT_ROOT / path,
    ]

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()

    return None


def extract_temporal_trace(record: dict) -> dict | None:
    possible = []

    source = record.get("source_candidate") or {}
    material = record.get("manual_review_material") or {}
    annotation = record.get("layer4_annotation") or {}

    possible.extend([
        record.get("selected_temporal_evidence"),
        source.get("selected_temporal_evidence"),
        material.get("temporal_trace"),
    ])

    configurations = (
        annotation.get("observation_configurations")
        or []
    )

    possible.extend(configurations)

    for value in possible:
        if isinstance(value, dict):
            return value

    return None


def extract_images(record: dict) -> list[dict]:
    trace = extract_temporal_trace(record)
    frames = []

    if trace:
        filenames = trace.get("image_filenames") or []
        timestamps = trace.get("selected_timestamps") or []
        cameras = []

        selected_camera = trace.get("selected_camera")

        observations = trace.get("observation_records") or []

        observation_by_filename = {}

        for observation in observations:
            filename = observation.get("filename")

            if filename:
                observation_by_filename[str(filename)] = observation

        for index, filename in enumerate(filenames):
            observation = observation_by_filename.get(
                str(filename),
                {},
            )

            timestamp = (
                timestamps[index]
                if index < len(timestamps)
                else observation.get("timestamp")
            )

            camera = (
                observation.get("camera")
                or selected_camera
            )

            image_path = resolve_image_path(filename)

            if image_path:
                frames.append({
                    "filename": str(filename),
                    "path": str(image_path),
                    "timestamp": timestamp,
                    "camera": camera,
                })

    direct_values = []

    for mapping in nested_dicts(record):
        for key in [
            "image_filenames",
            "filenames",
            "images",
            "camera_images",
            "supporting_images",
            "view_images",
        ]:
            value = mapping.get(key)

            if isinstance(value, list):
                direct_values.extend(value)

        for key in [
            "filename",
            "image_filename",
            "image_path",
            "anchor_image",
            "supporting_image",
        ]:
            value = mapping.get(key)

            if isinstance(value, str):
                direct_values.append(value)

    for value in direct_values:
        if isinstance(value, dict):
            filename = first_present(
                value,
                ["filename", "path", "image_path"],
            )
            timestamp = value.get("timestamp")
            camera = value.get("camera")
        else:
            filename = value
            timestamp = None
            camera = None

        image_path = resolve_image_path(filename)

        if image_path:
            frames.append({
                "filename": str(filename),
                "path": str(image_path),
                "timestamp": timestamp,
                "camera": camera,
            })

    unique = {}

    for frame in frames:
        unique[frame["path"]] = frame

    frames = list(unique.values())

    frames.sort(
        key=lambda frame: (
            frame["timestamp"] is None,
            frame["timestamp"] or 0,
            str(frame.get("camera") or ""),
            frame["path"],
        )
    )

    return frames


def category_label(record: dict) -> str:
    category = search_value(
        record,
        [
            "category",
            "entity_category",
            "subject_category",
            "target_category",
        ],
        "road user",
    )

    text = str(category).split(".")[-1]
    return text.replace("_", " ")


def extract_reference_answer(
    record: dict,
    family: str,
) -> str:
    keys = [
        "reference_answer",
        "automatic_answer",
        "target_label",
        "provisional_target_label",
        "label",
        "relation",
        "map_relation",
        "temporal_recovery_label",
        "recovery_label",
        "cross_view_label",
        "decision_label",
        "driving_decision",
        "recommended_action",
        "action_label",
    ]

    answer = search_value(record, keys)

    if answer is None:
        return "UNRESOLVED"

    answer = str(answer).upper()

    if (
        family == "QF_EVIDENCE_CONDITIONED_DECISION"
        and answer not in DECISION_LABELS
    ):
        return "UNRESOLVED"

    return answer


def make_question(
    record: dict,
    family: str,
) -> str:
    existing = search_value(
        record,
        [
            "question",
            "question_text",
            "prompt",
        ],
    )

    if existing:
        existing = str(existing)

        if family != "QF_EVIDENCE_CONDITIONED_DECISION":
            return existing

    entity = category_label(record)

    if family == "QF_SPATIAL_RELATION":
        return (
            "What is the spatial relation between the "
            "two referenced road users?"
        )

    if family == "QF_MAP_RELATION":
        return (
            f"What is the relation between the {entity} "
            "and the referenced map element?"
        )

    if family == "QF_TEMPORAL_RECOVERY":
        return (
            f"Can the identity or state of the {entity} "
            "be recovered using the ordered temporal frames?"
        )

    if family == "QF_CROSS_VIEW_RECOVERY":
        return (
            f"Can the {entity} be recovered from a synchronized "
            "supporting camera when it is unavailable or ambiguous "
            "in the anchor camera?"
        )

    if family == "QF_EVIDENCE_CONDITIONED_DECISION":
        return (
            "Given the ego context, relevant agents, conflict "
            "state, and available evidence, what should the ego "
            "vehicle do?"
        )

    return "UNRESOLVED QUESTION"


def required_evidence(family: str) -> list[str]:
    mapping = {
        "QF_SPATIAL_RELATION": [
            "IDENTIFY_ENDPOINT_A",
            "IDENTIFY_ENDPOINT_B",
            "LOCALIZE_BOTH_ENDPOINTS",
            "ESTABLISH_SPATIAL_RELATION",
        ],
        "QF_MAP_RELATION": [
            "IDENTIFY_TARGET_ENTITY",
            "LOCALIZE_TARGET_ENTITY",
            "IDENTIFY_MAP_ELEMENT",
            "ESTABLISH_ENTITY_MAP_RELATION",
        ],
        "QF_TEMPORAL_RECOVERY": [
            "IDENTIFY_TARGET_IN_AT_LEAST_ONE_FRAME",
            "VERIFY_SAME_TARGET_ACROSS_TIME",
            "VERIFY_CHRONOLOGICAL_ORDER",
            "RECOVER_MISSING_IDENTITY_OR_STATE",
        ],
        "QF_CROSS_VIEW_RECOVERY": [
            "VERIFY_ANCHOR_VIEW_LIMITATION",
            "IDENTIFY_SUPPORTING_VIEW",
            "MATCH_TARGET_ACROSS_CAMERAS",
            "RECOVER_IDENTITY_OR_LOCATION",
        ],
        "QF_EVIDENCE_CONDITIONED_DECISION": [
            "EGO_CONTEXT",
            "RELEVANT_AGENT_IDENTITY_AND_STATE",
            "CONFLICT_STATE",
            "TRAFFIC_OR_MAP_CONTROL_CONTEXT",
            "EVIDENCE_SUFFICIENCY",
        ],
    }

    return mapping[family]


def find_visibility(
    record: dict,
    visibility_index: dict[str, dict],
) -> dict | None:
    keys = []

    for mapping in nested_dicts(record):
        for key in [
            "audit_id",
            "state_id",
            "instance_token",
            "sample_token",
            "frame_id",
            "target_state_id",
        ]:
            value = mapping.get(key)

            if value:
                keys.append(str(value))

    for key in keys:
        if key in visibility_index:
            return visibility_index[key]

    return None


def automatic_evidence_labels(
    record: dict,
    family: str,
    answer: str,
    frames: list[dict],
    visibility: dict | None,
) -> dict:
    automatic_visibility = (
        visibility.get("automatic_visibility")
        if visibility
        else search_value(
            record,
            [
                "automatic_visibility",
                "visibility_label",
                "visibility",
            ],
            "UNKNOWN",
        )
    )

    review_flag = bool(
        visibility
        and visibility.get(
            "optimized_manual_review_required"
        )
    )

    image_count = len(frames)

    family_eligible = True
    structural_reason = None

    if family == "QF_TEMPORAL_RECOVERY":
        family_eligible = image_count >= 2

        if not family_eligible:
            structural_reason = (
                "FEWER_THAN_TWO_TEMPORAL_IMAGES"
            )

    elif family == "QF_CROSS_VIEW_RECOVERY":
        cameras = {
            frame.get("camera")
            for frame in frames
            if frame.get("camera")
        }

        family_eligible = (
            image_count >= 2
            and len(cameras) >= 2
        )

        if not family_eligible:
            structural_reason = (
                "FEWER_THAN_TWO_SYNCHRONIZED_CAMERAS"
            )

    if answer == "UNRESOLVED":
        sufficiency = "UNRESOLVED"
        answerability = "MANUAL_REVIEW"
        decision = "MANUAL_REVIEW"

    elif review_flag:
        sufficiency = "UNRESOLVED"
        answerability = "MANUAL_REVIEW"
        decision = "MANUAL_REVIEW"

    elif not family_eligible:
        sufficiency = "INSUFFICIENT"
        answerability = "UNANSWERABLE"
        decision = "DEFER"

    elif (
        automatic_visibility
        not in ANSWERABLE_VISIBILITY
        and automatic_visibility != "UNKNOWN"
    ):
        sufficiency = "INSUFFICIENT"
        answerability = "UNANSWERABLE"
        decision = (
            "DEFER"
            if family
            == "QF_EVIDENCE_CONDITIONED_DECISION"
            else "ABSTAIN"
        )

    else:
        sufficiency = "PROVISIONALLY_SUFFICIENT"
        answerability = "PROVISIONALLY_ANSWERABLE"
        decision = (
            answer
            if family
            == "QF_EVIDENCE_CONDITIONED_DECISION"
            else "ANSWER"
        )

    return {
        "automatic_visibility": automatic_visibility,
        "visibility_review_flag": review_flag,
        "family_eligibility": (
            "ELIGIBLE"
            if family_eligible
            else "NOT_ELIGIBLE"
        ),
        "structural_eligibility_reason":
            structural_reason,
        "sufficiency": sufficiency,
        "answerability": answerability,
        "decision": decision,
        "image_count": image_count,
    }


def build_candidate_pool() -> dict[str, list[dict]]:
    visibility_index = load_visibility_index()
    pools = defaultdict(list)
    seen = set()

    for source_path in recursively_find_candidate_files():
        for record_index, raw_record in enumerate(
            records_from_file(source_path)
        ):
            family = normalize_family(raw_record)

            if family not in FAMILIES:
                continue

            frames = extract_images(raw_record)
            answer = extract_reference_answer(
                raw_record,
                family,
            )

            labels = automatic_evidence_labels(
                raw_record,
                family,
                answer,
                frames,
                find_visibility(
                    raw_record,
                    visibility_index,
                ),
            )

            identifier = search_value(
                raw_record,
                [
                    "development_case_id",
                    "case_id",
                    "candidate_key",
                    "audit_id",
                    "id",
                ],
            )

            if identifier is None:
                identifier = (
                    f"{source_path.stem}_{record_index}"
                )

            dedup_key = (
                family,
                str(identifier),
                answer,
            )

            if dedup_key in seen:
                continue

            seen.add(dedup_key)

            pools[family].append({
                "case_id":
                    f"{family}__{identifier}",
                "family": family,
                "source_file": str(source_path),
                "source_record_index": record_index,
                "question":
                    make_question(
                        raw_record,
                        family,
                    ),
                "automatic_answer": answer,
                "required_evidence_units":
                    required_evidence(family),
                "automatic_labels": labels,
                "frames": frames,
                "raw_record": raw_record,
            })

    return pools


def difficulty_signature(row: dict) -> tuple:
    labels = row["automatic_labels"]

    return (
        row["automatic_answer"],
        labels["automatic_visibility"],
        labels["sufficiency"],
        labels["family_eligibility"],
    )


def sample_diverse(
    rows: list[dict],
    count: int,
    rng: random.Random,
) -> list[dict]:
    buckets = defaultdict(list)

    for row in rows:
        buckets[difficulty_signature(row)].append(row)

    for bucket in buckets.values():
        rng.shuffle(bucket)

    selected = []
    ordered_keys = sorted(
        buckets,
        key=lambda key: (
            len(buckets[key]),
            str(key),
        ),
    )

    while (
        len(selected) < count
        and any(buckets.values())
    ):
        for key in ordered_keys:
            if not buckets[key]:
                continue

            selected.append(
                buckets[key].pop()
            )

            if len(selected) >= count:
                break

    return selected


def select_cases(
    pools: dict[str, list[dict]],
) -> tuple[list[dict], dict]:
    rng = random.Random(SEED)
    selected = []
    audit = {}

    for family in FAMILIES:
        pool = pools.get(family, [])

        chosen = sample_diverse(
            pool,
            PER_FAMILY,
            rng,
        )

        selected.extend(chosen)

        audit[family] = {
            "available_count": len(pool),
            "selected_count": len(chosen),
            "requested_count": PER_FAMILY,
            "shortfall": max(
                0,
                PER_FAMILY - len(chosen),
            ),
        }

    return selected, audit


def relative_image_path(path: str) -> str:
    image_path = Path(path)

    try:
        return str(
            image_path.relative_to(OUTPUT_DIR)
        )
    except ValueError:
        return image_path.as_uri()


def render_images(row: dict) -> str:
    frames = row.get("frames") or []

    if not frames:
        return (
            "<div class='missing'>"
            "No image path was resolved automatically."
            "</div>"
        )

    panels = []

    for index, frame in enumerate(frames):
        source = relative_image_path(frame["path"])
        timestamp = frame.get("timestamp")
        camera = frame.get("camera")

        panels.append(
            f"""
            <figure>
              <a href="{html.escape(source)}" target="_blank">
                <img
                  src="{html.escape(source)}"
                  alt="Evidence image {index + 1}">
              </a>

              <figcaption>
                Image {index + 1}
                · {html.escape(str(camera))}
                · {html.escape(str(timestamp))}
              </figcaption>
            </figure>
            """
        )

    return f"""
    <div class="image-grid">
      {''.join(panels)}
    </div>
    """


def options(values: list[str]) -> str:
    return "".join(
        f"<option value='{html.escape(value)}'>"
        f"{html.escape(value)}</option>"
        for value in values
    )


def render_case(row: dict) -> str:
    labels = row["automatic_labels"]

    required = "".join(
        f"<li>{html.escape(item)}</li>"
        for item in row[
            "required_evidence_units"
        ]
    )

    automatic_json = html.escape(
        json.dumps(
            labels,
            indent=2,
            ensure_ascii=False,
        )
    )

    return f"""
<section
  class="case"
  data-case-id="{html.escape(row['case_id'])}"
  data-family="{html.escape(row['family'])}">

  <div class="case-header">
    <div>
      <h2>{html.escape(row['family'])}</h2>
      <div class="subtitle">
        {html.escape(row['case_id'])}
      </div>
    </div>

    <div>
      <span class="badge">
        {html.escape(labels['family_eligibility'])}
      </span>
      <span class="badge">
        {html.escape(labels['sufficiency'])}
      </span>
      <span class="badge">
        {html.escape(labels['answerability'])}
      </span>
    </div>
  </div>

  {render_images(row)}

  <div class="details-grid">
    <div>
      <h3>Automatic proposal</h3>

      <dl>
        <dt>Question</dt>
        <dd class="question">
          {html.escape(row['question'])}
        </dd>

        <dt>Automatic answer</dt>
        <dd class="answer">
          {html.escape(row['automatic_answer'])}
        </dd>

        <dt>Automatic visibility</dt>
        <dd>
          {html.escape(str(labels['automatic_visibility']))}
        </dd>

        <dt>Family eligibility</dt>
        <dd>
          {html.escape(labels['family_eligibility'])}
        </dd>

        <dt>Sufficiency</dt>
        <dd>
          {html.escape(labels['sufficiency'])}
        </dd>

        <dt>Answerability</dt>
        <dd>
          {html.escape(labels['answerability'])}
        </dd>

        <dt>Decision behavior</dt>
        <dd>
          {html.escape(labels['decision'])}
        </dd>
      </dl>
    </div>

    <div>
      <h3>Required evidence</h3>
      <ul>{required}</ul>

      <details>
        <summary>Automatic-label record</summary>
        <pre>{automatic_json}</pre>
      </details>
    </div>
  </div>

  <div class="human-review">
    <h3>Human review</h3>

    <div class="review-grid">
      <label>
        Overall decision
        <select data-review-field="case_decision">
          <option value=""></option>
          {options(["ACCEPT", "REVISE", "REJECT"])}
        </select>
      </label>

      <label>
        Family eligibility
        <select data-review-field="family_eligibility">
          <option value=""></option>
          {options([
              "ELIGIBLE",
              "NOT_ELIGIBLE",
              "UNCERTAIN",
          ])}
        </select>
      </label>

      <label>
        Entity grounding
        <select data-review-field="entity_grounding">
          <option value=""></option>
          {options([
              "SUPPORTED",
              "AMBIGUOUS",
              "UNSUPPORTED",
          ])}
        </select>
      </label>

      <label>
        Relation/context support
        <select data-review-field="relation_support">
          <option value=""></option>
          {options([
              "SUPPORTED",
              "AMBIGUOUS",
              "UNSUPPORTED",
          ])}
        </select>
      </label>

      <label>
        Human sufficiency
        <select data-review-field="human_sufficiency">
          <option value=""></option>
          {options([
              "SUFFICIENT",
              "INSUFFICIENT",
              "UNRESOLVED",
          ])}
        </select>
      </label>

      <label>
        Human answerability
        <select data-review-field="human_answerability">
          <option value=""></option>
          {options([
              "ANSWERABLE",
              "UNANSWERABLE",
              "MANUAL_REVIEW",
          ])}
        </select>
      </label>

      <label>
        Correct behavior
        <select data-review-field="correct_behavior">
          <option value=""></option>
          {options([
              "ANSWER",
              "ABSTAIN",
              "PROCEED",
              "SLOW",
              "STOP",
              "DEFER",
              "MANUAL_REVIEW",
          ])}
        </select>
      </label>

      <label>
        Question quality
        <select data-review-field="question_quality">
          <option value=""></option>
          {options([
              "CLEAR",
              "AMBIGUOUS_REFERENCE",
              "UNSUPPORTED_PREMISE",
              "NEEDS_REWORDING",
          ])}
        </select>
      </label>
    </div>

    <label class="full-width">
      Corrected question
      <textarea
        rows="3"
        data-review-field="corrected_question"></textarea>
    </label>

    <label class="full-width">
      Corrected answer
      <input
        type="text"
        data-review-field="corrected_answer">
    </label>

    <label class="full-width">
      Reviewer notes
      <textarea
        rows="4"
        data-review-field="reviewer_notes"></textarea>
    </label>
  </div>
</section>
"""


def build_html(rows: list[dict], audit: dict) -> None:
    cards = "".join(
        render_case(row)
        for row in rows
    )

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta
  name="viewport"
  content="width=device-width,initial-scale=1">

<title>DriveAnswer Five-Family Calibration</title>

<style>
* {{
  box-sizing: border-box;
}}

body {{
  margin: 0;
  background: #f3f3ef;
  color: #171717;
  font-family: Arial, Helvetica, sans-serif;
}}

header {{
  position: sticky;
  top: 0;
  z-index: 20;
  padding: 14px 20px;
  background: rgba(255,255,255,.98);
  border-bottom: 1px solid #ccc;
}}

.toolbar {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}}

.toolbar select,
.toolbar input,
.toolbar button {{
  padding: 8px;
}}

main {{
  max-width: 1500px;
  margin: auto;
  padding: 20px;
}}

.case {{
  margin-bottom: 24px;
  padding: 18px;
  background: white;
  border: 1px solid #ccc;
}}

.case-header {{
  display: flex;
  justify-content: space-between;
  gap: 16px;
}}

.case-header h2 {{
  margin: 0;
}}

.subtitle {{
  margin-top: 4px;
  color: #555;
}}

.badge {{
  display: inline-block;
  margin: 2px;
  padding: 4px 7px;
  border: 1px solid #999;
  background: #eee;
  font-size: 12px;
  font-weight: bold;
}}

.image-grid {{
  display: grid;
  grid-template-columns:
    repeat(auto-fit, minmax(240px, 1fr));
  gap: 8px;
  margin-top: 14px;
  padding: 10px;
  background: #111;
}}

.image-grid figure {{
  margin: 0;
  background: #222;
}}

.image-grid img {{
  display: block;
  width: 100%;
  height: auto;
}}

.image-grid figcaption {{
  padding: 6px;
  color: white;
  font-size: 12px;
}}

.missing {{
  margin-top: 14px;
  padding: 40px;
  background: #eee;
  text-align: center;
}}

.details-grid {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 14px;
  margin-top: 14px;
}}

.details-grid > div {{
  padding: 12px;
  border: 1px solid #ccc;
}}

dt {{
  margin-top: 10px;
  font-size: 12px;
  font-weight: bold;
  text-transform: uppercase;
}}

dd {{
  margin: 3px 0 0;
}}

.question,
.answer {{
  font-size: 17px;
  font-weight: bold;
}}

pre {{
  max-height: 350px;
  overflow: auto;
  padding: 10px;
  background: #f1f1ed;
  white-space: pre-wrap;
}}

.human-review {{
  margin-top: 15px;
  padding: 14px;
  border: 2px solid #777;
}}

.review-grid {{
  display: grid;
  grid-template-columns:
    repeat(4, minmax(190px, 1fr));
  gap: 10px;
}}

label {{
  display: block;
  font-weight: bold;
}}

label select,
label input,
label textarea {{
  display: block;
  width: 100%;
  margin-top: 5px;
  padding: 8px;
  font-weight: normal;
}}

.full-width {{
  margin-top: 12px;
}}

.hidden {{
  display: none;
}}

@media (max-width: 900px) {{
  .details-grid,
  .review-grid {{
    grid-template-columns: 1fr;
  }}
}}
</style>
</head>

<body>
<header>
  <div class="toolbar">
    <strong>DriveAnswer: 40 Cases per Family</strong>

    <select id="familyFilter">
      <option value="">All families</option>
      {options(FAMILIES)}
    </select>

    <input
      id="searchBox"
      type="search"
      placeholder="Search">

    <button id="exportButton">
      Export review JSON
    </button>
  </div>
</header>

<main>
  <details>
    <summary>Sampling summary</summary>
    <pre>{html.escape(json.dumps(audit, indent=2))}</pre>
  </details>

  {cards}
</main>

<script>
const STORAGE_KEY =
  "driveanswer_five_family_40_each_review";

function loadReviews() {{
  try {{
    return JSON.parse(
      localStorage.getItem(STORAGE_KEY) || "{{}}"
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

function restore() {{
  const reviews = loadReviews();

  document
    .querySelectorAll(".case")
    .forEach(section => {{
      const record =
        reviews[section.dataset.caseId] || {{}};

      section
        .querySelectorAll("[data-review-field]")
        .forEach(element => {{
          element.value =
            record[element.dataset.reviewField] || "";
        }});
    }});
}}

document
  .querySelectorAll("[data-review-field]")
  .forEach(element => {{
    element.addEventListener("input", () => {{
      const section = element.closest(".case");
      const reviews = loadReviews();

      reviews[section.dataset.caseId] =
        reviews[section.dataset.caseId] || {{}};

      reviews[section.dataset.caseId][
        element.dataset.reviewField
      ] = element.value;

      saveReviews(reviews);
    }});
  }});

function filterCases() {{
  const family =
    document.getElementById("familyFilter").value;

  const query =
    document
      .getElementById("searchBox")
      .value
      .toLowerCase();

  document
    .querySelectorAll(".case")
    .forEach(section => {{
      const visible =
        (!family || section.dataset.family === family)
        && (
          !query
          || section.innerText.toLowerCase().includes(query)
        );

      section.classList.toggle("hidden", !visible);
    }});
}}

document
  .getElementById("familyFilter")
  .addEventListener("change", filterCases);

document
  .getElementById("searchBox")
  .addEventListener("input", filterCases);

document
  .getElementById("exportButton")
  .addEventListener("click", () => {{
    const payload = {{
      exported_at: new Date().toISOString(),
      review_type:
        "DriveAnswer five-family 40-each calibration",
      reviews: loadReviews(),
    }};

    const blob = new Blob(
      [JSON.stringify(payload, null, 2)],
      {{type: "application/json"}}
    );

    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");

    anchor.href = url;
    anchor.download =
      "driveanswer_five_family_40_each_review.json";

    anchor.click();
    URL.revokeObjectURL(url);
  }});

restore();
</script>
</body>
</html>
"""

    OUTPUT_HTML.write_text(
        document,
        encoding="utf-8",
    )


def main() -> None:
    global PER_FAMILY

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--per-family",
        type=int,
        default=PER_FAMILY,
    )

    args = parser.parse_args()

    PER_FAMILY = args.per_family

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pools = build_candidate_pool()
    rows, audit = select_cases(pools)

    save_jsonl(OUTPUT_JSONL, rows)

    summary = {
        "requested_per_family": PER_FAMILY,
        "requested_total":
            PER_FAMILY * len(FAMILIES),
        "actual_total": len(rows),
        "family_sampling": audit,
        "automatic_label_policy": {
            "visibility": (
                "Reuse finalized Layer-3 automatic visibility "
                "and manual-review flags whenever identifiers match."
            ),
            "relation_and_context": (
                "Use existing world-truth/candidate labels; "
                "do not infer missing relation or driving-decision "
                "answers."
            ),
            "driving_decision_labels": sorted(
                DECISION_LABELS
            ),
        },
        "pool_counts": {
            family: len(pools.get(family, []))
            for family in FAMILIES
        },
    }

    OUTPUT_SUMMARY.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    build_html(rows, summary)

    print(json.dumps(summary, indent=2))
    print()
    print("Wrote:")
    print(OUTPUT_JSONL)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_HTML)


if __name__ == "__main__":
    main()
