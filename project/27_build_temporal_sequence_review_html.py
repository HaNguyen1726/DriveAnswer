#!/usr/bin/env python3

from __future__ import annotations

import argparse
import html
import importlib.util
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


PROJECT_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

NUSCENES_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/v1.0-mini"
)

TEMPORAL_MODULE_PATH = (
    PROJECT_ROOT
    / "14_build_layer4_temporal_v2.py"
)

AUDIT_MANIFEST = (
    PROJECT_ROOT
    / "DriveAnswer_Layer3_Visibility_Audit"
    / "layer3_visibility_audit_manifest.jsonl"
)

RISK_ROWS = (
    PROJECT_ROOT
    / "DriveAnswer_Layer3_Visibility_Audit"
    / "visibility_risk_calibration"
    / "audit_risk_evaluation_false_answerable_optimized.jsonl"
)

TEMPORAL_PRIMARY = (
    PROJECT_ROOT
    / "driveanswer_layer4_development_set_v2"
    / "layer4_primary_12_annotations_semantic_fixed.jsonl"
)

TEMPORAL_BACKUP = (
    PROJECT_ROOT
    / "driveanswer_layer4_development_set_v2"
    / "layer4_backup_6_annotations_semantic_fixed.jsonl"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "DriveAnswer_Phase1_Temporal_Sequence_Review"
)

OVERLAY_DIR = OUTPUT_DIR / "sequence_overlays"

OUTPUT_JSONL = (
    OUTPUT_DIR
    / "temporal_sequence_review_candidates.jsonl"
)

OUTPUT_HTML = (
    OUTPUT_DIR
    / "DriveAnswer_Temporal_Sequence_Review.html"
)

OUTPUT_SUMMARY = (
    OUTPUT_DIR
    / "temporal_sequence_review_summary.json"
)

EXACT_SEQUENCE_LENGTH = 5

TEMPORAL_SOURCE_FAMILIES = {
    "QF_RELATIVE_MOTION",
    "QF_TEMPORAL_RELATION_PERSISTENCE",
    "QF_TEMPORAL_RELATION_TRANSITION",
    "QF_PAIRWISE_DISTANCE_CHANGE",
}


def load_temporal_module():
    spec = importlib.util.spec_from_file_location(
        "driveanswer_temporal_builder",
        TEMPORAL_MODULE_PATH,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Unable to import {TEMPORAL_MODULE_PATH}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []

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

    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )


def choose_exact_five(
    observations: list,
    anchor_sample_token: str | None = None,
) -> list:
    """
    Sort observations by numeric camera-frame timestamp and
    return exactly five frames in strictly chronological order.
    """

    valid = []

    for observation in observations:
        timestamp = observation.get("timestamp")

        if not isinstance(timestamp, (int, float)):
            continue

        valid.append(observation)

    valid.sort(
        key=lambda observation: (
            int(observation["timestamp"]),
            str(observation.get("frame_id") or ""),
        )
    )

    deduplicated = []
    seen_timestamps = set()

    for observation in valid:
        timestamp = int(observation["timestamp"])

        if timestamp in seen_timestamps:
            continue

        seen_timestamps.add(timestamp)
        deduplicated.append(observation)

    observations = deduplicated

    if len(observations) < EXACT_SEQUENCE_LENGTH:
        return []

    anchor_index = None

    if anchor_sample_token is not None:
        anchor_sample_token = str(anchor_sample_token)

        for index, observation in enumerate(observations):
            sample_token = (
                observation.get("state_sample_token")
                or observation.get("frame_sample_token")
                or observation.get("sample_token")
            )

            if (
                sample_token is not None
                and str(sample_token) == anchor_sample_token
            ):
                anchor_index = index
                break

    if anchor_index is not None:
        start = max(0, anchor_index - 2)
        start = min(
            start,
            len(observations) - EXACT_SEQUENCE_LENGTH,
        )
    else:
        start = (
            len(observations) - EXACT_SEQUENCE_LENGTH
        ) // 2

    selected = observations[
        start:start + EXACT_SEQUENCE_LENGTH
    ]

    timestamps = [
        int(observation["timestamp"])
        for observation in selected
    ]

    if len(selected) != EXACT_SEQUENCE_LENGTH:
        return []

    if timestamps != sorted(timestamps):
        raise RuntimeError(
            f"Single-target timestamps are not ordered: "
            f"{timestamps}"
        )

    if len(set(timestamps)) != EXACT_SEQUENCE_LENGTH:
        raise RuntimeError(
            f"Duplicate single-target timestamps: "
            f"{timestamps}"
        )

    return selected


def choose_exact_five_pair_steps(
    steps: list,
    anchor_sample_token: str | None = None,
) -> list:
    """
    Sort joint observations by camera-frame timestamp and
    return exactly five strictly chronological timesteps.
    """

    valid = []

    for step in steps:
        if len(step) < 5:
            continue

        observation_a = step[3]
        observation_b = step[4]

        timestamp_a = observation_a.get("timestamp")
        timestamp_b = observation_b.get("timestamp")

        if not isinstance(timestamp_a, (int, float)):
            continue

        if not isinstance(timestamp_b, (int, float)):
            continue

        if int(timestamp_a) != int(timestamp_b):
            continue

        valid.append(step)

    valid.sort(
        key=lambda step: (
            int(step[3]["timestamp"]),
            str(step[3].get("frame_id") or ""),
        )
    )

    deduplicated = []
    seen_timestamps = set()

    for step in valid:
        timestamp = int(step[3]["timestamp"])

        if timestamp in seen_timestamps:
            continue

        seen_timestamps.add(timestamp)
        deduplicated.append(step)

    steps = deduplicated

    if len(steps) < EXACT_SEQUENCE_LENGTH:
        return []

    anchor_index = None

    if anchor_sample_token is not None:
        anchor_sample_token = str(anchor_sample_token)

        for index, step in enumerate(steps):
            if str(step[2]) == anchor_sample_token:
                anchor_index = index
                break

    if anchor_index is not None:
        start = max(0, anchor_index - 2)
        start = min(
            start,
            len(steps) - EXACT_SEQUENCE_LENGTH,
        )
    else:
        start = (
            len(steps) - EXACT_SEQUENCE_LENGTH
        ) // 2

    selected = steps[
        start:start + EXACT_SEQUENCE_LENGTH
    ]

    timestamps = [
        int(step[3]["timestamp"])
        for step in selected
    ]

    if len(selected) != EXACT_SEQUENCE_LENGTH:
        return []

    if timestamps != sorted(timestamps):
        raise RuntimeError(
            f"Pair timestamps are not ordered: "
            f"{timestamps}"
        )

    if len(set(timestamps)) != EXACT_SEQUENCE_LENGTH:
        raise RuntimeError(
            f"Duplicate pair timestamps: {timestamps}"
        )

    return selected


def resolve_image_path(filename: str | None) -> Path | None:
    if not filename:
        return None

    path = Path(filename)

    if path.is_absolute() and path.exists():
        return path

    candidates = [
        NUSCENES_ROOT / path,
        NUSCENES_ROOT / "samples" / path,
        NUSCENES_ROOT.parent / path,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return None


def normalize_bbox(value):
    if not isinstance(value, list):
        return None

    if len(value) != 4:
        return None

    try:
        x1, y1, x2, y2 = [
            float(item)
            for item in value
        ]
    except (TypeError, ValueError):
        return None

    return x1, y1, x2, y2


def render_overlay(
    image_path: Path,
    output_path: Path,
    observations: list[dict],
) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    for observation in observations:
        bbox = normalize_bbox(
            observation.get("bbox_2d")
            or observation.get("bbox_2d_unclipped")
        )

        if bbox is None:
            continue

        role = observation.get("entity_role")

        if role == "ENDPOINT_A":
            width = 5
        elif role == "ENDPOINT_B":
            width = 3
        else:
            width = 4

        draw.rectangle(
            bbox,
            outline="white",
            width=width,
        )

        label_parts = []

        if role:
            label_parts.append(role)

        category = observation.get("category")

        if category:
            label_parts.append(
                str(category).split(".")[-1]
            )

        if label_parts:
            x1, y1, _, _ = bbox

            draw.text(
                (x1 + 3, max(2, y1 - 16)),
                " · ".join(label_parts),
                fill="white",
                stroke_width=2,
                stroke_fill="black",
            )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image.save(output_path)


def build_graph_cache(module):
    graph_index = module.build_graph_index(
        PROJECT_ROOT.parent
        / "driveanswer_stage1_v2_world_truth_temporal"
        / "graphs"
    )

    graph_cache = {}
    index_cache = {}

    def bundle(graph_id):
        graph_id = str(graph_id)

        if graph_id not in graph_cache:
            graph_path = graph_index.get(graph_id)

            if graph_path is None:
                return None, None, None

            graph = module.load_json(graph_path)
            indexes = module.build_indexes(graph)

            graph_cache[graph_id] = graph
            index_cache[graph_id] = indexes

        return (
            graph_index[graph_id],
            graph_cache[graph_id],
            index_cache[graph_id],
        )

    return bundle


def build_motion_cases(
    module,
    bundle,
) -> list[dict]:
    manifests = load_jsonl(AUDIT_MANIFEST)

    risks = {
        row["audit_id"]: row
        for row in load_jsonl(RISK_ROWS)
    }

    output = []

    for manifest in manifests:
        audit_id = manifest.get("audit_id")
        risk = risks.get(audit_id)

        if risk is None:
            continue

        graph_path = manifest.get("graph_path")

        if not graph_path:
            continue

        graph = load_json(Path(graph_path))
        graph_id = str(
            graph.get("graph_id")
            or graph.get("id")
            or Path(graph_path).stem
        )

        _, _, indexes = bundle(graph_id)

        if indexes is None:
            continue

        instance_token = manifest.get(
            "instance_token"
        )

        track_id = module.resolve_track_id(
            instance_token,
            indexes,
        )

        if track_id is None:
            continue

        selected = module.select_motion_run(
            track_id,
            indexes,
        )

        if selected is None:
            continue

        camera, observations = selected

        exact_observations = choose_exact_five(
            observations,
            manifest.get("sample_token"),
        )

        if len(exact_observations) != 5:
            continue

        label, metrics = (
            module.classify_relative_motion(
                exact_observations
            )
        )

        if label is None:
            continue

        case_id = (
            f"{audit_id}__QF_RELATIVE_MOTION"
        )

        frames = build_single_sequence_frames(
            case_id,
            exact_observations,
        )

        review_flag = bool(
            risk.get(
                "optimized_manual_review_required"
            )
        )

        sufficiency = (
            "UNRESOLVED"
            if review_flag
            else "SUFFICIENT"
        )

        answerability = (
            "MANUAL_REVIEW"
            if review_flag
            else "ANSWERABLE"
        )

        output.append({
            "case_id": case_id,
            "source": "VISIBILITY_AUDIT",
            "audit_id": audit_id,
            "question_family":
                "QF_RELATIVE_MOTION",
            "original_family":
                "QF_MOTION_STATE",
            "question": (
                "Across the five-frame sequence, "
                "how does the distance between the "
                "ego vehicle and the highlighted "
                "road user change?"
            ),
            "reference_answer": label,
            "automatic_answer": label,
            "automatic_family_eligibility":
                "ELIGIBLE",
            "automatic_sufficiency": sufficiency,
            "automatic_answerability":
                answerability,
            "automatic_decision": (
                "MANUAL_REVIEW"
                if review_flag
                else "ANSWER"
            ),
            "selected_camera": camera,
            "sequence_length": 5,
            "sequence_policy": (
                "LONGEST_CONSECUTIVE_RUN_THEN_"
                "ANCHOR_CENTERED_FIVE_FRAME_WINDOW"
            ),
            "selected_timestamps": [
                observation.get("timestamp")
                for observation
                in exact_observations
            ],
            "selected_sample_tokens": [
                (
                    observation.get(
                        "state_sample_token"
                    )
                    or observation.get(
                        "frame_sample_token"
                    )
                )
                for observation
                in exact_observations
            ],
            "required_evidence_units": [
                "SAME_TARGET_ACROSS_ALL_FRAMES",
                "SAME_CAMERA",
                "CHRONOLOGICAL_ORDER",
                "FIVE_CONSECUTIVE_TIMESTEPS",
                "EGO_TO_TARGET_DISTANCE_CHANGE",
            ],
            "automatic_support_assessment": {
                "visibility":
                    risk.get(
                        "automatic_visibility"
                    ),
                "manual_review_flag":
                    review_flag,
                "relative_motion_metrics":
                    metrics,
            },
            "frames": frames,
        })

    return output


def temporal_trace_from_case(
    row: dict,
) -> dict | None:
    source = row.get("source_candidate") or {}

    trace = source.get(
        "selected_temporal_evidence"
    )

    if isinstance(trace, dict):
        return trace

    material = row.get(
        "manual_review_material"
    ) or {}

    trace = material.get("temporal_trace")

    if isinstance(trace, dict):
        return trace

    configurations = (
        row.get("layer4_annotation", {})
        .get("observation_configurations")
        or []
    )

    if (
        configurations
        and isinstance(configurations[0], dict)
    ):
        return configurations[0]

    return None


def group_pair_steps(trace: dict) -> list:
    grouped = {}

    for observation in (
        trace.get("observation_records")
        or []
    ):
        timestamp = observation.get("timestamp")

        if timestamp is None:
            continue

        item = grouped.setdefault(
            timestamp,
            {
                "timestamp": timestamp,
                "sample_token": (
                    observation.get(
                        "frame_sample_token"
                    )
                    or observation.get(
                        "state_sample_token"
                    )
                ),
                "a": None,
                "b": None,
            },
        )

        role = observation.get("entity_role")

        if role == "ENDPOINT_A":
            item["a"] = observation
        elif role == "ENDPOINT_B":
            item["b"] = observation

    output = []

    for timestamp in sorted(grouped):
        item = grouped[timestamp]

        if (
            item["a"] is None
            or item["b"] is None
        ):
            continue

        output.append((
            item["a"].get("state_id"),
            item["b"].get("state_id"),
            item["sample_token"],
            item["a"],
            item["b"],
        ))

    return output


def build_pair_cases() -> list[dict]:
    source_rows = (
        load_jsonl(TEMPORAL_PRIMARY)
        + load_jsonl(TEMPORAL_BACKUP)
    )

    output = []

    for row in source_rows:
        family = row.get("question_family")

        if family not in TEMPORAL_SOURCE_FAMILIES:
            continue

        if family == "QF_RELATIVE_MOTION":
            continue

        trace = temporal_trace_from_case(row)

        if trace is None:
            continue

        steps = group_pair_steps(trace)

        anchor_sample_token = (
            row.get("scene_context", {})
            .get("anchor_sample_token")
        )

        exact_steps = choose_exact_five_pair_steps(
            steps,
            anchor_sample_token,
        )

        if len(exact_steps) != 5:
            continue

        case_id = str(
            row.get("development_case_id")
            or row.get("case_id")
            or (
                "PAIR_"
                + str(len(output) + 1)
            )
        )

        frames = build_pair_sequence_frames(
            case_id,
            exact_steps,
        )

        annotation = (
            row.get("layer4_annotation")
            or {}
        )

        answer = (
            annotation.get("reference_answer")
            or row.get(
                "provisional_target_label"
            )
        )

        question = (
            annotation.get("question_text")
            or "How does the relation between "
               "the two highlighted road users "
               "change across the five-frame "
               "sequence?"
        )

        output.append({
            "case_id":
                f"{case_id}__TEMPORAL_PAIR",
            "source":
                "TEMPORAL_PAIR_DEVELOPMENT_SET",
            "question_family": family,
            "question": question,
            "reference_answer": answer,
            "automatic_answer": answer,
            "automatic_family_eligibility":
                "ELIGIBLE",
            "automatic_sufficiency":
                "SUFFICIENT",
            "automatic_answerability":
                "ANSWERABLE",
            "automatic_decision": "ANSWER",
            "selected_camera":
                trace.get("selected_camera"),
            "sequence_length": 5,
            "sequence_policy": (
                "LONGEST_CONSECUTIVE_RUN_THEN_"
                "ANCHOR_CENTERED_FIVE_FRAME_WINDOW"
            ),
            "selected_timestamps": [
                step[3].get("timestamp")
                for step in exact_steps
            ],
            "selected_sample_tokens": [
                step[2]
                for step in exact_steps
            ],
            "required_evidence_units": [
                "SAME_TWO_TARGETS_ACROSS_FRAMES",
                "SAME_CAMERA",
                "CHRONOLOGICAL_ORDER",
                "FIVE_CONSECUTIVE_TIMESTEPS",
                "RELATION_AT_EARLY_TIME",
                "RELATION_AT_LATE_TIME",
            ],
            "automatic_support_assessment": {
                "selected_temporal_trace":
                    deepcopy(trace),
            },
            "frames": frames,
        })

    return output


def build_single_sequence_frames(
    case_id: str,
    observations: list[dict],
) -> list[dict]:
    frames = []

    for index, observation in enumerate(
        observations
    ):
        image_path = resolve_image_path(
            observation.get("filename")
        )

        if image_path is None:
            continue

        output_path = (
            OVERLAY_DIR
            / case_id
            / f"frame_{index + 1:02d}.jpg"
        )

        render_overlay(
            image_path,
            output_path,
            [observation],
        )

        frames.append({
            "frame_index": index,
            "display_index": index + 1,
            "timestamp":
                observation.get("timestamp"),
            "sample_token": (
                observation.get(
                    "state_sample_token"
                )
                or observation.get(
                    "frame_sample_token"
                )
            ),
            "camera":
                observation.get("camera"),
            "filename":
                observation.get("filename"),
            "overlay_path":
                str(output_path),
            "overlay_relative_path":
                str(
                    output_path.relative_to(
                        OUTPUT_DIR
                    )
                ),
            "observations": [
                observation
            ],
        })

    return frames


def build_pair_sequence_frames(
    case_id: str,
    steps: list,
) -> list[dict]:
    frames = []

    for index, step in enumerate(steps):
        _, _, sample_token, obs_a, obs_b = step

        image_path = resolve_image_path(
            obs_a.get("filename")
            or obs_b.get("filename")
        )

        if image_path is None:
            continue

        output_path = (
            OVERLAY_DIR
            / case_id
            / f"frame_{index + 1:02d}.jpg"
        )

        render_overlay(
            image_path,
            output_path,
            [obs_a, obs_b],
        )

        frames.append({
            "frame_index": index,
            "display_index": index + 1,
            "timestamp":
                obs_a.get("timestamp"),
            "sample_token": sample_token,
            "camera":
                obs_a.get("camera"),
            "filename":
                obs_a.get("filename"),
            "overlay_path":
                str(output_path),
            "overlay_relative_path":
                str(
                    output_path.relative_to(
                        OUTPUT_DIR
                    )
                ),
            "observations": [
                obs_a,
                obs_b,
            ],
        })

    return frames


def option_list(values: list[str]) -> str:
    return "".join(
        f"<option value='{html.escape(value)}'>"
        f"{html.escape(value)}</option>"
        for value in values
    )


def render_carousel(row: dict) -> str:
    """
    Display all five frames simultaneously from earliest to
    latest. The legacy function name is retained so the rest of
    the HTML builder does not need to change.
    """

    frames = list(row.get("frames") or [])

    frames.sort(
        key=lambda frame: (
            int(frame["timestamp"]),
            int(frame.get("display_index") or 0),
        )
    )

    if len(frames) != EXACT_SEQUENCE_LENGTH:
        raise RuntimeError(
            f"{row['case_id']}: expected five frames, "
            f"found {len(frames)}"
        )

    timestamps = [
        int(frame["timestamp"])
        for frame in frames
    ]

    if timestamps != sorted(timestamps):
        raise RuntimeError(
            f"{row['case_id']}: unordered display "
            f"timestamps: {timestamps}"
        )

    if len(set(timestamps)) != EXACT_SEQUENCE_LENGTH:
        raise RuntimeError(
            f"{row['case_id']}: duplicate display "
            f"timestamps: {timestamps}"
        )

    panels = []

    for index, frame in enumerate(frames):
        image_path = html.escape(
            frame["overlay_relative_path"]
        )

        timestamp = html.escape(
            str(frame.get("timestamp"))
        )

        camera = html.escape(
            str(frame.get("camera"))
        )

        panels.append(
            f"""
            <figure class="timeline-frame">
              <div class="time-label">
                T{index + 1}
              </div>

              <a
                href="{image_path}"
                target="_blank">

                <img
                  src="{image_path}"
                  alt="Chronological frame T{index + 1}">
              </a>

              <figcaption>
                <strong>T{index + 1}</strong>
                <br>
                {timestamp}
                <br>
                {camera}
              </figcaption>
            </figure>
            """
        )

    return f"""
    <div class="chronological-sequence">
      <div class="sequence-heading">
        Earlier
        <span aria-hidden="true">→</span>
        Later
      </div>

      <div class="timeline-grid">
        {''.join(panels)}
      </div>
    </div>
    """


def render_case(row: dict) -> str:
    case_id = html.escape(row["case_id"])

    required = "".join(
        f"<li>{html.escape(item)}</li>"
        for item in row.get(
            "required_evidence_units",
            [],
        )
    )

    support = html.escape(
        json.dumps(
            row.get(
                "automatic_support_assessment"
            ),
            indent=2,
            ensure_ascii=False,
        )
    )

    return f"""
<section
  class="case"
  data-case-id="{case_id}"
  data-family="{html.escape(row['question_family'])}">

  <div class="case-header">
    <div>
      <h2>
        {html.escape(row['question_family'])}
      </h2>

      <div class="subtitle">
        {case_id}
        · {html.escape(str(row.get('selected_camera')))}
        · five chronological frames
      </div>
    </div>

    <div class="badges">
      <span class="badge">
        {html.escape(row['automatic_sufficiency'])}
      </span>

      <span class="badge">
        {html.escape(row['automatic_answerability'])}
      </span>

      <span class="badge">
        {html.escape(row['automatic_decision'])}
      </span>
    </div>
  </div>

  {render_carousel(row)}

  <div class="proposal-grid">
    <div>
      <h3>Automatic proposal</h3>

      <dl>
        <dt>Question</dt>
        <dd class="question">
          {html.escape(str(row['question']))}
        </dd>

        <dt>Answer</dt>
        <dd class="answer">
          {html.escape(str(row['automatic_answer']))}
        </dd>

        <dt>Family eligibility</dt>
        <dd>
          {html.escape(row['automatic_family_eligibility'])}
        </dd>

        <dt>Sufficiency</dt>
        <dd>
          {html.escape(row['automatic_sufficiency'])}
        </dd>

        <dt>Answerability</dt>
        <dd>
          {html.escape(row['automatic_answerability'])}
        </dd>

        <dt>Decision</dt>
        <dd>
          {html.escape(row['automatic_decision'])}
        </dd>

        <dt>Sequence policy</dt>
        <dd>
          {html.escape(row['sequence_policy'])}
        </dd>
      </dl>
    </div>

    <div>
      <h3>Required evidence</h3>
      <ul>{required}</ul>

      <details>
        <summary>
          Automatic support assessment
        </summary>
        <pre>{support}</pre>
      </details>
    </div>
  </div>

  <div class="human-review">
    <h3>Human decision</h3>

    <div class="review-grid">
      <label>
        Overall decision
        <select data-review-field="case_decision">
          <option value=""></option>
          {option_list([
              "ACCEPT",
              "REVISE",
              "REJECT",
          ])}
        </select>
      </label>

      <label>
        Sequence is chronological
        <select data-review-field="chronology">
          <option value=""></option>
          {option_list([
              "YES",
              "NO",
              "UNCERTAIN",
          ])}
        </select>
      </label>

      <label>
        Same camera throughout
        <select data-review-field="same_camera">
          <option value=""></option>
          {option_list([
              "YES",
              "NO",
              "UNCERTAIN",
          ])}
        </select>
      </label>

      <label>
        Identity persists
        <select data-review-field="identity_persistence">
          <option value=""></option>
          {option_list([
              "YES",
              "NO",
              "UNCERTAIN",
          ])}
        </select>
      </label>

      <label>
        Human sufficiency
        <select data-review-field="human_sufficiency">
          <option value=""></option>
          {option_list([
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
          {option_list([
              "ANSWERABLE",
              "UNANSWERABLE",
              "MANUAL_REVIEW",
          ])}
        </select>
      </label>

      <label>
        Correct decision
        <select data-review-field="correct_decision">
          <option value=""></option>
          {option_list([
              "ANSWER",
              "ABSTAIN",
              "MANUAL_REVIEW",
          ])}
        </select>
      </label>

      <label>
        Question quality
        <select data-review-field="question_quality">
          <option value=""></option>
          {option_list([
              "CLEAR",
              "NEEDS_REWORDING",
              "AMBIGUOUS",
              "UNSUPPORTED_PREMISE",
          ])}
        </select>
      </label>
    </div>

    <label class="full-width">
      Corrected question
      <textarea
        rows="3"
        data-review-field="corrected_question">
      </textarea>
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
        data-review-field="reviewer_notes">
      </textarea>
    </label>
  </div>
</section>
"""


def build_html(rows: list[dict]) -> None:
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

<title>
DriveAnswer Temporal Sequence Review
</title>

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

main {{
  max-width: 1500px;
  margin: auto;
  padding: 20px;
}}

.case {{
  background: white;
  border: 1px solid #ccc;
  padding: 18px;
  margin-bottom: 24px;
}}

.case-header {{
  display: flex;
  justify-content: space-between;
  gap: 16px;
  margin-bottom: 14px;
}}

.case-header h2 {{
  margin: 0;
}}

.subtitle {{
  margin-top: 5px;
  color: #555;
}}

.badge {{
  display: inline-block;
  border: 1px solid #999;
  padding: 4px 7px;
  margin: 2px;
  background: #eee;
  font-size: 12px;
  font-weight: bold;
}}

.carousel {{
  border: 1px solid #bbb;
  padding: 12px;
  background: #111;
}}

.carousel-stage {{
  position: relative;
  min-height: 420px;
  display: flex;
  align-items: center;
  justify-content: center;
}}

.carousel-slide {{
  display: none;
  margin: 0;
  width: 100%;
  text-align: center;
}}

.carousel-slide.active {{
  display: block;
}}

.carousel-slide img {{
  max-width: 100%;
  max-height: 720px;
}}

.carousel-slide figcaption {{
  color: white;
  padding: 8px;
}}

.carousel-controls {{
  display: flex;
  justify-content: center;
  align-items: center;
  gap: 12px;
  margin-top: 10px;
}}

.carousel-controls button {{
  padding: 7px 12px;
}}

.carousel-dot.active {{
  font-weight: bold;
  outline: 3px solid white;
}}

.filmstrip {{
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 8px;
  margin-top: 12px;
}}

.filmstrip-button {{
  padding: 2px;
  background: #222;
  border: 2px solid transparent;
}}

.filmstrip-button.active {{
  border-color: white;
}}

.filmstrip img {{
  display: block;
  width: 100%;
}}

.proposal-grid {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 16px;
  margin-top: 16px;
}}

.proposal-grid > div {{
  border: 1px solid #ccc;
  padding: 14px;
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
  overflow-x: auto;
  max-height: 400px;
  white-space: pre-wrap;
  background: #f1f1ed;
  padding: 10px;
}}

.human-review {{
  margin-top: 16px;
  border: 2px solid #777;
  padding: 14px;
}}

.review-grid {{
  display: grid;
  grid-template-columns:
    repeat(4, minmax(190px, 1fr));
  gap: 12px;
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

@media (max-width: 900px) {{
  .proposal-grid,
  .review-grid {{
    grid-template-columns: 1fr;
  }}

  .case-header {{
    display: block;
  }}
}}

/* Chronological five-frame sequence display */
.chronological-sequence {{
  border: 1px solid #bbb;
  padding: 12px;
  background: #111;
}}

.sequence-heading {{
  margin-bottom: 12px;
  color: white;
  text-align: center;
  font-size: 18px;
  font-weight: bold;
}}

.sequence-heading span {{
  margin: 0 18px;
}}

.timeline-grid {{
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 8px;
}}

.timeline-frame {{
  position: relative;
  margin: 0;
  border: 2px solid white;
  background: #222;
}}

.timeline-frame img {{
  display: block;
  width: 100%;
  height: auto;
}}

.timeline-frame figcaption {{
  padding: 7px;
  color: white;
  font-size: 11px;
  overflow-wrap: anywhere;
}}

.time-label {{
  position: absolute;
  top: 5px;
  left: 5px;
  z-index: 2;
  padding: 4px 7px;
  border: 1px solid white;
  background: black;
  color: white;
  font-weight: bold;
}}

@media (max-width: 1000px) {{
  .timeline-grid {{
    grid-template-columns: 1fr;
  }}
}}

</style>
</head>

<body>
<header>
  <strong>
    DriveAnswer Temporal Sequence Review
  </strong>

  <button id="exportButton">
    Export human review JSON
  </button>
</header>

<main>
{cards}
</main>

<script>
const reviews = {{}};

function updateCarousel(carousel, index) {{
  const slides = [
    ...carousel.querySelectorAll(
      ".carousel-slide"
    )
  ];

  if (!slides.length) {{
    return;
  }}

  index = (
    index + slides.length
  ) % slides.length;

  carousel.dataset.carouselIndex = index;

  slides.forEach((slide, slideIndex) => {{
    slide.classList.toggle(
      "active",
      slideIndex === index
    );
  }});

  carousel
    .querySelectorAll("[data-carousel-dot]")
    .forEach(button => {{
      button.classList.toggle(
        "active",
        Number(
          button.dataset.carouselDot
        ) === index
      );
    }});
}}

document
  .querySelectorAll(".carousel")
  .forEach(carousel => {{
    updateCarousel(carousel, 0);

    carousel
      .querySelectorAll(
        "[data-carousel-action]"
      )
      .forEach(button => {{
        button.addEventListener(
          "click",
          () => {{
            const current = Number(
              carousel.dataset.carouselIndex
              || 0
            );

            const delta = (
              button.dataset.carouselAction
              === "next"
            )
              ? 1
              : -1;

            updateCarousel(
              carousel,
              current + delta
            );
          }}
        );
      }});

    carousel
      .querySelectorAll(
        "[data-carousel-dot]"
      )
      .forEach(button => {{
        button.addEventListener(
          "click",
          () => updateCarousel(
            carousel,
            Number(
              button.dataset.carouselDot
            )
          )
        );
      }});
  }});

document
  .querySelectorAll("[data-review-field]")
  .forEach(element => {{
    const section =
      element.closest(".case");

    element.addEventListener(
      "input",
      () => {{
        const caseId =
          section.dataset.caseId;

        reviews[caseId] =
          reviews[caseId] || {{}};

        reviews[caseId][
          element.dataset.reviewField
        ] = element.value;
      }}
    );
  }});

document
  .getElementById("exportButton")
  .addEventListener("click", () => {{
    const payload = {{
      exported_at:
        new Date().toISOString(),
      review_type:
        "DriveAnswer temporal sequence review",
      reviews: reviews,
    }};

    const blob = new Blob(
      [
        JSON.stringify(
          payload,
          null,
          2
        )
      ],
      {{
        type: "application/json"
      }}
    );

    const url =
      URL.createObjectURL(blob);

    const anchor =
      document.createElement("a");

    anchor.href = url;
    anchor.download =
      "driveanswer_temporal_sequence_review.json";

    anchor.click();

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
    parser.parse_args()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OVERLAY_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    module = load_temporal_module()
    bundle = build_graph_cache(module)

    motion_cases = build_motion_cases(
        module,
        bundle,
    )

    pair_cases = build_pair_cases()

    rows = motion_cases + pair_cases

    rows = [
        row
        for row in rows
        if len(row.get("frames", [])) == 5
    ]

    save_jsonl(
        OUTPUT_JSONL,
        rows,
    )

    summary = {
        "exact_sequence_length":
            EXACT_SEQUENCE_LENGTH,
        "sequence_policy": (
            "Select the longest qualifying "
            "same-camera consecutive run, then "
            "select an anchor-centered five-frame "
            "window when possible; otherwise use "
            "the centered five-frame window."
        ),
        "total_case_count":
            len(rows),
        "motion_case_count":
            len(motion_cases),
        "pair_temporal_case_count":
            len(pair_cases),
        "families": sorted({
            row["question_family"]
            for row in rows
        }),
        "important_scope_note": (
            "Single-object visibility-audit anchors "
            "support relative-motion cases. Pairwise "
            "temporal relation cases come from the "
            "existing temporal pair development set."
        ),
    }

    OUTPUT_SUMMARY.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    build_html(rows)

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print()
    print("Wrote:")
    print(OUTPUT_JSONL)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_HTML)


if __name__ == "__main__":
    main()
