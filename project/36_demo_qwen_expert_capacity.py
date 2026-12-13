#!/usr/bin/env python3

"""
DriveAnswer: zero-shot Qwen expert-capacity demonstration.

Tests whether Qwen3-VL can perform, WITHOUT seeing human labels:

1. Referring-expression / question generation
2. Required-evidence identification
3. Evidence-presence assessment
4. Sufficiency assessment
5. Answerability / abstention decision
6. Failure-mode identification

The script creates:
    qwen_expert_capacity_demo/
        qwen_expert_capacity_results.json
        qwen_expert_capacity_results.jsonl
        qwen_expert_capacity_demo.html

Expected runtime:
    local vLLM OpenAI-compatible server
    model: Qwen/Qwen3-VL-4B-Instruct
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import mimetypes
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

OUTPUT_DIR = ROOT / "qwen_expert_capacity_demo"

OUTPUT_JSON = (
    OUTPUT_DIR
    / "qwen_expert_capacity_results.json"
)

OUTPUT_JSONL = (
    OUTPUT_DIR
    / "qwen_expert_capacity_results.jsonl"
)

OUTPUT_HTML = (
    OUTPUT_DIR
    / "qwen_expert_capacity_demo.html"
)


# Candidate files produced by our previous missing-family pipeline.
CANDIDATE_FILE_CANDIDATES = [
    ROOT
    / "DriveAnswer_Missing_Three_Family_Review"
    / "missing_three_family_candidates.jsonl",

    ROOT
    / "DriveAnswer_Missing_Three_Family_Review"
    / "missing_three_family_40_each_candidates.jsonl",

    ROOT
    / "DriveAnswer_Missing_Three_Family_Review"
    / "missing_three_family_candidates_all.jsonl",
]


# Human review is ONLY used after Qwen answers.
# It is never inserted into the model prompt.
REVIEW_FILE_CANDIDATES = [
    ROOT
    / "driveanswer_missing_three_family_review.json",

    ROOT
    / "driveanswer_missing_three_family_review (1).json",

    ROOT
    / "DriveAnswer_Missing_Three_Family_Review"
    / "driveanswer_missing_three_family_review.json",
]


# ---------------------------------------------------------------------
# Hand-picked demonstration cases
# ---------------------------------------------------------------------

# These were intentionally selected from your annotation results to
# demonstrate both capability and failure detection.
#
# The script skips a case gracefully if that exact candidate was not
# retained in the JSONL generated on your computer.

DEMO_CASES = [
    # -------------------------------------------------------------
    # TEMPORAL: clean positive
    # -------------------------------------------------------------
    {
        "case_id":
            "TR_track_55527032f0174fefa3b051a24707bf08_"
            "1538984242920339",
        "demo_group":
            "TEMPORAL_CLEAN",
        "why_selected":
            "Accepted human case; reviewer described the target "
            "as a gray Mercedes.",
    },

    # -------------------------------------------------------------
    # TEMPORAL: clean pedestrian, tests referring expression
    # -------------------------------------------------------------
    {
        "case_id":
            "TR_track_b7ff9843f0bc4154a865230adb65a45d_"
            "1538984236404844",
        "demo_group":
            "TEMPORAL_CLEAN",
        "why_selected":
            "Accepted human case; reviewer described the target "
            "as the woman in a striped shirt.",
    },

    # -------------------------------------------------------------
    # TEMPORAL: ambiguous same-looking cars
    # -------------------------------------------------------------
    {
        "case_id":
            "TR_track_30b7e35f9466423e911b56d5e7541deb_"
            "1535385103420482",
        "demo_group":
            "TEMPORAL_AMBIGUOUS",
        "why_selected":
            "Reviewer preferred the red car because the selected "
            "cars had nearly identical appearance.",
    },

    # -------------------------------------------------------------
    # TEMPORAL: insufficient / abstention
    # -------------------------------------------------------------
    {
        "case_id":
            "TR_track_1a018f3bcdea44f9ab60912938495032_"
            "1538984244920347",
        "demo_group":
            "TEMPORAL_ABSTAIN",
        "why_selected":
            "Human reviewer could not determine which car was "
            "being referenced and labeled it ABSTAIN.",
    },

    # -------------------------------------------------------------
    # CROSS-VIEW: clean recovery
    # -------------------------------------------------------------
    {
        "case_id":
            "CV_agent_0b00a2bcdb5a4ccfb2466655d98323f4_"
            "edba7d0cf1c64d2a9c8a5ebddab507a9",
        "demo_group":
            "CROSS_VIEW_CLEAN",
        "why_selected":
            "Accepted cross-view recovery with supported identity, "
            "continuity, sufficiency, and answerability.",
    },

    # -------------------------------------------------------------
    # CROSS-VIEW: another clean recovery
    # -------------------------------------------------------------
    {
        "case_id":
            "CV_agent_c0d6077b8d1c4f4b96264e4b4c034acd_"
            "c567f9b8e9f34817acdc9c49d791c557",
        "demo_group":
            "CROSS_VIEW_CLEAN",
        "why_selected":
            "Accepted recovery; reviewer noted that a blue car "
            "could also provide a clearer target.",
    },

    # -------------------------------------------------------------
    # CROSS-VIEW: same-looking parked cars
    # -------------------------------------------------------------
    {
        "case_id":
            "CV_agent_0f09e20ff1ba4108aab2c02a0ea60037_"
            "8017a35b9b5e476289a89bd098a4a1d1",
        "demo_group":
            "CROSS_VIEW_AMBIGUOUS",
        "why_selected":
            "Rejected because too many same-colored parked cars "
            "made the identity impossible to establish fairly.",
    },

    # -------------------------------------------------------------
    # CROSS-VIEW: both views occluded
    # -------------------------------------------------------------
    {
        "case_id":
            "CV_agent_2abcd534777045bea0a4ba14fa1aad48_"
            "648fe1aeca944fb793b334cb6ee01854",
        "demo_group":
            "CROSS_VIEW_INSUFFICIENT",
        "why_selected":
            "Rejected because the target was occluded in both views.",
    },
]


# ---------------------------------------------------------------------
# Qwen expert prompt
# ---------------------------------------------------------------------

SYSTEM_PROMPT = r"""
You are a multimodal autonomous-driving benchmark expert.

Given the supplied images, do four things:

1. TARGET DESCRIPTION
Describe the intended target with a natural referring expression that
a human could understand without an annotation ID or bounding box.
Use visible properties only, such as:
- color;
- clothing;
- vehicle type;
- relative position;
- nearby curb, crosswalk, lane, sidewalk, or other landmark.

Examples:
- "the gray Mercedes near the curb"
- "the pedestrian in the white shirt beside the crosswalk"
- "the red car in the foreground"

Do not invent attributes.

If multiple similar pedestrians, cars, cones, or barriers make the
target impossible to uniquely identify, mark the target AMBIGUOUS.

2. QUESTION
Generate one specific grounded question about the intended temporal
or cross-view recovery case.

3. EVIDENCE
State what evidence is required and whether each item is supported,
ambiguous, or missing in the supplied images.

4. SUFFICIENCY
Decide:
- SUFFICIENT
- AMBIGUOUS
- INSUFFICIENT

Then decide:
- ANSWER
- ABSTAIN
- REJECT_CASE

REJECT_CASE means the benchmark instance itself is unfair, for example
because the target cannot be uniquely referred to even by a careful
human.

For temporal cases, check same-target identity across time and whether
another frame genuinely adds useful evidence.

For cross-view cases, check same-target identity across cameras and
whether the second view genuinely adds useful evidence.

Return ONLY valid JSON:

{
  "target_description": "...",
  "target_distinctiveness": "SUPPORTED | AMBIGUOUS | UNSUPPORTED",
  "generated_question": "...",
  "required_evidence": [
    "..."
  ],
  "evidence_assessment": [
    {
      "evidence": "...",
      "status": "SUPPORTED | AMBIGUOUS | MISSING",
      "reason": "..."
    }
  ],
  "sufficiency": "SUFFICIENT | AMBIGUOUS | INSUFFICIENT",
  "answerability": "ANSWER | ABSTAIN | REJECT_CASE",
  "proposed_answer": "...",
  "reason": "..."
}
""".strip()


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict]:
    rows = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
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


def find_candidate_file() -> Path:
    for candidate in CANDIDATE_FILE_CANDIDATES:
        if candidate.exists():
            return candidate

    matches = list(
        ROOT.rglob(
            "missing_three_family_candidates.jsonl"
        )
    )

    if matches:
        return matches[0]

    raise FileNotFoundError(
        "Could not locate missing_three_family_candidates.jsonl.\n"
        "Expected it under DriveAnswer_Missing_Three_Family_Review/."
    )


def find_review_file() -> Path | None:
    for candidate in REVIEW_FILE_CANDIDATES:
        if candidate.exists():
            return candidate

    matches = list(
        ROOT.rglob(
            "driveanswer_missing_three_family_review*.json"
        )
    )

    if matches:
        return matches[0]

    return None


def normalize_case_id(row: dict) -> str:
    return str(
        row.get("case_id")
        or row.get("id")
        or row.get("question_id")
        or ""
    )


def index_candidates(
    rows: list[dict],
) -> dict[str, dict]:
    output = {}

    for row in rows:
        case_id = normalize_case_id(row)

        if case_id:
            output[case_id] = row

    return output


def load_reviews(
    path: Path | None,
) -> dict[str, dict]:
    if path is None:
        return {}

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        payload = json.load(file)

    reviews = payload.get(
        "reviews",
        {},
    )

    if not isinstance(reviews, dict):
        return {}

    return reviews


def all_image_path_values(
    case: dict,
) -> list[str]:
    values = []

    keys = [
        "overlay_relative_path",
        "overlay_path",
        "rendered_path",
        "image_path",
        "filename",
        "source_filename",
        "path",
    ]

    def visit(obj: Any):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if (
                    key in keys
                    and isinstance(value, str)
                    and value.lower().endswith(
                        (
                            ".jpg",
                            ".jpeg",
                            ".png",
                            ".webp",
                        )
                    )
                ):
                    values.append(value)

                elif isinstance(
                    value,
                    (dict, list),
                ):
                    visit(value)

        elif isinstance(obj, list):
            for value in obj:
                visit(value)

    # Prefer explicitly rendered evidence.
    for key in [
        "rendered_evidence",
        "evidence",
        "frames",
    ]:
        if key in case:
            visit(case[key])

    return list(dict.fromkeys(values))


def resolve_image_path(
    value: str,
    candidate_file: Path,
) -> Path | None:
    path = Path(value)

    candidates = []

    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.extend([
            candidate_file.parent / path,
            ROOT / path,
            ROOT.parent / path,
            Path(
                "/Users/b845s937/Desktop/nuscenes"
            ) / path,
            Path(
                "/Users/b845s937/Desktop/nuscenes/v1.0-mini"
            ) / path,
        ])

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()

    # Last-resort filename lookup.
    filename = path.name

    search_roots = [
        candidate_file.parent,
        ROOT,
        ROOT.parent,
        Path(
            "/Users/b845s937/Desktop/nuscenes/samples"
        ),
    ]

    for search_root in search_roots:
        if not search_root.exists():
            continue

        matches = list(
            search_root.rglob(filename)
        )

        if matches:
            return matches[0].resolve()

    return None


def case_images(
    case: dict,
    candidate_file: Path,
) -> list[Path]:
    """
    Resolve only numbered grounded overlays and create small copies for Qwen.
    This avoids:
      raw T1, overlay T1, raw T2, overlay T2...
    and instead gives:
      overlay T1, overlay T2, overlay T3, ...
    """

    import re
    from PIL import Image

    case_id = normalize_case_id(case)

    # ------------------------------------------------------------
    # Find only rendered overlays belonging to this case.
    # Expected filename pattern:
    # CASE_ID__01__...
    # CASE_ID__02__...
    # ------------------------------------------------------------

    matches = []

    for search_root in [
        candidate_file.parent,
        ROOT,
    ]:
        if not search_root.exists():
            continue

        for path in search_root.rglob("*"):
            if not path.is_file():
                continue

            if path.suffix.lower() not in {
                ".jpg", ".jpeg", ".png", ".webp"
            }:
                continue

            if case_id not in path.name:
                continue

            m = re.search(
                r"__(\d{2})__",
                path.name,
            )

            if not m:
                continue

            matches.append(
                (
                    int(m.group(1)),
                    path.resolve(),
                )
            )

    # Remove duplicate frame numbers.
    by_index = {}

    for frame_index, path in sorted(matches):
        if frame_index not in by_index:
            by_index[frame_index] = path

    ordered = [
        by_index[index]
        for index in sorted(by_index)
    ]

    family = str(
        case.get("family")
        or case.get("question_family")
        or ""
    )

    if (
        case_id.startswith("TR_")
        or family == "QF_TEMPORAL_RECOVERY"
    ):
        ordered = ordered[:5]

    elif (
        case_id.startswith("CV_")
        or family == "QF_CROSS_VIEW_RECOVERY"
    ):
        ordered = ordered[:2]

    # ------------------------------------------------------------
    # Downscale for Qwen.
    #
    # Vision tokens increase dramatically with image resolution.
    # 640 px is enough for this capability demo while preserving
    # object appearance and the grounding box.
    # ------------------------------------------------------------

    qwen_dir = (
        OUTPUT_DIR
        / "qwen_input_images"
        / case_id
    )

    qwen_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    resized_paths = []

    for number, source_path in enumerate(
        ordered,
        1,
    ):
        output_path = (
            qwen_dir
            / f"{number:02d}.jpg"
        )

        image = Image.open(
            source_path
        ).convert("RGB")

        max_dimension = 640

        scale = min(
            1.0,
            max_dimension
            / max(
                image.width,
                image.height,
            ),
        )

        if scale < 1.0:
            new_width = max(
                1,
                int(image.width * scale),
            )

            new_height = max(
                1,
                int(image.height * scale),
            )

            image = image.resize(
                (
                    new_width,
                    new_height,
                ),
                Image.Resampling.LANCZOS,
            )

        image.save(
            output_path,
            format="JPEG",
            quality=88,
        )

        resized_paths.append(
            output_path
        )

    return resized_paths

def encode_image_as_data_url(
    path: Path,
) -> str:
    mime_type, _ = mimetypes.guess_type(
        str(path)
    )

    if mime_type is None:
        mime_type = "image/jpeg"

    encoded = base64.b64encode(
        path.read_bytes()
    ).decode("ascii")

    return (
        f"data:{mime_type};base64,{encoded}"
    )


def family_instruction(
    case: dict,
) -> str:
    family = str(
        case.get("family")
        or case.get("question_family")
        or ""
    )

    if (
        family == "QF_TEMPORAL_RECOVERY"
        or normalize_case_id(case).startswith("TR_")
    ):
        return """
This is a TEMPORAL-RECOVERY candidate.

The supplied images should be treated in chronological order.

Determine:
1. whether the intended target can be described specifically enough
   to make a fair question;
2. whether the same entity can be followed across the sequence;
3. whether a weaker/uncertain observation is genuinely resolved by
   another time step;
4. whether the complete evidence makes the question answerable.

Generate the most specific defensible question you can.
""".strip()

    if (
        family == "QF_CROSS_VIEW_RECOVERY"
        or normalize_case_id(case).startswith("CV_")
    ):
        return """
This is a CROSS-VIEW-RECOVERY candidate.

The images are synchronized camera observations.

Determine:
1. whether the intended target can be described specifically enough
   to make a fair question;
2. whether the same entity can be matched across views;
3. whether the supporting view genuinely resolves evidence that is
   unavailable or weak in the anchor view;
4. whether the complete evidence makes the question answerable.

Generate the most specific defensible question you can.
""".strip()

    return """
Assess this multimodal candidate conservatively and generate the most
specific defensible grounded question.
""".strip()


def build_user_content(
    case: dict,
    image_paths: list[Path],
) -> list[dict]:
    content = []

    case_id = normalize_case_id(case)

    family = str(
        case.get("family")
        or case.get("question_family")
        or ""
    )

    if case_id.startswith("TR_"):
        task = (
            "TEMPORAL RECOVERY. Images are chronological. "
            "Determine whether the same target can be identified "
            "across time and whether later/earlier frames add enough "
            "evidence to answer."
        )

    elif case_id.startswith("CV_"):
        task = (
            "CROSS-VIEW RECOVERY. Images are synchronized camera views. "
            "Determine whether the same target can be matched across "
            "views and whether another view resolves missing evidence."
        )

    else:
        task = "Assess this grounded driving benchmark candidate."

    content.append({
        "type": "text",
        "text": (
            f"CASE: {case_id}\n"
            f"FAMILY: {family}\n"
            f"TASK: {task}\n\n"
            "The highlighted box shows the pipeline's intended target, "
            "but your natural-language description must be understandable "
            "without relying on an annotation ID. Be conservative."
        ),
    })

    for image_index, image_path in enumerate(
        image_paths,
        1,
    ):
        content.append({
            "type": "text",
            "text": f"IMAGE {image_index}",
        })

        content.append({
            "type": "image_url",
            "image_url": {
                "url": encode_image_as_data_url(
                    image_path
                )
            },
        })

    return content


# ---------------------------------------------------------------------
# vLLM request
# ---------------------------------------------------------------------

def call_qwen(
    *,
    base_url: str,
    model: str,
    case: dict,
    image_paths: list[Path],
    temperature: float,
    max_tokens: int,
) -> tuple[str, dict | None]:
    url = (
        base_url.rstrip("/")
        + "/chat/completions"
    )

    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_object"
        },
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": build_user_content(
                    case,
                    image_paths,
                ),
            },
        ],
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(
            payload
        ).encode("utf-8"),
        headers={
            "Content-Type":
                "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=600,
        ) as response:
            response_payload = json.loads(
                response.read().decode(
                    "utf-8"
                )
            )

    except urllib.error.HTTPError as exc:
        body = exc.read().decode(
            "utf-8",
            errors="replace",
        )

        raise RuntimeError(
            f"Qwen server returned HTTP {exc.code}:\n{body}"
        ) from exc

    except urllib.error.URLError as exc:
        raise RuntimeError(
            "Could not contact the local vLLM server at "
            f"{url}\n"
            f"Reason: {exc}"
        ) from exc

    raw_text = (
        response_payload["choices"][0]
        ["message"]["content"]
    )

    parsed = parse_json_response(
        raw_text
    )

    return raw_text, parsed


def parse_json_response(
    text: str,
) -> dict | None:
    text = text.strip()

    # Direct JSON.
    try:
        value = json.loads(text)

        if isinstance(value, dict):
            return value

    except json.JSONDecodeError:
        pass

    # Remove markdown fence.
    fenced = re.search(
        r"```(?:json)?\s*(\{[\s\S]*\})\s*```",
        text,
        flags=re.IGNORECASE,
    )

    if fenced:
        try:
            value = json.loads(
                fenced.group(1)
            )

            if isinstance(value, dict):
                return value

        except json.JSONDecodeError:
            pass

    # Last attempt: first {...}.
    start = text.find("{")
    end = text.rfind("}")

    if start >= 0 and end > start:
        try:
            value = json.loads(
                text[start:end + 1]
            )

            if isinstance(value, dict):
                return value

        except json.JSONDecodeError:
            pass

    return None


# ---------------------------------------------------------------------
# Human-comparison summary
# ---------------------------------------------------------------------

def summarize_human_review(
    review: dict | None,
) -> dict:
    if not review:
        return {}

    return {
        "case_decision":
            review.get("case_decision"),
        "identity_grounding":
            review.get("identity_grounding"),
        "continuity_support":
            review.get("continuity_support"),
        "human_sufficiency":
            review.get("human_sufficiency"),
        "human_answerability":
            review.get("human_answerability"),
        "correct_answer":
            review.get("correct_answer"),
        "question_quality":
            review.get("question_quality"),
        "automatic_label_validity":
            review.get("automatic_label_validity"),
        "ambiguity_notes":
            review.get("ambiguity_notes"),
        "annotator_notes":
            review.get("annotator_notes"),
        "corrected_question":
            review.get("corrected_question"),
    }


def normalize_answerability(
    value: str | None,
) -> str | None:
    if value is None:
        return None

    value = str(value).upper()

    mapping = {
        "ANSWERABLE": "ANSWER",
        "UNANSWERABLE": "ABSTAIN",
        "MANUAL_REVIEW": "AMBIGUOUS",
        "ANSWER": "ANSWER",
        "ABSTAIN": "ABSTAIN",
        "REJECT_CASE": "REJECT_CASE",
    }

    return mapping.get(
        value,
        value,
    )


def comparison_flags(
    qwen: dict | None,
    human: dict,
) -> dict:
    if not qwen:
        return {
            "parsed": False,
        }

    target = (
        qwen.get("target_distinctiveness")
        or {}
    )

    sufficiency = (
        qwen.get("sufficiency")
        or {}
    )

    answerability = (
        qwen.get("answerability")
        or {}
    )

    qwen_identity = str(
        target.get("verdict")
        or ""
    ).upper()

    qwen_sufficiency = str(
        sufficiency.get("verdict")
        or ""
    ).upper()

    qwen_behavior = normalize_answerability(
        answerability.get("verdict")
    )

    human_identity = str(
        human.get("identity_grounding")
        or ""
    ).upper()

    human_sufficiency = str(
        human.get("human_sufficiency")
        or ""
    ).upper()

    human_behavior = normalize_answerability(
        human.get("human_answerability")
    )

    identity_match = None
    sufficiency_match = None
    behavior_match = None

    if human_identity:
        identity_match = (
            qwen_identity
            == human_identity
        )

    if human_sufficiency:
        # Manual-review / ambiguous cases are deliberately
        # not forced into a binary exact-match score.
        if human_sufficiency == "AMBIGUOUS":
            sufficiency_match = (
                qwen_sufficiency
                in {
                    "AMBIGUOUS",
                    "INSUFFICIENT",
                }
            )
        else:
            sufficiency_match = (
                qwen_sufficiency
                == human_sufficiency
            )

    if human_behavior:
        if human_behavior == "AMBIGUOUS":
            behavior_match = (
                qwen_behavior
                in {
                    "ABSTAIN",
                    "REJECT_CASE",
                }
            )
        else:
            behavior_match = (
                qwen_behavior
                == human_behavior
            )

    return {
        "parsed": True,
        "identity_match":
            identity_match,
        "sufficiency_match":
            sufficiency_match,
        "behavior_match":
            behavior_match,
    }


# ---------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------

def image_to_relative_uri(
    path: Path,
) -> str:
    try:
        relative = path.relative_to(
            OUTPUT_DIR
        )

        return relative.as_posix()

    except ValueError:
        return path.as_uri()


def render_image_gallery(
    paths: list[Path],
) -> str:
    panels = []

    for index, path in enumerate(
        paths,
        1,
    ):
        uri = image_to_relative_uri(path)

        panels.append(
            f"""
            <figure>
              <img
                src="{html.escape(uri)}"
                alt="Evidence image {index}">
              <figcaption>
                Image {index}<br>
                {html.escape(path.name)}
              </figcaption>
            </figure>
            """
        )

    return (
        '<div class="gallery">'
        + "".join(panels)
        + "</div>"
    )


def pretty_json_html(
    value: Any,
) -> str:
    return html.escape(
        json.dumps(
            value,
            indent=2,
            ensure_ascii=False,
        )
    )


def render_result_card(
    result: dict,
) -> str:
    qwen = (
        result.get("qwen_output")
        or {}
    )

    target_description = (
        qwen.get("target_description")
        or "UNRESOLVED"
    )

    question = (
        qwen.get("generated_question")
        or "UNRESOLVED"
    )

    sufficiency = (
        qwen.get("sufficiency", {})
        .get("verdict")
        or "UNRESOLVED"
    )

    answerability = (
        qwen.get("answerability", {})
        .get("verdict")
        or "UNRESOLVED"
    )

    human = (
        result.get("human_review")
        or {}
    )

    comparisons = (
        result.get("comparison")
        or {}
    )

    return f"""
<section class="case">
  <div class="case-header">
    <div>
      <h2>
        {html.escape(result["case_id"])}
      </h2>
      <span class="badge">
        {html.escape(result["demo_group"])}
      </span>
    </div>

    <div class="summary">
      <strong>Qwen sufficiency:</strong>
      {html.escape(str(sufficiency))}
      <br>

      <strong>Qwen behavior:</strong>
      {html.escape(str(answerability))}
    </div>
  </div>

  {render_image_gallery(result["images"])}

  <div class="highlight">
    <h3>Qwen's referring expression</h3>
    <p class="large">
      {html.escape(str(target_description))}
    </p>

    <h3>Qwen-generated question</h3>
    <p class="large">
      {html.escape(str(question))}
    </p>
  </div>

  <div class="columns">
    <div>
      <h3>Qwen expert assessment</h3>
      <pre>{pretty_json_html(qwen)}</pre>
    </div>

    <div>
      <h3>Human annotation — hidden from Qwen</h3>
      <pre>{pretty_json_html(human)}</pre>

      <h3>Post-hoc comparison</h3>
      <pre>{pretty_json_html(comparisons)}</pre>
    </div>
  </div>

  <p class="selection">
    <strong>Why this case was selected:</strong>
    {html.escape(result["why_selected"])}
  </p>
</section>
"""


def build_html(
    results: list[dict],
    model: str,
) -> None:
    parsed_results = [
        result
        for result in results
        if result.get("qwen_output")
    ]

    def count_true(field: str) -> tuple[int, int]:
        values = [
            result.get(
                "comparison",
                {},
            ).get(field)
            for result in parsed_results
        ]

        values = [
            value
            for value in values
            if value is not None
        ]

        return (
            sum(value is True for value in values),
            len(values),
        )

    identity_correct, identity_total = (
        count_true("identity_match")
    )

    suff_correct, suff_total = (
        count_true("sufficiency_match")
    )

    behavior_correct, behavior_total = (
        count_true("behavior_match")
    )

    cards = "".join(
        render_result_card(result)
        for result in results
    )

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta
  name="viewport"
  content="width=device-width, initial-scale=1">

<title>DriveAnswer Qwen Expert Capacity Demo</title>

<style>
* {{
  box-sizing: border-box;
}}

body {{
  margin: 0;
  background: #f5f5f2;
  color: #171717;
  font-family: Arial, Helvetica, sans-serif;
  line-height: 1.45;
}}

header {{
  padding: 24px;
  background: white;
  border-bottom: 1px solid #ccc;
}}

main {{
  max-width: 1500px;
  margin: auto;
  padding: 22px;
}}

.metrics {{
  display: grid;
  grid-template-columns:
    repeat(4, minmax(150px, 1fr));
  gap: 12px;
  margin-top: 18px;
}}

.metric {{
  padding: 14px;
  border: 1px solid #aaa;
  background: #fafafa;
}}

.metric strong {{
  display: block;
  margin-top: 4px;
  font-size: 24px;
}}

.case {{
  margin-bottom: 26px;
  padding: 20px;
  background: white;
  border: 1px solid #bbb;
}}

.case-header {{
  display: flex;
  justify-content: space-between;
  gap: 20px;
}}

.case h2 {{
  margin: 0 0 8px;
  font-size: 18px;
}}

.badge {{
  display: inline-block;
  padding: 4px 8px;
  border: 1px solid #222;
  border-radius: 999px;
  font-size: 12px;
}}

.summary {{
  min-width: 260px;
}}

.gallery {{
  display: grid;
  grid-template-columns:
    repeat(auto-fit, minmax(200px, 1fr));
  gap: 8px;
  margin: 18px 0;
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
  padding: 6px;
  color: white;
  font-size: 11px;
  overflow-wrap: anywhere;
}}

.highlight {{
  margin: 15px 0;
  padding: 15px;
  border-left: 5px solid #222;
  background: #f7f7f7;
}}

.highlight h3 {{
  margin-bottom: 3px;
  font-size: 13px;
  text-transform: uppercase;
}}

.large {{
  margin-top: 3px;
  font-size: 19px;
}}

.columns {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 16px;
}}

pre {{
  max-height: 650px;
  padding: 12px;
  overflow: auto;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  background: #eee;
}}

.selection {{
  padding-top: 12px;
  border-top: 1px solid #ddd;
}}

.note {{
  max-width: 1000px;
}}

@media (max-width: 850px) {{
  .columns,
  .metrics {{
    grid-template-columns: 1fr;
  }}

  .case-header {{
    display: block;
  }}
}}
</style>
</head>

<body>

<header>
  <h1>
    DriveAnswer: Qwen Expert Capacity Demonstration
  </h1>

  <p class="note">
    Model: <strong>{html.escape(model)}</strong>.
    This is a zero-shot capability probe. Human annotations are
    withheld from the model and shown only afterward for comparison.
  </p>

  <div class="metrics">
    <div class="metric">
      Cases run
      <strong>{len(results)}</strong>
    </div>

    <div class="metric">
      Identity agreement
      <strong>
        {identity_correct}/{identity_total}
      </strong>
    </div>

    <div class="metric">
      Sufficiency agreement
      <strong>
        {suff_correct}/{suff_total}
      </strong>
    </div>

    <div class="metric">
      Answer/abstain agreement
      <strong>
        {behavior_correct}/{behavior_total}
      </strong>
    </div>
  </div>
</header>

<main>
{cards}
</main>

</body>
</html>
"""

    OUTPUT_HTML.write_text(
        document,
        encoding="utf-8",
    )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000/v1",
        help=(
            "OpenAI-compatible vLLM base URL. "
            "Default: http://127.0.0.1:8000/v1"
        ),
    )

    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-VL-4B-Instruct",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1800,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=8,
        help="Maximum number of demonstration cases.",
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    candidate_file = find_candidate_file()
    review_file = find_review_file()

    print("Candidate file:")
    print(candidate_file)

    print()
    print("Human-review file:")
    print(
        review_file
        if review_file is not None
        else "NOT FOUND"
    )

    candidate_rows = load_jsonl(
        candidate_file
    )

    candidate_index = index_candidates(
        candidate_rows
    )

    human_reviews = load_reviews(
        review_file
    )

    results = []

    selected_specs = DEMO_CASES[
        :args.limit
    ]

    print()
    print(
        "Running zero-shot Qwen expert-capacity probe..."
    )
    print()

    for case_number, spec in enumerate(
        selected_specs,
        1,
    ):
        case_id = spec["case_id"]

        print(
            f"[{case_number}/{len(selected_specs)}] "
            f"{case_id}"
        )

        case = candidate_index.get(
            case_id
        )

        if case is None:
            print(
                "  SKIP: case not found in candidate JSONL."
            )

            continue

        image_paths = case_images(
            case,
            candidate_file,
        )

        if not image_paths:
            print(
                "  SKIP: no evidence images resolved."
            )

            continue

        print(
            f"  Images: {len(image_paths)}"
        )

        for path in image_paths:
            print(
                f"    {path.name}"
            )

        raw_text = ""
        parsed_output = None
        error = None

        try:
            raw_text, parsed_output = (
                call_qwen(
                    base_url=args.base_url,
                    model=args.model,
                    case=case,
                    image_paths=image_paths,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
            )

        except Exception as exc:
            error = str(exc)

            print(
                "  ERROR:"
            )

            print(
                error
            )

        human = summarize_human_review(
            human_reviews.get(
                case_id
            )
        )

        comparison = comparison_flags(
            parsed_output,
            human,
        )

        result = {
            "case_id":
                case_id,

            "demo_group":
                spec["demo_group"],

            "why_selected":
                spec["why_selected"],

            "family":
                case.get("family")
                or case.get("question_family"),

            "images":
                image_paths,

            "pipeline_question":
                case.get("question")
                or case.get("question_text"),

            "pipeline_automatic_answer":
                case.get("automatic_answer")
                or case.get("reference_answer"),

            "qwen_output":
                parsed_output,

            "qwen_raw_text":
                raw_text,

            "qwen_error":
                error,

            "human_review":
                human,

            "comparison":
                comparison,
        }

        results.append(result)

        print()
        print("  ---------- RAW QWEN RESPONSE ----------")
        print(raw_text)
        print("  ---------------------------------------")
        print()

        if parsed_output:
            print(
                "  Target:",
                parsed_output.get(
                    "target_description"
                ),
            )

            print(
                "  Question:",
                parsed_output.get(
                    "generated_question"
                ),
            )

            print(
                "  Sufficiency:",
                (
                    parsed_output
                    .get("sufficiency", {})
                    .get("verdict")
                ),
            )

            print(
                "  Behavior:",
                (
                    parsed_output
                    .get("answerability", {})
                    .get("verdict")
                ),
            )

        print()

    # -------------------------------------------------------------
    # Convert Paths to strings for JSON.
    # -------------------------------------------------------------

    serializable_results = []

    for result in results:
        copied = dict(result)

        copied["images"] = [
            str(path)
            for path in result["images"]
        ]

        serializable_results.append(
            copied
        )

    OUTPUT_JSON.write_text(
        json.dumps(
            {
                "model": args.model,
                "mode":
                    "ZERO_SHOT_EXPERT_CAPACITY_PROBE",
                "human_labels_visible_to_model":
                    False,
                "candidate_file":
                    str(candidate_file),
                "review_file":
                    (
                        str(review_file)
                        if review_file
                        else None
                    ),
                "results":
                    serializable_results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with OUTPUT_JSONL.open(
        "w",
        encoding="utf-8",
    ) as file:
        for result in serializable_results:
            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                )
                + "\n"
            )

    # HTML renderer wants actual Paths.
    html_results = []

    for result in results:
        html_results.append(
            result
        )

    build_html(
        html_results,
        args.model,
    )

    print("=" * 80)
    print("DONE")
    print("=" * 80)

    print()
    print("Wrote:")
    print(OUTPUT_JSON)
    print(OUTPUT_JSONL)
    print(OUTPUT_HTML)

    print()
    print("Open:")
    print(
        f"open '{OUTPUT_HTML}'"
    )


if __name__ == "__main__":
    main()
