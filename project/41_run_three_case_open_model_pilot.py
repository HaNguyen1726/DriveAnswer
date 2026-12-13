#!/usr/bin/env python3
"""
DriveAnswer three-case open-model pilot, driver-style benchmark.

Each evaluated model receives ONLY:
  1) the benchmark-visible images,
  2) the actual human-validated benchmark question,
  3) the allowed answer choices.

Gold answers, human sufficiency labels, annotator notes, track IDs, and other
privileged annotations are never included in the model prompt.

Qwen runs directly through a local OpenAI-compatible vLLM server.

Senna and OmniDrive run through native adapters. Their adapters receive the
same sanitized benchmark input JSON containing only:
    case_id, family, benchmark_question, answer_choices, images
and must write a prediction JSON with:
    {"answer": "...", "reason": "...", "raw_output": "..."}

Usage
-----
Prepare:
    python 41_run_three_case_open_model_pilot.py --prepare

Qwen, one family at a time:
    python 41_run_three_case_open_model_pilot.py --run qwen --family temporal
    python 41_run_three_case_open_model_pilot.py --run qwen --family cross_view
    python 41_run_three_case_open_model_pilot.py --run qwen --family decision

Senna:
    export SENNA_ADAPTER="conda run -n senna python adapters/run_senna_driveanswer.py"
    python 41_run_three_case_open_model_pilot.py --run senna --family temporal

OmniDrive:
    export OMNIDRIVE_ADAPTER="conda run -n omnidrive python adapters/run_omnidrive_driveanswer.py"
    python 41_run_three_case_open_model_pilot.py --run omnidrive --family temporal
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import shlex
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(
    os.environ.get(
        "DRIVEANSWER_ROOT",
        str(Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion"),
    )
)

CANDIDATES = (
    ROOT
    / "DriveAnswer_Missing_Three_Family_Review"
    / "missing_three_family_candidates.jsonl"
)

REVIEW_CANDIDATES = [
    ROOT / "driveanswer_missing_three_family_review.json",
    ROOT / "driveanswer_missing_three_family_review (1).json",
    ROOT
    / "DriveAnswer_Missing_Three_Family_Review"
    / "driveanswer_missing_three_family_review.json",
]

OUT = ROOT / "open_model_three_case_pilot"
CASES_DIR = OUT / "cases"
PRED_DIR = OUT / "predictions"

SELECTED = {
    "QF_TEMPORAL_RECOVERY":
        "TR_track_55527032f0174fefa3b051a24707bf08_1538984242920339",
    "QF_CROSS_VIEW_RECOVERY":
        "CV_agent_c0d6077b8d1c4f4b96264e4b4c034acd_c567f9b8e9f34817acdc9c49d791c557",
    "QF_EVIDENCE_CONDITIONED_DECISION":
        "DD_b22fa0b3c34f47b6a360b60f35d5d567_SLOW",
}

ANSWER_CHOICES = {
    "QF_TEMPORAL_RECOVERY": [
        "RECOVERABLE",
        "NOT_RECOVERABLE",
        "ABSTAIN",
    ],
    "QF_CROSS_VIEW_RECOVERY": [
        "RECOVERABLE",
        "NOT_RECOVERABLE",
        "ABSTAIN",
    ],
    "QF_EVIDENCE_CONDITIONED_DECISION": [
        "PROCEED",
        "SLOW",
        "STOP",
        "DEFER",
    ],
}

# Do not tell the model how the human reviewer scored the case.
SYSTEM = """You are the driver being evaluated on DriveAnswer.
Use only the supplied visual observations and the benchmark question.
Choose exactly one answer from the allowed answer choices.
Do not invent a different task. If an abstention/defer option is available
and the visual evidence is not enough to justify another answer, use it.

Return only JSON:
{
  "answer": "<exactly one allowed answer choice>",
  "reason": "<brief visual justification>"
}
"""


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def get_case_id(row: dict) -> str:
    return str(
        row.get("case_id")
        or row.get("id")
        or row.get("question_id")
        or ""
    )


def find_review_file() -> Path | None:
    for p in REVIEW_CANDIDATES:
        if p.exists():
            return p

    hits = list(
        ROOT.rglob(
            "driveanswer_missing_three_family_review*.json"
        )
    )
    if hits:
        return hits[0]

    print(
        "WARNING: Human-review JSON was not found. "
        "Questions may still be recoverable from candidate records, "
        "but gold scoring will be unavailable."
    )
    return None


QUESTION_KEYS = (
    "corrected_question",
    "benchmark_question",
    "question",
    "question_text",
    "generated_question",
    "query",
    "query_text",
)


def _find_question_recursive(obj: Any) -> str | None:
    """
    Search nested candidate data for a plausible benchmark question.
    Priority follows QUESTION_KEYS.
    """
    if isinstance(obj, dict):
        # First inspect this level in priority order.
        for key in QUESTION_KEYS:
            value = obj.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

        # Then recurse.
        for value in obj.values():
            if isinstance(value, (dict, list)):
                found = _find_question_recursive(value)
                if found:
                    return found

    elif isinstance(obj, list):
        for value in obj:
            found = _find_question_recursive(value)
            if found:
                return found

    return None


def extract_benchmark_question(
    family: str,
    row: dict,
    review: dict,
) -> str:
    """
    Use the human-corrected question when present.
    Otherwise use the question already stored in the candidate record.

    IMPORTANT: no generic family prompt is invented here.
    If no actual question exists, fail loudly rather than benchmarking
    a model on a made-up task.
    """
    corrected = review.get("corrected_question")
    if isinstance(corrected, str) and corrected.strip():
        return corrected.strip()

    question = _find_question_recursive(row)
    if question:
        return question

    raise RuntimeError(
        "\nNo actual benchmark question was found for:\n"
        f"  family={family}\n"
        f"  case_id={get_case_id(row)}\n\n"
        "This script intentionally refuses to synthesize a generic question, "
        "because that would not be a valid driver-style benchmark.\n"
        "Candidate top-level keys are:\n"
        f"  {sorted(row.keys())}\n"
    )


def numbered_overlays(
    cid: str,
    limit: int,
) -> list[Path]:
    found: list[tuple[int, Path]] = []

    for search_root in [
        ROOT / "DriveAnswer_Missing_Three_Family_Review",
        ROOT,
    ]:
        if not search_root.exists():
            continue

        for p in search_root.rglob("*"):
            if (
                not p.is_file()
                or p.suffix.lower()
                not in {".jpg", ".jpeg", ".png", ".webp"}
            ):
                continue

            if cid not in p.name:
                continue

            m = re.search(
                r"__(\d{2})__",
                p.name,
            )

            if m:
                found.append(
                    (
                        int(m.group(1)),
                        p.resolve(),
                    )
                )

    by_num: dict[int, Path] = {}
    for n, p in sorted(found):
        by_num.setdefault(n, p)

    return [
        by_num[n]
        for n in sorted(by_num)
    ][:limit]


def fallback_image_paths(
    row: dict,
    limit: int,
) -> list[Path]:
    values: list[str] = []

    def visit(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if (
                    isinstance(v, str)
                    and v.lower().endswith(
                        (
                            ".jpg",
                            ".jpeg",
                            ".png",
                            ".webp",
                        )
                    )
                ):
                    if k in {
                        "overlay_relative_path",
                        "overlay_path",
                        "rendered_path",
                        "image_path",
                        "filename",
                        "source_filename",
                        "path",
                    }:
                        values.append(v)

                elif isinstance(v, (dict, list)):
                    visit(v)

        elif isinstance(obj, list):
            for v in obj:
                visit(v)

    visit(row)

    out: list[Path] = []

    for v in values:
        p = Path(v)

        candidates = (
            [p]
            if p.is_absolute()
            else [
                CANDIDATES.parent / p,
                ROOT / p,
                ROOT.parent / p,
            ]
        )

        for c in candidates:
            if c.exists() and c.is_file():
                rp = c.resolve()

                if rp not in out:
                    out.append(rp)

                break

    return out[:limit]


def resolve_images(
    cid: str,
    family: str,
    row: dict,
) -> list[Path]:
    if family == "QF_TEMPORAL_RECOVERY":
        limit = 5
    elif family == "QF_CROSS_VIEW_RECOVERY":
        limit = 2
    else:
        limit = 6

    imgs = numbered_overlays(
        cid,
        limit,
    )

    if imgs:
        return imgs

    return fallback_image_paths(
        row,
        limit,
    )


def prepare() -> list[dict]:
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )
    CASES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    PRED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = read_jsonl(
        CANDIDATES
    )
    idx = {
        get_case_id(r): r
        for r in rows
    }

    review_file = find_review_file()

    if review_file is not None:
        review_payload = json.loads(
            review_file.read_text(
                encoding="utf-8"
            )
        )
        reviews = review_payload.get(
            "reviews",
            {}
        )
    else:
        reviews = {}

    # Full manifest stays local and includes human gold only for scoring.
    manifest = []

    for family, cid in SELECTED.items():
        if cid not in idx:
            raise KeyError(
                f"Candidate not found: {cid}"
            )

        row = idx[cid]
        review = reviews.get(
            cid,
            {},
        )

        benchmark_question = (
            extract_benchmark_question(
                family,
                row,
                review,
            )
        )

        choices = ANSWER_CHOICES[
            family
        ]

        imgs = resolve_images(
            cid,
            family,
            row,
        )

        if not imgs:
            raise RuntimeError(
                f"No model-visible images found for {cid}"
            )

        case_dir = (
            CASES_DIR
            / family
        )
        case_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # IMPORTANT:
        # This is the ONLY JSON supplied to Senna/OmniDrive adapters.
        # It deliberately excludes human_review/source_candidate.
        model_input = {
            "case_id": cid,
            "family": family,
            "benchmark_question":
                benchmark_question,
            "answer_choices":
                choices,
            "images": [
                str(p)
                for p in imgs
            ],
        }

        model_input_path = (
            case_dir
            / "model_input.json"
        )

        model_input_path.write_text(
            json.dumps(
                model_input,
                indent=2,
            ),
            encoding="utf-8",
        )

        # Gold information exists only in the evaluator-side manifest.
        record = {
            **model_input,
            "model_input_path":
                str(model_input_path),
            "human_review":
                review,
        }

        manifest.append(
            record
        )

        print()
        print(
            f"{family}: {cid}"
        )
        print(
            f"  images={len(imgs)}"
        )
        print(
            f"  question={benchmark_question}"
        )
        print(
            f"  choices={choices}"
        )
        print(
            f"  gold={review.get('correct_answer')}"
        )

    manifest_path = (
        OUT
        / "pilot_manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    return manifest


def prepare_qwen_image(
    source_path: str,
    case_id: str,
    index: int,
    max_dimension: int = 448,
) -> Path:
    """
    Downscale images before sending them to Qwen to reduce vision tokens.
    """
    from PIL import Image

    source = Path(
        source_path
    )

    output_dir = (
        OUT
        / "qwen_input_images"
        / case_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / f"{index:02d}.jpg"
    )

    image = Image.open(
        source
    ).convert("RGB")

    scale = min(
        1.0,
        max_dimension
        / max(
            image.width,
            image.height,
        ),
    )

    if scale < 1.0:
        width = max(
            1,
            round(
                image.width
                * scale
            ),
        )

        height = max(
            1,
            round(
                image.height
                * scale
            ),
        )

        image = image.resize(
            (
                width,
                height,
            ),
            Image.Resampling.LANCZOS,
        )

    image.save(
        output_path,
        format="JPEG",
        quality=88,
    )

    return output_path


def to_data_url(
    path: str,
) -> str:
    p = Path(
        path
    )

    mime, _ = (
        mimetypes.guess_type(
            p.name
        )
    )

    mime = (
        mime
        or "image/jpeg"
    )

    b64 = base64.b64encode(
        p.read_bytes()
    ).decode(
        "ascii"
    )

    return (
        f"data:{mime};base64,{b64}"
    )


def parse_jsonish(
    text: str,
) -> dict:
    text = text.strip()

    try:
        return json.loads(
            text
        )
    except Exception:
        pass

    m = re.search(
        r"\{[\s\S]*\}",
        text,
    )

    if m:
        try:
            return json.loads(
                m.group(0)
            )
        except Exception:
            pass

    return {
        "raw_output": text
    }


def make_driver_prompt(
    record: dict,
) -> str:
    choices = ", ".join(
        record["answer_choices"]
    )

    return (
        "BENCHMARK QUESTION:\n"
        f"{record['benchmark_question']}\n\n"
        "ALLOWED ANSWER CHOICES:\n"
        f"{choices}\n\n"
        "Answer the benchmark question as the driver. "
        "The `answer` field must exactly equal one of the "
        "allowed answer choices."
    )


def validate_prediction(
    pred: dict,
    record: dict,
) -> dict:
    answer = str(
        pred.get(
            "answer",
            "",
        )
    ).strip().upper()

    choices = {
        str(c).strip().upper()
        for c in record[
            "answer_choices"
        ]
    }

    pred[
        "answer"
    ] = answer

    pred[
        "valid_choice"
    ] = (
        answer in choices
    )

    if not pred[
        "valid_choice"
    ]:
        pred[
            "validation_error"
        ] = (
            "Model answer is not "
            "one of the allowed choices."
        )

    return pred


def run_qwen(
    record: dict,
    base_url: str,
    model: str,
) -> dict:
    content: list[dict] = [
        {
            "type": "text",
            "text":
                make_driver_prompt(
                    record
                ),
        }
    ]

    qwen_paths = []

    for index, source_path in enumerate(
        record["images"],
        1,
    ):
        resized = prepare_qwen_image(
            source_path,
            record["case_id"],
            index,
            max_dimension=448,
        )

        qwen_paths.append(
            resized
        )

        content.append({
            "type": "text",
            "text":
                f"Observation {index}",
        })

        content.append({
            "type": "image_url",
            "image_url": {
                "url":
                    to_data_url(
                        str(resized)
                    )
            },
        })

    print(
        "  Qwen input images:"
    )

    from PIL import Image

    for path in qwen_paths:
        with Image.open(
            path
        ) as im:
            print(
                f"    {path.name}: "
                f"{im.width}x{im.height}"
            )

    print()
    print(
        "  QUESTION:"
    )
    print(
        f"  {record['benchmark_question']}"
    )
    print(
        "  CHOICES:",
        record["answer_choices"],
    )

    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 180,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM,
            },
            {
                "role": "user",
                "content": content,
            },
        ],
    }

    req = urllib.request.Request(
        base_url.rstrip("/")
        + "/chat/completions",
        data=json.dumps(
            payload
        ).encode(
            "utf-8"
        ),
        headers={
            "Content-Type":
                "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            req,
            timeout=600,
        ) as resp:
            response = json.loads(
                resp.read().decode(
                    "utf-8"
                )
            )

    except urllib.error.HTTPError as exc:
        body = exc.read().decode(
            "utf-8",
            errors="replace",
        )

        raise RuntimeError(
            f"Qwen HTTP {exc.code}:\n"
            f"{body}"
        ) from exc

    raw = (
        response[
            "choices"
        ][0][
            "message"
        ][
            "content"
        ]
    )

    print()
    print(
        "  RAW QWEN:"
    )
    print(
        raw
    )
    print()

    parsed = parse_jsonish(
        raw
    )

    parsed[
        "raw_output"
    ] = raw

    return validate_prediction(
        parsed,
        record,
    )


def run_external_adapter(
    adapter_env: str,
    model_name: str,
    record: dict,
) -> dict:
    """
    Senna/OmniDrive adapter receives ONLY the sanitized model_input.json.
    Gold labels never enter the adapter process.
    """
    cmd_text = os.environ.get(
        adapter_env
    )

    if not cmd_text:
        return {
            "status": "NOT_RUN",
            "reason":
                f"{adapter_env} is not set",
        }

    family = record[
        "family"
    ]

    input_path = Path(
        record[
            "model_input_path"
        ]
    )

    output_path = (
        PRED_DIR
        / f"{model_name}__{family}.json"
    )

    cmd = (
        shlex.split(
            cmd_text
        )
        + [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )

    print()
    print(
        "  QUESTION:"
    )
    print(
        f"  {record['benchmark_question']}"
    )
    print(
        "  CHOICES:",
        record["answer_choices"],
    )
    print(
        "  RUN:",
        shlex.join(
            cmd
        ),
    )

    subprocess.run(
        cmd,
        check=True,
    )

    if not output_path.exists():
        raise RuntimeError(
            "Adapter did not create "
            f"{output_path}"
        )

    pred = json.loads(
        output_path.read_text(
            encoding="utf-8"
        )
    )

    return validate_prediction(
        pred,
        record,
    )


def normalized(
    v: Any,
) -> str:
    return str(
        v or ""
    ).strip().upper()


def score_one(
    pred: dict,
    human: dict,
) -> dict:
    gold = normalized(
        human.get(
            "correct_answer"
        )
    )

    predicted = normalized(
        pred.get(
            "answer"
        )
    )

    return {
        "gold_answer":
            gold or None,
        "predicted_answer":
            predicted or None,
        "valid_choice":
            pred.get(
                "valid_choice"
            ),
        "answer_exact":
            (
                predicted == gold
                if gold
                and predicted
                else None
            ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--prepare",
        action="store_true",
    )

    ap.add_argument(
        "--run",
        choices=[
            "qwen",
            "senna",
            "omnidrive",
            "all",
        ],
    )

    ap.add_argument(
        "--family",
        choices=[
            "temporal",
            "cross_view",
            "decision",
        ],
        default=None,
        help=(
            "Run only one DriveAnswer "
            "question family."
        ),
    )

    ap.add_argument(
        "--qwen-url",
        default=
            "http://127.0.0.1:8000/v1",
    )

    ap.add_argument(
        "--qwen-model",
        default=
            "Qwen/Qwen3-VL-4B-Instruct",
    )

    args = ap.parse_args()

    manifest_path = (
        OUT
        / "pilot_manifest.json"
    )

    if (
        args.prepare
        or not manifest_path.exists()
    ):
        manifest = prepare()
    else:
        manifest = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )

    if not args.run:
        print(
            "\nPrepared:",
            manifest_path,
        )
        return

    family_map = {
        "temporal":
            "QF_TEMPORAL_RECOVERY",
        "cross_view":
            "QF_CROSS_VIEW_RECOVERY",
        "decision":
            "QF_EVIDENCE_CONDITIONED_DECISION",
    }

    if args.family is not None:
        wanted_family = family_map[
            args.family
        ]

        manifest = [
            record
            for record in manifest
            if record["family"]
            == wanted_family
        ]

    models = (
        [args.run]
        if args.run != "all"
        else [
            "qwen",
            "senna",
            "omnidrive",
        ]
    )

    all_results = []

    for record in manifest:
        for model_name in models:
            print(
                f"\n[{model_name}] "
                f"{record['family']}"
            )

            if model_name == "qwen":
                pred = run_qwen(
                    record,
                    args.qwen_url,
                    args.qwen_model,
                )

            elif model_name == "senna":
                pred = run_external_adapter(
                    "SENNA_ADAPTER",
                    "senna",
                    record,
                )

            else:
                pred = run_external_adapter(
                    "OMNIDRIVE_ADAPTER",
                    "omnidrive",
                    record,
                )

            score = score_one(
                pred,
                record.get(
                    "human_review",
                    {},
                ),
            )

            result = {
                "model":
                    model_name,
                "case_id":
                    record[
                        "case_id"
                    ],
                "family":
                    record[
                        "family"
                    ],
                "benchmark_question":
                    record[
                        "benchmark_question"
                    ],
                "answer_choices":
                    record[
                        "answer_choices"
                    ],
                "prediction":
                    pred,
                "score":
                    score,
            }

            all_results.append(
                result
            )

            print(
                json.dumps(
                    result,
                    indent=2,
                )
            )

    # Do not overwrite prior model results when debugging one family.
    out_file = (
        OUT
        / "pilot_results.json"
    )

    existing = []

    if out_file.exists():
        try:
            existing = json.loads(
                out_file.read_text(
                    encoding="utf-8"
                )
            )
        except Exception:
            existing = []

    keys_new = {
        (
            x["model"],
            x["case_id"],
        )
        for x in all_results
    }

    merged = [
        x
        for x in existing
        if (
            x.get("model"),
            x.get("case_id"),
        )
        not in keys_new
    ]

    merged.extend(
        all_results
    )

    out_file.write_text(
        json.dumps(
            merged,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\nWrote:",
        out_file,
    )


if __name__ == "__main__":
    main()
