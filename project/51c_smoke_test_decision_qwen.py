#!/usr/bin/env python3
"""
51c_smoke_test_decision_qwen.py

Targeted Qwen smoke test for Stage-51 decision observation packages.

Purpose:
- Test ONLY a tiny representative subset before any full 82-case run.
- Validate the actual serialized Stage-51 fields again.
- Validate image files again.
- Send the exact intended model-visible observation package to Qwen.
- Confirm JSON response parsing.
- Save raw answers and request metadata.
- DO NOT score decision accuracy because Stage-51 reference_answer is UNRESOLVED.

Default subset:
  1 CAM_FRONT
  1 CAM_BACK
  1 CAM_BACK_RIGHT
  1 CAM_FRONT_RIGHT

Outputs:
  driveanswer_stage51_decision_observations/qwen_smoke/
    smoke_predictions.jsonl
    smoke_raw_answers.jsonl
    smoke_summary.json
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import urllib.request
from pathlib import Path
from PIL import Image

EXPECTED_CHOICES = ["PROCEED", "SLOW", "STOP", "DEFER"]
DEFAULT_CAMERAS = ["CAM_FRONT", "CAM_BACK", "CAM_BACK_RIGHT", "CAM_FRONT_RIGHT"]
MAX_SIDE = 448


def read_jsonl(path: Path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_record(rec: dict):
    problems = []

    if rec.get("question_family") != "QF_EVIDENCE_CONDITIONED_DECISION":
        problems.append(f"BAD_FAMILY:{rec.get('question_family')}")
    if rec.get("answer_choices") != EXPECTED_CHOICES:
        problems.append(f"BAD_CHOICES:{rec.get('answer_choices')}")
    if rec.get("reference_answer") != "UNRESOLVED":
        problems.append(f"REFERENCE_NOT_UNRESOLVED:{rec.get('reference_answer')}")

    cfg = rec.get("observation_configuration")
    groups = rec.get("model_visible_frames_by_camera")

    if not isinstance(cfg, dict):
        problems.append("OBSERVATION_CONFIGURATION_NOT_DICT")
        return problems
    if not isinstance(groups, dict):
        problems.append("MODEL_VISIBLE_FRAMES_NOT_DICT")
        return problems

    if cfg.get("mandatory_camera") != "CAM_FRONT":
        problems.append("MANDATORY_CAMERA_NOT_CAM_FRONT")
    if cfg.get("sequence_length") != 5:
        problems.append(f"BAD_SEQUENCE_LENGTH:{cfg.get('sequence_length')}")

    front = groups.get("CAM_FRONT")
    if not isinstance(front, list) or len(front) != 5:
        problems.append("CAM_FRONT_NOT_5_FRAMES")
        return problems

    for i, fr in enumerate(front):
        p = Path(str(fr.get("resolved_path", "")))
        if not p.exists():
            problems.append(f"CAM_FRONT_T{i}_MISSING_FILE:{p}")

    original = rec.get("original_selected_camera")
    aux = cfg.get("auxiliary_camera")

    if original == "CAM_FRONT":
        if aux is not None:
            problems.append(f"FRONT_CASE_HAS_AUX:{aux}")
        if set(groups.keys()) != {"CAM_FRONT"}:
            problems.append(f"FRONT_CASE_BAD_GROUPS:{sorted(groups.keys())}")
    else:
        if aux != original:
            problems.append(f"AUX_MISMATCH:{aux}!={original}")
        aux_frames = groups.get(aux)
        if not isinstance(aux_frames, list) or len(aux_frames) != 5:
            problems.append("AUX_NOT_5_FRAMES")
        else:
            if [x.get("sample_token") for x in front] != [x.get("sample_token") for x in aux_frames]:
                problems.append("FRONT_AUX_NOT_SYNCHRONIZED")
            for i, fr in enumerate(aux_frames):
                p = Path(str(fr.get("resolved_path", "")))
                if not p.exists():
                    problems.append(f"{aux}_T{i}_MISSING_FILE:{p}")

    return problems


def image_data_url(path: Path):
    im = Image.open(path).convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def parse_json(text: str):
    text = text.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass

    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass

    a, b = text.find("{"), text.rfind("}")
    if a >= 0 and b > a:
        try:
            return json.loads(text[a:b+1])
        except Exception:
            pass
    return {}


def api_chat(endpoint: str, model: str, messages: list[dict]):
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps({
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 350,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]


def build_messages(rec: dict):
    question = rec["refined_question"]
    cfg = rec["observation_configuration"]
    groups = rec["model_visible_frames_by_camera"]

    content = [{
        "type": "text",
        "text": (
            "You are the driver of the ego vehicle. "
            "Use only the supplied chronological camera observations to choose the safest action at the LAST frame.\n\n"
            f"Question: {question}\n"
            "Allowed answers: PROCEED, SLOW, STOP, DEFER.\n\n"
            "Definitions:\n"
            "- PROCEED: current visual evidence supports continuing normally.\n"
            "- SLOW: current visual evidence supports slowing because of a plausible conflict or developing risk.\n"
            "- STOP: current visual evidence supports stopping for an immediate or near-term conflict or traffic-control requirement.\n"
            "- DEFER: the supplied visual evidence is insufficient to choose safely.\n\n"
            "Return JSON only:\n"
            '{"answer":"PROCEED|SLOW|STOP|DEFER","reason":"brief visual reason"}'
        )
    }]

    # Present each camera as its own chronological sequence.
    # CAM_FRONT is always first.
    cameras = ["CAM_FRONT"]
    aux = cfg.get("auxiliary_camera")
    if aux:
        cameras.append(aux)

    image_count = 0
    for cam in cameras:
        content.append({
            "type": "text",
            "text": f"{cam} chronological sequence:"
        })
        for j, fr in enumerate(groups[cam], 1):
            p = Path(fr["resolved_path"])
            content.append({
                "type": "text",
                "text": f"{cam} frame {j} of 5"
            })
            content.append({
                "type": "image_url",
                "image_url": {"url": image_data_url(p)}
            })
            image_count += 1

    return [
        {
            "role": "system",
            "content": (
                "Judge the driving action only from the supplied model-visible camera evidence. "
                "Do not assume hidden map, annotation, or simulator state."
            ),
        },
        {"role": "user", "content": content},
    ], image_count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument(
        "--cameras",
        nargs="+",
        default=DEFAULT_CAMERAS,
        help="Original selected-camera groups to smoke test; first matching case from each.",
    )
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    inp = root / "driveanswer_stage51_decision_observations" / "decision_observation_packages.jsonl"
    if not inp.exists():
        raise SystemExit(f"Missing {inp}")

    rows = read_jsonl(inp)

    # Audit all 82 before selecting smoke cases.
    audit_failures = []
    for rec in rows:
        probs = validate_record(rec)
        if probs:
            audit_failures.append({
                "case_id": rec.get("case_id"),
                "problems": probs,
            })

    print("=== STAGE 51C INPUT AUDIT ===")
    print("packages:", len(rows))
    print("valid:", len(rows) - len(audit_failures))
    print("invalid:", len(audit_failures))

    if audit_failures:
        for x in audit_failures[:10]:
            print("FAIL", x)
        raise SystemExit("Input audit failed. No Qwen calls made.")

    selected = []
    missing_groups = []

    for cam in args.cameras:
        rec = next(
            (r for r in rows if r.get("original_selected_camera") == cam),
            None,
        )
        if rec is None:
            missing_groups.append(cam)
        else:
            selected.append(rec)

    if missing_groups:
        raise SystemExit(f"No record found for camera groups: {missing_groups}")

    print("smoke cases:", len(selected))
    for rec in selected:
        print(
            "  ",
            rec["original_selected_camera"],
            rec["case_id"],
            list(rec["model_visible_frames_by_camera"].keys()),
        )

    out_dir = root / "driveanswer_stage51_decision_observations" / "qwen_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_path = out_dir / "smoke_predictions.jsonl"
    raw_path = out_dir / "smoke_raw_answers.jsonl"

    for p in (pred_path, raw_path):
        if p.exists():
            p.unlink()

    successful = 0
    parse_success = 0
    failures = []

    for i, rec in enumerate(selected, 1):
        cid = rec["case_id"]
        cam = rec["original_selected_camera"]

        try:
            messages, image_count = build_messages(rec)

            expected_images = 5 if cam == "CAM_FRONT" else 10
            if image_count != expected_images:
                raise RuntimeError(
                    f"IMAGE_COUNT_MISMATCH:{image_count}!={expected_images}"
                )

            print(
                f"[{i}/{len(selected)}] CALL {cid} "
                f"group={cam} images={image_count}"
            )

            raw = api_chat(args.endpoint, args.model, messages)

            append_jsonl(raw_path, {
                "case_id": cid,
                "original_selected_camera": cam,
                "image_count": image_count,
                "raw_model_answer": raw,
            })

            parsed = parse_json(raw)
            answer = str(parsed.get("answer") or "").upper().strip()
            valid_answer = answer in EXPECTED_CHOICES

            if valid_answer:
                parse_success += 1

            append_jsonl(pred_path, {
                "case_id": cid,
                "original_selected_camera": cam,
                "image_count": image_count,
                "parsed_answer": answer,
                "valid_answer": valid_answer,
                "parsed_reason": parsed.get("reason"),
                "raw_output": raw,
                "reference_answer": "UNRESOLVED",
                "scored": False,
            })

            successful += 1
            print(
                f"[{i}/{len(selected)}] OK {cid} -> {answer} "
                f"parse_valid={valid_answer}"
            )

        except Exception as e:
            failures.append({
                "case_id": cid,
                "original_selected_camera": cam,
                "error": repr(e),
            })
            print(f"[{i}/{len(selected)}] ERROR {cid}: {e}")

    summary = {
        "input_packages_audited": len(rows),
        "input_packages_invalid": len(audit_failures),
        "smoke_cases_requested": len(selected),
        "qwen_calls_successful": successful,
        "json_answer_parse_success": parse_success,
        "failures": failures,
        "model": args.model,
        "endpoint": args.endpoint,
        "scoring_performed": False,
        "reason_not_scored": "Stage-51 decision reference answers remain UNRESOLVED.",
        "camera_groups_tested": args.cameras,
    }

    (out_dir / "smoke_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== STAGE 51C SMOKE SUMMARY ===")
    print(json.dumps(summary, indent=2))

    if failures or parse_success != len(selected):
        raise SystemExit("Smoke test did not fully pass.")

    print("SMOKE TEST PASS.")


if __name__ == "__main__":
    main()
