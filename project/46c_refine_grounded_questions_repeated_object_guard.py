#!/usr/bin/env python3
"""
46c_refine_grounded_questions_repeated_object_guard.py

Refine legacy DriveAnswer READY questions into precise, visually grounded questions.

Pipeline:
  READY benchmark record
    -> extract queried ROI(s) + family + original question
    -> build non-answer-leaking referent description
    -> question-generator expert
    -> verifier expert
    -> accept / send to human review

IMPORTANT:
- Only the target ROI(s), object category/appearance, camera/frame context,
  and question family are exposed to the generator.
- The generator NEVER receives the gold relation/answer.
- The verifier checks uniqueness, non-leakage, grammatical clarity, and whether
  the question still asks the same family-level task.
- Generic legacy phrases such as "referenced road user", "highlighted object",
  and "grounded road user" are targeted first.
- To avoid evaluation-style affinity, this script writes the generator/verifier
  model names into provenance. Do not benchmark the same model as the final
  benchmark model without reporting that construction choice.

Run:
  cd ~/Desktop/nuscenes/driveanswer_world_truth_completion

  python 46c_refine_grounded_questions_repeated_object_guard.py \
    --endpoint http://127.0.0.1:8000/v1 \
    --generator-model Qwen/Qwen3-VL-4B-Instruct \
    --verifier-model Qwen/Qwen3-VL-4B-Instruct \
    --limit 10

Then full:
  python 46c_refine_grounded_questions_repeated_object_guard.py \
    --endpoint http://127.0.0.1:8000/v1 \
    --generator-model Qwen/Qwen3-VL-4B-Instruct \
    --verifier-model Qwen/Qwen3-VL-4B-Instruct

Outputs:
  driveanswer_question_refinement/
    refined_questions.jsonl
    accepted_refined_questions.jsonl
    needs_human_question_review.jsonl
    refinement_summary.json
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image


GENERIC_PATTERNS = [
    r"\breferenced road user\b",
    r"\breferenced road users\b",
    r"\bgrounded road user\b",
    r"\bhighlighted road user\b",
    r"\bhighlighted pedestrian\b",
    r"\bhighlighted vehicle\b",
    r"\bhighlighted object\b",
    r"\breferenced object\b",
    r"\breferenced entity\b",
    r"\btarget road user\b",
]

MAX_SIDE = 448


def norm(v: Any) -> str:
    return "" if v is None else str(v).strip()


def upper(v: Any) -> str:
    return norm(v).upper().replace(" ", "_").replace("-", "_")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def source_candidate(rec: dict) -> dict:
    src = rec.get("source_record")
    if isinstance(src, dict):
        if isinstance(src.get("candidate"), dict):
            return src["candidate"]
        return src
    return rec


def needs_refinement(question: str) -> bool:
    q = question.lower()
    return any(re.search(p, q) for p in GENERIC_PATTERNS)


def walk_dicts(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from walk_dicts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_dicts(v)


def infer_category(obj: dict) -> str:
    for key in ("category", "category_name", "entity_category", "category_label"):
        if norm(obj.get(key)):
            return norm(obj[key])
    return ""


def resolve_image(filename: str, project_root: Path, nuscenes_root: Path):
    p = Path(filename).expanduser()
    if p.is_absolute() and p.exists():
        return p

    candidates = [
        project_root / p,
        nuscenes_root / p,
        nuscenes_root / "v1.0-mini" / p,
    ]
    for x in candidates:
        if x.exists():
            return x
    return None


def image_data_url(path: Path, crop=None):
    with Image.open(path) as im:
        im = im.convert("RGB")

        if crop is not None:
            x1, y1, x2, y2 = crop
            w, h = im.size
            pad_x = max(12, int((x2 - x1) * 0.25))
            pad_y = max(12, int((y2 - y1) * 0.25))
            crop_box = (
                max(0, int(x1 - pad_x)),
                max(0, int(y1 - pad_y)),
                min(w, int(x2 + pad_x)),
                min(h, int(y2 + pad_y)),
            )
            im = im.crop(crop_box)

        w, h = im.size
        scale = min(1.0, MAX_SIDE / max(w, h))
        if scale < 1.0:
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))))

        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)

    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def position_phrase(bbox, width=1600, height=900):
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return ""

    x1, y1, x2, y2 = map(float, bbox)
    cx = (x1 + x2) / 2 / width
    cy = (y1 + y2) / 2 / height

    if cx < .33:
        horiz = "left side"
    elif cx > .67:
        horiz = "right side"
    else:
        horiz = "center"

    if cy < .40:
        vert = "upper"
    elif cy > .68:
        vert = "lower"
    else:
        vert = "middle"

    return f"{vert} {horiz} of the image"


def extract_roi_targets(rec: dict):
    """
    Returns target descriptors for question generation without exposing the
    relation answer.

    Each item:
      role, category, filename, camera, bbox, coarse_position
    """
    c = source_candidate(rec)
    targets = []

    def add(role, obj, filename="", camera="", bbox=None, width=1600, height=900):
        category = infer_category(obj)
        if not category and isinstance(obj.get("label"), str):
            category = obj["label"]

        targets.append({
            "role": upper(role) or "TARGET",
            "category": category,
            "filename": filename,
            "camera": camera,
            "bbox": bbox,
            "coarse_position": position_phrase(bbox, width, height) if bbox else "",
        })

    # Current cross-view schema.
    evidence = c.get("evidence")
    if isinstance(evidence, list):
        for ev in evidence:
            if not isinstance(ev, dict):
                continue
            filename = ev.get("filename", "")
            camera = ev.get("camera", "")
            obs = ev.get("observations")
            if isinstance(obs, list):
                for o in obs:
                    if isinstance(o, dict):
                        add(
                            o.get("entity_role") or "TARGET",
                            o,
                            o.get("filename") or filename,
                            o.get("camera") or camera,
                            o.get("bbox_2d"),
                            o.get("frame_width", 1600),
                            o.get("frame_height", 900),
                        )

    # Temporal schema.
    frames = c.get("frames")
    if isinstance(frames, list):
        for fr in frames:
            if not isinstance(fr, dict):
                continue
            filename = fr.get("filename") or fr.get("source_filename") or ""
            camera = fr.get("camera", "")
            obs = fr.get("observations")
            if isinstance(obs, list):
                for o in obs:
                    if isinstance(o, dict):
                        add(
                            o.get("entity_role") or "TARGET",
                            o,
                            o.get("filename") or filename,
                            o.get("camera") or camera,
                            o.get("bbox_2d"),
                            o.get("frame_width", 1600),
                            o.get("frame_height", 900),
                        )

    # Static review schema.
    raw = c.get("raw_record")
    if isinstance(raw, dict):
        images = raw.get("images")
        if isinstance(images, list):
            for im in images:
                if not isinstance(im, dict):
                    continue
                filename = im.get("source_path") or im.get("source_filename") or ""
                camera = im.get("camera", "")
                entries = im.get("projection_entries")
                if isinstance(entries, list):
                    for e in entries:
                        if not isinstance(e, dict):
                            continue
                        role = upper(e.get("label"))
                        role = role.replace("ENTITY_A", "ENDPOINT_A").replace(
                            "ENTITY_B", "ENDPOINT_B"
                        )
                        add(
                            role or "TARGET",
                            e,
                            filename,
                            camera,
                            e.get("bbox"),
                            1600,
                            900,
                        )

    # Single L3-style target.
    if not targets and c.get("filename"):
        add(
            "TARGET",
            c,
            c.get("filename", ""),
            c.get("camera", ""),
            c.get("bbox_2d"),
            1600,
            900,
        )

    # Deduplicate same role/object across temporal frames; keep best/biggest ROI
    # per role for appearance description.
    by_role = {}
    for t in targets:
        bbox = t.get("bbox")
        area = 0
        if isinstance(bbox, list) and len(bbox) == 4:
            area = max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])
        role = t["role"]
        if role not in by_role or area > by_role[role][0]:
            by_role[role] = (area, t)

    return [x[1] for x in by_role.values()]


def api_chat(endpoint, model, messages, max_tokens=600):
    url = endpoint.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=300) as resp:
        obj = json.loads(resp.read().decode("utf-8"))

    return obj["choices"][0]["message"]["content"]


def parse_json(text):
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass

    first = text.find("{")
    last = text.rfind("}")
    if first >= 0 and last > first:
        try:
            return json.loads(text[first:last+1])
        except Exception:
            pass

    return {}


def generator_messages(rec, targets, root, nuscenes_root):
    family = rec["question_family"]
    original = rec["question"]

    target_text = []
    content = []

    for i, t in enumerate(targets, 1):
        target_text.append(
            f"{t['role']}: category={t['category'] or 'unknown'}, "
            f"camera={t['camera'] or 'unknown'}, "
            f"coarse_position={t['coarse_position'] or 'unknown'}"
        )

        p = resolve_image(t["filename"], root, nuscenes_root)
        if p is not None:
            # Full context image.
            content.append({
                "type": "text",
                "text": f"Context image for {t['role']} ({t['camera']})",
            })
            content.append({
                "type": "image_url",
                "image_url": {"url": image_data_url(p)},
            })

            # ROI crop reveals WHICH object is being described to the construction
            # expert, but it will not be shown to the benchmarked model.
            if t.get("bbox"):
                content.append({
                    "type": "text",
                    "text": f"ROI crop for {t['role']}",
                })
                content.append({
                    "type": "image_url",
                    "image_url": {"url": image_data_url(p, t["bbox"])},
                })

    prompt = f"""
You are the DriveAnswer QUESTION-GENERATOR expert.

Question family: {family}

Legacy question:
{original}

Queried ROI metadata:
{chr(10).join(target_text)}

Rewrite the legacy question so a vision-language model can identify the exact
queried road user(s) from the raw image(s), WITHOUT being shown an overlay.

Requirements:
1. Preserve the original question family and semantic task.
2. Replace vague phrases such as "referenced road user" or "highlighted object"
   with a concise visual referring expression.
3. Use only visually evident attributes: object class, clothing/body appearance,
   vehicle color/type, coarse image position, camera/view, temporal frame, or a
   visually defensible ordinal among same-category objects.
4. Explicitly inspect the FULL context image for same-category distractors before
   writing the referent. Do not assume the ROI crop is unique.
5. If several visually similar objects are present, use a stable qualifier such
   as "leftmost", "rightmost", "closest to the center", or "third from the left"
   ONLY when that ordering is visually obvious in the relevant frame.
6. DO NOT reveal or strongly imply the answer relation, motion state, recovery
   result, or sufficiency label.
7. Do not mention hidden IDs, track tokens, graph nodes, bounding boxes, or ROI.
8. If two objects are queried, give each a distinct referring expression.
9. Prefer natural wording over long attribute lists.
10. If the target is tiny, heavily occluded, or remains indistinguishable from
    nearby same-category objects even after a defensible spatial/ordinal qualifier,
    set status to NEEDS_HUMAN_REVIEW instead of guessing.
11. Bicycle racks, cones, barriers, parked objects, and other static scene objects
    are allowed targets. Do NOT reject them merely because they are static.
12. For repeated-object categories such as traffic cones, barriers, bicycle racks,
    bollards, parked vehicles, or similar repeated scene elements: if more than
    one same-category instance is visible, the referring expression MUST contain
    a distinctive qualifier that uniquely identifies the intended instance
    (for example: leftmost/rightmost, second/third from the left, closest to the
    center, nearest to the curb, or another stable visible cue). A generic phrase
    such as "the orange traffic cone near the center" is NOT sufficient when
    multiple similar cones are visible.

Return JSON only:
{{
  "status": "ACCEPT|NEEDS_HUMAN_REVIEW",
  "refined_question": "...",
  "referents": [
    {{"role": "TARGET|ENDPOINT_A|ENDPOINT_B", "description": "..."}}
  ],
  "reason": "..."
}}
""".strip()

    return [
        {
            "role": "system",
            "content": (
                "You generate precise, answer-neutral referring expressions "
                "for a visual-driving benchmark."
            ),
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt}] + content,
        },
    ]


def verifier_messages(rec, targets, generated, root, nuscenes_root):
    content = []

    # Verifier sees full image + target crops only to check whether the generated
    # descriptions are visually defensible and unique.
    for t in targets:
        p = resolve_image(t["filename"], root, nuscenes_root)
        if p is None:
            continue

        content.append({
            "type": "text",
            "text": f"Context for {t['role']} ({t['camera']})",
        })
        content.append({
            "type": "image_url",
            "image_url": {"url": image_data_url(p)},
        })

        if t.get("bbox"):
            content.append({
                "type": "text",
                "text": f"Gold construction ROI crop for {t['role']}",
            })
            content.append({
                "type": "image_url",
                "image_url": {"url": image_data_url(p, t["bbox"])},
            })

    prompt = f"""
You are the DriveAnswer QUESTION VERIFIER.

Family:
{rec['question_family']}

Original question:
{rec['question']}

Proposed refined question:
{generated.get('refined_question','')}

Proposed referents:
{json.dumps(generated.get('referents', []), ensure_ascii=False)}

Verify ALL of the following:
- UNIQUE: each referring expression identifies the intended ROI rather than
  several same-looking nearby objects.
- DISTRACTOR_AWARE: inspect the full context image and determine whether visually
  similar same-category distractors exist.
- ORDINAL_VALID: if the wording uses "leftmost", "rightmost", "second", "third",
  etc., confirm that the ordering is obvious and stable in the relevant frame.
- VISUAL: every attribute used is actually visible.
- SIZE/OCCLUSION: the target is large and visible enough to be reasonably
  identifiable; tiny/far/heavily occluded repeated objects should not be accepted.
- NON_LEAKING: wording does not reveal the answer relation/motion/recovery/
  sufficiency outcome.
- FAMILY_PRESERVING: the same benchmark task is still being asked.
- CLEAR: natural and grammatically understandable.

Important:
- Static targets such as bicycle racks, cones, barriers, and parked objects are
  allowed. Do not reject them merely for being static.
- For repeated-object categories (traffic cones, barriers, bicycle racks,
  bollards, parked vehicles, etc.), if same_category_count_estimate > 1, the
  referring expression MUST include a distinctive qualifier that uniquely
  selects the intended instance.
- A generic phrase such as "the orange traffic cone near the center" must NOT
  be accepted when multiple visually similar cones are present.
- If multiple same-category objects exist and the current referent is ambiguous,
  use REVISE with a unique spatial/ordinal expression when possible.
- If no defensible unique expression exists, use REJECT.

Return JSON only:
{{
  "decision": "ACCEPT|REVISE|REJECT",
  "unique": true,
  "distractor_aware": true,
  "ordinal_valid": true,
  "visual": true,
  "size_occlusion_ok": true,
  "non_leaking": true,
  "family_preserving": true,
  "clear": true,
  "same_category_count_estimate": 1,
  "suggested_question": "...",
  "reason": "..."
}}
""".strip()

    return [
        {
            "role": "system",
            "content": (
                "You verify grounded benchmark questions conservatively. "
                "Count/inspect same-category distractors in the full scene, "
                "accept static objects when uniquely identifiable, and reject "
                "or revise ambiguous referring expressions."
            ),
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt}] + content,
        },
    ]


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--root",
        type=Path,
        default=Path.home()
        / "Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    ap.add_argument(
        "--nuscenes-root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes",
    )
    ap.add_argument(
        "--input",
        type=Path,
        default=None,
    )
    ap.add_argument(
        "--endpoint",
        default="http://127.0.0.1:8000/v1",
    )
    ap.add_argument(
        "--generator-model",
        default="Qwen/Qwen3-VL-4B-Instruct",
    )
    ap.add_argument(
        "--verifier-model",
        default="Qwen/Qwen3-VL-4B-Instruct",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--all-ready", action="store_true")

    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    nuscenes_root = args.nuscenes_root.expanduser().resolve()

    input_path = (
        args.input.expanduser().resolve()
        if args.input
        else root
        / "driveanswer_mini_reconciled_v4"
        / "mini_benchmark_ready.jsonl"
    )

    rows = read_jsonl(input_path)

    if not args.all_ready:
        rows = [r for r in rows if needs_refinement(r.get("question", ""))]

    if args.limit:
        rows = rows[:args.limit]

    output_dir = root / "driveanswer_question_refinement_v46c"
    output_dir.mkdir(parents=True, exist_ok=True)

    refined = []
    accepted = []
    review = []

    for i, rec in enumerate(rows, 1):
        targets = extract_roi_targets(rec)

        if not targets:
            item = {
                "case_id": rec["case_id"],
                "question_family": rec["question_family"],
                "original_question": rec["question"],
                "status": "NEEDS_HUMAN_REVIEW",
                "reason": "NO_QUERY_ROI_RECOVERED",
                "source_record": rec,
            }
            refined.append(item)
            review.append(item)
            print(
                f"{i}/{len(rows)} REVIEW {rec['case_id']} "
                "NO_QUERY_ROI_RECOVERED"
            )
            continue

        try:
            gen_raw = api_chat(
                args.endpoint,
                args.generator_model,
                generator_messages(
                    rec,
                    targets,
                    root,
                    nuscenes_root,
                ),
            )
            gen = parse_json(gen_raw)

            if (
                upper(gen.get("status")) != "ACCEPT"
                or not norm(gen.get("refined_question"))
            ):
                item = {
                    "case_id": rec["case_id"],
                    "question_family": rec["question_family"],
                    "original_question": rec["question"],
                    "status": "NEEDS_HUMAN_REVIEW",
                    "reason": "GENERATOR_UNCERTAIN",
                    "generator": gen,
                    "generator_raw": gen_raw,
                    "targets": targets,
                    "source_record": rec,
                }
                refined.append(item)
                review.append(item)
                print(
                    f"{i}/{len(rows)} REVIEW {rec['case_id']} "
                    "GENERATOR_UNCERTAIN"
                )
                continue

            verify_raw = api_chat(
                args.endpoint,
                args.verifier_model,
                verifier_messages(
                    rec,
                    targets,
                    gen,
                    root,
                    nuscenes_root,
                ),
            )
            ver = parse_json(verify_raw)

            checks = [
                bool(ver.get("unique")),
                bool(ver.get("distractor_aware")),
                bool(ver.get("ordinal_valid")),
                bool(ver.get("visual")),
                bool(ver.get("size_occlusion_ok")),
                bool(ver.get("non_leaking")),
                bool(ver.get("family_preserving")),
                bool(ver.get("clear")),
            ]

            decision = upper(ver.get("decision"))

            repeated_count = ver.get("same_category_count_estimate", 1)
            try:
                repeated_count = int(repeated_count)
            except Exception:
                repeated_count = 1

            proposed_q = norm(
                ver.get("suggested_question")
                if decision == "REVISE" and norm(ver.get("suggested_question"))
                else gen.get("refined_question")
            )

            qualifier_patterns = [
                r"\bleftmost\b", r"\brightmost\b",
                r"\bfirst\b", r"\bsecond\b", r"\bthird\b",
                r"\bfourth\b", r"\bfifth\b",
                r"\bfrom the left\b", r"\bfrom the right\b",
                r"\bclosest to\b", r"\bnearest to\b",
                r"\bfarthest from\b", r"\bnext to\b",
                r"\bby the curb\b", r"\bnear the curb\b",
                r"\bon the far left\b", r"\bon the far right\b",
            ]
            has_distinctive_qualifier = any(
                re.search(p, proposed_q.lower())
                for p in qualifier_patterns
            )

            repeated_object_guard_ok = (
                repeated_count <= 1 or has_distinctive_qualifier
            )

            if decision == "ACCEPT" and all(checks) and repeated_object_guard_ok:
                final_q = norm(gen["refined_question"])
                status = "ACCEPTED"
            elif (
                decision == "REVISE"
                and all(checks)
                and norm(ver.get("suggested_question"))
                and repeated_object_guard_ok
            ):
                final_q = norm(ver["suggested_question"])
                status = "ACCEPTED_AFTER_VERIFIER_REVISION"
            else:
                final_q = ""
                status = "NEEDS_HUMAN_REVIEW"

            if not repeated_object_guard_ok:
                ver["repeated_object_guard"] = "FAILED"
                ver["reason"] = (
                    norm(ver.get("reason"))
                    + " Deterministic guard: multiple same-category objects were "
                      "estimated, but the proposed referring expression lacks a "
                      "distinctive spatial/ordinal qualifier."
                ).strip()
            else:
                ver["repeated_object_guard"] = "PASSED"

            item = {
                "case_id": rec["case_id"],
                "question_family": rec["question_family"],
                "original_question": rec["question"],
                "refined_question": final_q,
                "status": status,
                "referents": gen.get("referents", []),
                "generator": gen,
                "verifier": ver,
                "targets": targets,
                "provenance": {
                    "generator_model": args.generator_model,
                    "verifier_model": args.verifier_model,
                    "answer_exposed_to_generator": False,
                    "answer_exposed_to_verifier": False,
                    "roi_exposed_only_to_construction_experts": True,
                },
                "source_record": rec,
            }

            refined.append(item)

            if status.startswith("ACCEPTED"):
                accepted.append(item)
                print(
                    f"{i}/{len(rows)} ACCEPT {rec['case_id']}\n"
                    f"  {final_q}"
                )
            else:
                review.append(item)
                print(
                    f"{i}/{len(rows)} REVIEW {rec['case_id']} "
                    f"{ver.get('reason','')}"
                )

        except Exception as exc:
            item = {
                "case_id": rec["case_id"],
                "question_family": rec["question_family"],
                "original_question": rec["question"],
                "status": "NEEDS_HUMAN_REVIEW",
                "reason": f"EXPERT_ERROR: {exc!r}",
                "targets": targets,
                "source_record": rec,
            }
            refined.append(item)
            review.append(item)
            print(
                f"{i}/{len(rows)} ERROR {rec['case_id']} {exc}"
            )

    write_jsonl(
        output_dir / "refined_questions.jsonl",
        refined,
    )
    write_jsonl(
        output_dir / "accepted_refined_questions.jsonl",
        accepted,
    )
    write_jsonl(
        output_dir / "needs_human_question_review.jsonl",
        review,
    )

    summary = {
        "input_ready_records": len(read_jsonl(input_path)),
        "records_targeted_for_refinement": len(rows),
        "accepted": len(accepted),
        "needs_human_review": len(review),
        "status_counts": dict(Counter(x["status"] for x in refined)),
        "family_counts": dict(
            Counter(x["question_family"] for x in refined)
        ),
        "policy": {
            "generic_questions_only_by_default": True,
            "question_generator_receives_gold_answer": False,
            "verifier_receives_gold_answer": False,
            "construction_experts_receive_roi": True,
            "benchmarked_model_receives_roi_overlay": False,
        },
        "construction_models": {
            "generator": args.generator_model,
            "verifier": args.verifier_model,
        },
    }

    (output_dir / "refinement_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n=== QUESTION REFINEMENT SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\nWrote:", output_dir)


if __name__ == "__main__":
    main()
