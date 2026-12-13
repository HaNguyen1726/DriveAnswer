#!/usr/bin/env python3
"""
47f_refine_temporal_decision_clean_surface.py

DriveAnswer Stage 47:
  A) Inspect the first DECSEQ_scene_* decision sequences produced by 45b.
  B) Generate precise grounded questions for:
       - QF_TEMPORAL_RELATION_CHANGE
       - QF_EVIDENCE_CONDITIONED_DECISION
  C) Verify the generated questions conservatively.

Inputs:
  driveanswer_mini_generation_v45b/
    temporal_relation_generated.jsonl
    decision_sequence_generated_unique.jsonl

Outputs:
  driveanswer_stage47_grounded_questions/
    scene_decision_inspection.jsonl
    temporal_relation_refined.jsonl
    temporal_relation_accepted.jsonl
    temporal_relation_needs_review.jsonl
    decision_refined.jsonl
    decision_accepted.jsonl
    decision_needs_review.jsonl
    stage47_summary.json

Important design choices:
- Construction experts may see target/relevant-agent ROI crops.
- Gold answers are NOT exposed to the question generator or verifier.
- Temporal relation questions use the selected comparison frames from 45b.
- Decision questions are grounded in the most visually relevant foreground
  agent(s) extracted by 45b; scene-level decisions are NOT rejected simply
  because they lack a pre-existing target instance.
- Repeated-object ambiguity is explicitly checked.
- This stage does not invent decision labels. Decision reference_answer remains
  UNRESOLVED until the calibrated decision expert is applied.

Run smoke test:
  cd ~/Desktop/nuscenes/driveanswer_world_truth_completion

  python 47f_refine_temporal_decision_clean_surface.py \
    --endpoint http://127.0.0.1:8000/v1 \
    --generator-model Qwen/Qwen3-VL-4B-Instruct \
    --verifier-model Qwen/Qwen3-VL-4B-Instruct \
    --temporal-limit 5 \
    --decision-limit 5

Full:
  python 47f_refine_temporal_decision_clean_surface.py \
    --endpoint http://127.0.0.1:8000/v1 \
    --generator-model Qwen/Qwen3-VL-4B-Instruct \
    --verifier-model Qwen/Qwen3-VL-4B-Instruct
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


def api_chat(endpoint, model, messages, max_tokens=800):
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


def parse_json(text: str) -> dict:
    text = text.strip()
    try:
        x = json.loads(text)
        return x if isinstance(x, dict) else {}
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


def resolve_image(filename: str, project_root: Path, nuscenes_root: Path):
    if not filename:
        return None
    p = Path(filename).expanduser()
    if p.is_absolute() and p.exists():
        return p

    for x in (
        project_root / p,
        nuscenes_root / p,
        nuscenes_root / "v1.0-mini" / p,
    ):
        if x.exists():
            return x
    return None


def image_data_url(path: Path, crop=None):
    with Image.open(path) as im:
        im = im.convert("RGB")
        if crop is not None:
            x1, y1, x2, y2 = crop
            w, h = im.size
            padx = max(16, int((x2 - x1) * 0.30))
            pady = max(16, int((y2 - y1) * 0.30))
            box = (
                max(0, int(x1 - padx)),
                max(0, int(y1 - pady)),
                min(w, int(x2 + padx)),
                min(h, int(y2 + pady)),
            )
            im = im.crop(box)

        w, h = im.size
        s = min(1.0, MAX_SIDE / max(w, h))
        if s < 1:
            im = im.resize((max(1, int(w*s)), max(1, int(h*s))))

        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)

    return "data:image/jpeg;base64," + base64.b64encode(
        buf.getvalue()
    ).decode("ascii")


def position_phrase(bbox, width=1600, height=900):
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return ""
    x1, y1, x2, y2 = map(float, bbox)
    cx = (x1+x2)/2/width
    cy = (y1+y2)/2/height

    h = "left" if cx < .33 else "right" if cx > .67 else "center"
    v = "upper" if cy < .40 else "lower" if cy > .68 else "middle"
    return f"{v} {h}"


# ---------------------------------------------------------------------
# Scene-decision inspection
# ---------------------------------------------------------------------

def inspect_scene_decisions(decisions: list[dict], first_n=32):
    rows = [x for x in decisions if x.get("case_id", "").startswith("DECSEQ_scene_")]
    rows = rows[:first_n]

    out = []
    for x in rows:
        agents = x.get("decision_relevant_agents")
        if not isinstance(agents, list):
            agents = []

        good = [
            a for a in agents
            if int(a.get("visible_frames", 0) or 0) >= 2
            and int(a.get("clean_frames", 0) or 0) >= 1
        ]

        status = (
            "NO_RELEVANT_AGENT_CANDIDATE"
            if not good
            else "ONE_RELEVANT_AGENT"
            if len(good) == 1
            else "MULTIPLE_RELEVANT_AGENT_CANDIDATES"
        )

        out.append({
            "case_id": x["case_id"],
            "selected_camera": x.get("selected_camera"),
            "sequence_length": len(x.get("frames", [])),
            "candidate_agent_count": len(agents),
            "usable_agent_count": len(good),
            "inspection_status": status,
            "top_agents": [
                {
                    "instance_token": a.get("instance_token"),
                    "category": a.get("category"),
                    "visible_frames": a.get("visible_frames"),
                    "clean_frames": a.get("clean_frames"),
                    "max_pixel_height": a.get("max_pixel_height"),
                    "best_frame_index": a.get("best_frame_index"),
                    "best_bbox_2d": a.get("best_bbox_2d"),
                    "best_filename": a.get("best_filename"),
                }
                for a in good[:5]
            ],
        })

    return out


# ---------------------------------------------------------------------
# Temporal relation question generation
# ---------------------------------------------------------------------

def temporal_target_material(item: dict, root: Path, nuscenes_root: Path):
    cmp_ = item.get("comparison_frames", {})
    idxs = [
        cmp_.get("earlier_frame_index"),
        cmp_.get("later_frame_index"),
    ]

    mats = []
    for idx in idxs:
        if idx is None:
            continue
        fr = next(
            (f for f in item.get("frames", [])
             if f.get("frame_index") == idx),
            None,
        )
        if not fr:
            continue

        obs = (fr.get("observations") or [{}])[0]
        fn = fr.get("filename") or obs.get("filename")
        p = resolve_image(fn, root, nuscenes_root)
        mats.append({
            "frame_index": idx,
            "camera": fr.get("camera"),
            "filename": fn,
            "path": p,
            "bbox": obs.get("bbox_2d"),
            "position": position_phrase(
                obs.get("bbox_2d"),
                obs.get("frame_width", 1600),
                obs.get("frame_height", 900),
            ),
        })
    return mats


def temporal_generator_messages(item, mats):
    content = []

    for m_ in mats:
        if m_["path"] is None:
            continue
        content.append({
            "type": "text",
            "text": f"Full comparison frame {m_['frame_index']+1} ({m_['camera']})",
        })
        content.append({
            "type": "image_url",
            "image_url": {"url": image_data_url(m_["path"])},
        })
        if m_.get("bbox"):
            content.append({
                "type": "text",
                "text": f"Construction-only ROI crop for target in frame {m_['frame_index']+1}",
            })
            content.append({
                "type": "image_url",
                "image_url": {"url": image_data_url(m_["path"], m_["bbox"])},
            })

    prompt = f"""
You are the DriveAnswer temporal-relation QUESTION-GENERATOR expert.

Family: QF_TEMPORAL_RELATION_CHANGE
Selected camera: {item.get('selected_camera')}
Comparison frames:
{json.dumps([{k:v for k,v in m_.items() if k not in ('path','bbox')} for m_ in mats], ensure_ascii=False)}

Generate a precise, answer-neutral question whose expected answer is exactly
CHANGED or UNCHANGED for a SPECIFIC spatial/map relation across the selected
comparison times.

Requirements:
- Identify the exact target with a visually grounded referring expression.
- Ask whether the concrete relation itself CHANGES or REMAINS UNCHANGED between
  the selected comparison frames.
- The wording must be answerable with exactly CHANGED or UNCHANGED. Do NOT phrase
  it as a yes/no question, a left-or-right choice, or two separate propositions.
- Name the concrete reference object/map element when visually defensible, rather
  than vague wording such as "surrounding environment".
- Use only visible attributes: class, color/appearance, clothing, coarse position,
  camera/view, or defensible ordinal/spatial qualifiers.
- Inspect same-category distractors in the full frame.
- If multiple similar objects exist, use a unique stable qualifier.
- Do NOT reveal whether the relation changed.
- Do NOT mention IDs, ROI, bounding boxes, relation signatures, or gold labels.
- Static objects are valid targets.
- If no unique referent or concrete comparison relation is defensible, return
  NEEDS_HUMAN_REVIEW.

Return JSON only:
{{
  "status": "ACCEPT|NEEDS_HUMAN_REVIEW",
  "refined_question": "...",
  "referent": "...",
  "same_category_count_estimate": 1,
  "reason": "..."
}}
""".strip()

    return [
        {"role": "system", "content": "Generate precise grounded temporal-driving benchmark questions."},
        {"role": "user", "content": [{"type": "text", "text": prompt}] + content},
    ]


def temporal_verifier_messages(item, mats, gen):
    content = []
    for m_ in mats:
        if m_["path"] is None:
            continue
        content.append({
            "type": "text",
            "text": f"Full comparison frame {m_['frame_index']+1}",
        })
        content.append({
            "type": "image_url",
            "image_url": {"url": image_data_url(m_["path"])},
        })
        if m_.get("bbox"):
            content.append({
                "type": "text",
                "text": "Construction-only gold target crop",
            })
            content.append({
                "type": "image_url",
                "image_url": {"url": image_data_url(m_["path"], m_["bbox"])},
            })

    prompt = f"""
You are the DriveAnswer temporal-relation QUESTION VERIFIER.

Proposed question:
{gen.get('refined_question','')}

Verify:
- unique target referent
- visibly defensible description
- same target remains identifiable across the comparison times
- the question asks about a concrete relation/reference object or map element,
  not vague wording such as "surrounding environment"
- the expected response format is exactly CHANGED or UNCHANGED; reject yes/no,
  left/right, or conjunctive proposition wording
- repeated-object ambiguity handled
- no answer leakage
- family remains temporal relation change
- wording is clear

If multiple similar objects are visible, a distinctive qualifier is required.

Return JSON only:
{{
  "decision": "ACCEPT|REVISE|REJECT",
  "unique": true,
  "visual": true,
  "temporally_consistent": true,
  "relation_specific": true,
  "answer_choice_aligned": true,
  "distractor_aware": true,
  "non_leaking": true,
  "family_preserving": true,
  "clear": true,
  "same_category_count_estimate": 1,
  "suggested_question": "...",
  "reason": "..."
}}
""".strip()

    return [
        {"role": "system", "content": "Verify grounded temporal-driving questions conservatively."},
        {"role": "user", "content": [{"type": "text", "text": prompt}] + content},
    ]


# ---------------------------------------------------------------------
# Decision question generation
# ---------------------------------------------------------------------

def decision_material(item, root: Path, nuscenes_root: Path):
    agents = item.get("decision_relevant_agents")
    if not isinstance(agents, list):
        agents = []

    # Keep top 5 candidate agents from 45b.
    top = agents[:5]
    mats = []

    for rank, a in enumerate(top, 1):
        fn = a.get("best_filename")
        p = resolve_image(fn, root, nuscenes_root)
        mats.append({
            "rank": rank,
            "instance_token": a.get("instance_token"),
            "category": a.get("category"),
            "visible_frames": a.get("visible_frames"),
            "clean_frames": a.get("clean_frames"),
            "max_pixel_height": a.get("max_pixel_height"),
            "best_frame_index": a.get("best_frame_index"),
            "best_bbox_2d": a.get("best_bbox_2d"),
            "best_filename": fn,
            "path": p,
            "position": position_phrase(a.get("best_bbox_2d")),
        })

    return mats


def decision_generator_messages(item, mats, root, nuscenes_root):
    content = []

    # Show the full 5-frame sequence.
    for fr in item.get("frames", []):
        fn = fr.get("filename")
        p = resolve_image(fn, root, nuscenes_root)
        if p is None:
            continue
        content.append({
            "type": "text",
            "text": f"Sequence frame {fr.get('display_index', fr.get('frame_index',0)+1)} ({fr.get('camera')})",
        })
        content.append({
            "type": "image_url",
            "image_url": {"url": image_data_url(p)},
        })

    # Construction-only crops for ranked candidates.
    for m_ in mats:
        if m_["path"] is None or not m_.get("best_bbox_2d"):
            continue
        content.append({
            "type": "text",
            "text": f"Construction-only candidate ROI {m_['rank']}: {m_['category']}",
        })
        content.append({
            "type": "image_url",
            "image_url": {"url": image_data_url(m_["path"], m_["best_bbox_2d"])},
        })

    candidate_meta = [
        {
            "rank": m_["rank"],
            "category": m_["category"],
            "visible_frames": m_["visible_frames"],
            "clean_frames": m_["clean_frames"],
            "best_frame_index": m_["best_frame_index"],
            "coarse_position": m_["position"],
        }
        for m_ in mats
    ]

    prompt = f"""
You are the DriveAnswer DECISION QUESTION-GENERATOR expert.

Family: QF_EVIDENCE_CONDITIONED_DECISION
Camera: {item.get('selected_camera')}
Candidate foreground agents:
{json.dumps(candidate_meta, ensure_ascii=False, indent=2)}

Create a grounded decision question for the five chronological frames.

Requirements:
1. The question must explicitly ask the ego vehicle to choose exactly one of:
   PROCEED, SLOW, STOP, or DEFER.
2. Mention the visually relevant road user(s)/object(s) needed to understand the
   developing scene. Scene-level decision cases are allowed.
3. Use precise NATURAL visual referring expressions so the benchmarked model can
   identify the relevant agents from raw frames.
4. Candidate ranks are PRIVATE construction handles only. NEVER write phrases such
   as "ranked first", "candidate 2", "ROI 3", or otherwise expose rank numbers in
   the final question.
5. Do NOT expose hidden IDs, ROI, boxes, world truth, or the eventual gold action.
6. Do NOT imply the correct action in the wording.
7. Inspect same-category distractors. Use stable visual qualifiers such as vehicle
   appearance, clothing, lane-side position, or ordinal-from-left/right only when
   visually defensible.
8. Static objects may be mentioned if decision-relevant.
9. Select at most 3 primary referents; avoid listing every object in the scene.
   The final question must mention ONLY those selected primary referents plus the
   ego vehicle. Do not introduce additional road users that are not in "referents".
10. Each selected candidate rank must map to one natural-language referent in the
    "referents" field, but those ranks must not appear in the question itself.
11. If no visually defensible relevant referent can be identified, return
    NEEDS_HUMAN_REVIEW.
12. The final question MUST explicitly present all four choices:
    PROCEED, SLOW, STOP, and DEFER.

Return JSON only:
{{
  "status": "ACCEPT|NEEDS_HUMAN_REVIEW",
  "refined_question": "...",
  "selected_candidate_ranks": [1],
  "referents": [
    {{"rank": 1, "description": "..."}}
  ],
  "reason": "..."
}}
""".strip()

    return [
        {"role": "system", "content": "Generate precise grounded autonomous-driving decision questions."},
        {"role": "user", "content": [{"type": "text", "text": prompt}] + content},
    ]



def _decision_final_referent_count(gen: dict) -> int:
    """
    Construction-level count of primary referents actually selected by generator.
    Use the referent descriptions, not only selected ranks, because a generator
    can accidentally mention extra objects in the final wording.
    """
    refs = gen.get("referents")
    if isinstance(refs, list):
        refs = [r for r in refs if isinstance(r, dict) and norm(r.get("description"))]
        if refs:
            return len(refs)
    ranks = gen.get("selected_candidate_ranks")
    if isinstance(ranks, list):
        return len(ranks)
    return 0


def _question_mentions_excess_primary_entities(question: str, allowed_refs: list[dict]) -> bool:
    """
    Conservative lexical check. We do not try to fully parse noun phrases; we
    only flag the obvious failure mode where the generated question enumerates
    more road-user/object phrases than the construction referent list permits.
    """
    q = question.lower()
    object_terms = [
        "pedestrian", "person", "motorcycle", "bicycle", "cyclist",
        "bus", "truck", "van", "suv", "sedan", "car", "vehicle"
    ]
    mentions = sum(len(re.findall(rf"\\b{re.escape(t)}\\b", q)) for t in object_terms)
    allowed = len(allowed_refs) if isinstance(allowed_refs, list) else 0
    if allowed <= 0:
        return mentions > 0
    return mentions > allowed + 1  # +1 permits "ego vehicle"


def decision_verifier_messages(item, mats, gen, root, nuscenes_root):
    content = []

    for fr in item.get("frames", []):
        fn = fr.get("filename")
        p = resolve_image(fn, root, nuscenes_root)
        if p is None:
            continue
        content.append({
            "type": "text",
            "text": f"Sequence frame {fr.get('display_index', fr.get('frame_index',0)+1)}",
        })
        content.append({
            "type": "image_url",
            "image_url": {"url": image_data_url(p)},
        })

    for m_ in mats:
        if m_["path"] is None or not m_.get("best_bbox_2d"):
            continue
        content.append({
            "type": "text",
            "text": f"Construction-only candidate ROI {m_['rank']}",
        })
        content.append({
            "type": "image_url",
            "image_url": {"url": image_data_url(m_["path"], m_["best_bbox_2d"])},
        })

    prompt = f"""
You are the DriveAnswer DECISION QUESTION VERIFIER.

Proposed question:
{gen.get('refined_question','')}

PRIVATE construction mapping:
selected candidate ranks = {json.dumps(gen.get('selected_candidate_ranks', []))}
referents = {json.dumps(gen.get('referents', []), ensure_ascii=False)}

Use the ranks ONLY to map each proposed referent back to its construction ROI.
Do NOT require ranks to appear in the question, and do NOT treat missing rank
language as a failure.

Verify:
- each selected referent maps to the intended construction ROI
- the selected referent(s) are actually present and visually identifiable
- the referent wording is unique among same-category distractors
- the chosen referents are plausible foreground scene elements for a driving
  decision across this sequence
- the final question contains NO construction-language leakage such as "ranked",
  "candidate", "ROI", "box", or hidden identifiers
- the question explicitly presents PROCEED/SLOW/STOP/DEFER as the allowed
  answer choices without implying which one is correct
- the question is answer-neutral and family-preserving
- the question is concise and clear

Do NOT assign the driving action here.

Return JSON only:
{{
  "decision": "ACCEPT|REVISE|REJECT",
  "referent_roi_mapping_valid": true,
  "referents_present": true,
  "unique": true,
  "distractor_aware": true,
  "decision_relevant": true,
  "construction_language_absent": true,
  "answer_choice_aligned": true,
  "non_leaking": true,
  "family_preserving": true,
  "clear": true,
  "suggested_question": "...",
  "reason": "..."
}}
""".strip()

    return [
        {"role": "system", "content": "Verify grounded autonomous-driving decision questions conservatively."},
        {"role": "user", "content": [{"type": "text", "text": prompt}] + content},
    ]


def run_temporal(
    rows, endpoint, gen_model, ver_model, root, nuscenes_root
):
    all_rows, accepted, review = [], [], []

    for i, item in enumerate(rows, 1):
        mats = temporal_target_material(item, root, nuscenes_root)

        if len(mats) < 2 or any(m_["path"] is None for m_ in mats):
            out = {
                "case_id": item["case_id"],
                "status": "NEEDS_HUMAN_REVIEW",
                "reason": "COMPARISON_IMAGES_OR_ROI_MISSING",
                "source_record": item,
            }
            all_rows.append(out)
            review.append(out)
            print(f"[temporal q] {i}/{len(rows)} REVIEW {item['case_id']} missing material")
            continue

        try:
            raw_g = api_chat(
                endpoint, gen_model,
                temporal_generator_messages(item, mats),
            )
            gen = parse_json(raw_g)

            if upper(gen.get("status")) != "ACCEPT" or not gen.get("refined_question"):
                out = {
                    "case_id": item["case_id"],
                    "status": "NEEDS_HUMAN_REVIEW",
                    "reason": "GENERATOR_UNCERTAIN",
                    "generator": gen,
                    "generator_raw": raw_g,
                    "source_record": item,
                }
                all_rows.append(out)
                review.append(out)
                print(f"[temporal q] {i}/{len(rows)} REVIEW {item['case_id']} generator")
                continue

            raw_v = api_chat(
                endpoint, ver_model,
                temporal_verifier_messages(item, mats, gen),
            )
            ver = parse_json(raw_v)

            checks = [
                bool(ver.get("unique")),
                bool(ver.get("visual")),
                bool(ver.get("temporally_consistent")),
                bool(ver.get("relation_specific")),
                bool(ver.get("answer_choice_aligned")),
                bool(ver.get("distractor_aware")),
                bool(ver.get("non_leaking")),
                bool(ver.get("family_preserving")),
                bool(ver.get("clear")),
            ]

            dec = upper(ver.get("decision"))

            candidate_q = norm(
                ver.get("suggested_question")
                if dec == "REVISE" and norm(ver.get("suggested_question"))
                else gen.get("refined_question")
            )
            qlow = candidate_q.lower()

            forbidden_action_terms = any(
                x in qlow for x in ["proceed", "slow", "stop", "defer"]
            )
            forbidden_directional_choice = (
                "left or right" in qlow or "left/right" in qlow
            )

            # If the semantic/verifier checks pass, normalize the final surface
            # form to the benchmark answer vocabulary rather than throwing away
            # a good grounded question solely because the generator omitted the
            # literal choice words.
            normalized_temporal_q = candidate_q.rstrip().rstrip("?").strip()

            if not forbidden_action_terms and not forbidden_directional_choice:
                # Convert common yes/no temporal formulations into a clean
                # benchmark-compatible CHANGED/UNCHANGED prompt.
                m = re.match(
                    r"^\s*(is|are|does|do|did|has|have|was|were|can|could|will|would)\s+(.+)$",
                    normalized_temporal_q,
                    flags=re.IGNORECASE,
                )
                if m:
                    body = m.group(2).strip()

                    # Remove a trailing "change/changed between ..." construction
                    # so we do not produce ungrammatical doubled wording.
                    body = re.sub(
                        r"\s+(change|changed)\s+between\s+",
                        " between ",
                        body,
                        flags=re.IGNORECASE,
                    )

                    normalized_temporal_q = (
                        f"Is the described spatial relation CHANGED or UNCHANGED "
                        f"across the selected frames? {body}."
                    )
                elif "changed" not in qlow or "unchanged" not in qlow:
                    normalized_temporal_q = (
                        f"{normalized_temporal_q}. "
                        f"Is this relation CHANGED or UNCHANGED?"
                    )

            final_qlow = normalized_temporal_q.lower()
            temporal_format_ok = (
                "changed" in final_qlow
                and "unchanged" in final_qlow
                and not any(x in final_qlow for x in ["proceed", "slow", "stop", "defer"])
                and "left or right" not in final_qlow
                and "left/right" not in final_qlow
            )

            if dec == "ACCEPT" and all(checks) and temporal_format_ok:
                q = normalized_temporal_q
                status = "ACCEPTED"
            elif (
                dec == "REVISE"
                and all(checks)
                and normalized_temporal_q
                and temporal_format_ok
            ):
                q = normalized_temporal_q
                status = "ACCEPTED_AFTER_VERIFIER_REVISION"
            else:
                q = ""
                status = "NEEDS_HUMAN_REVIEW"

            if temporal_format_ok:
                ver["temporal_answer_format_guard"] = "PASSED"
                ver["temporal_answer_format_normalized"] = (
                    normalized_temporal_q != candidate_q
                )
            else:
                ver["temporal_answer_format_guard"] = "FAILED"
                ver["reason"] = (
                    norm(ver.get("reason"))
                    + " Deterministic guard: temporal-relation question could not "
                      "be normalized safely to CHANGED/UNCHANGED answer choices."
                ).strip()

            out = {
                "case_id": item["case_id"],
                "question_family": "QF_TEMPORAL_RELATION_CHANGE",
                "original_question": item.get("question"),
                "refined_question": q,
                "status": status,
                "generator": gen,
                "verifier": ver,
                "comparison_frames": item.get("comparison_frames"),
                "reference_answer": item.get("reference_answer"),
                "reference_answer_exposed_to_construction_models": False,
                "source_record": item,
            }

            all_rows.append(out)
            if status.startswith("ACCEPTED"):
                accepted.append(out)
                print(f"[temporal q] {i}/{len(rows)} ACCEPT {item['case_id']}\n  {q}")
            else:
                review.append(out)
                print(f"[temporal q] {i}/{len(rows)} REVIEW {item['case_id']} {ver.get('reason','')}")

        except Exception as exc:
            out = {
                "case_id": item["case_id"],
                "status": "NEEDS_HUMAN_REVIEW",
                "reason": f"EXPERT_ERROR: {exc!r}",
                "source_record": item,
            }
            all_rows.append(out)
            review.append(out)
            print(f"[temporal q] ERROR {item['case_id']}: {exc}")

    return all_rows, accepted, review


def run_decision(
    rows, endpoint, gen_model, ver_model, root, nuscenes_root
):
    all_rows, accepted, review = [], [], []

    for i, item in enumerate(rows, 1):
        mats = decision_material(item, root, nuscenes_root)

        if not mats:
            out = {
                "case_id": item["case_id"],
                "status": "NEEDS_HUMAN_REVIEW",
                "reason": "NO_DECISION_RELEVANT_AGENT_CANDIDATES",
                "source_record": item,
            }
            all_rows.append(out)
            review.append(out)
            print(f"[decision q] {i}/{len(rows)} REVIEW {item['case_id']} no agents")
            continue

        try:
            raw_g = api_chat(
                endpoint, gen_model,
                decision_generator_messages(item, mats, root, nuscenes_root),
            )
            gen = parse_json(raw_g)

            if upper(gen.get("status")) != "ACCEPT" or not gen.get("refined_question"):
                out = {
                    "case_id": item["case_id"],
                    "status": "NEEDS_HUMAN_REVIEW",
                    "reason": "GENERATOR_UNCERTAIN",
                    "generator": gen,
                    "generator_raw": raw_g,
                    "source_record": item,
                }
                all_rows.append(out)
                review.append(out)
                print(f"[decision q] {i}/{len(rows)} REVIEW {item['case_id']} generator")
                continue

            raw_v = api_chat(
                endpoint, ver_model,
                decision_verifier_messages(item, mats, gen, root, nuscenes_root),
            )
            ver = parse_json(raw_v)

            checks = [
                bool(ver.get("referent_roi_mapping_valid")),
                bool(ver.get("referents_present")),
                bool(ver.get("unique")),
                bool(ver.get("distractor_aware")),
                bool(ver.get("decision_relevant")),
                bool(ver.get("construction_language_absent")),
                bool(ver.get("answer_choice_aligned")),
                bool(ver.get("non_leaking")),
                bool(ver.get("family_preserving")),
                bool(ver.get("clear")),
            ]

            dec = upper(ver.get("decision"))
            proposed_q = norm(
                ver.get("suggested_question")
                if norm(ver.get("suggested_question"))
                else gen.get("refined_question")
            )

            construction_leak_patterns = [
                r"\branked\b",
                r"\brank\s*\d+\b",
                r"\bcandidate\s*\d+\b",
                r"\broi\b",
                r"\bbounding box\b",
                r"\btrack token\b",
                r"\binstance token\b",
            ]
            construction_language_absent = not any(
                re.search(p, proposed_q.lower())
                for p in construction_leak_patterns
            )

            required_choices = ["proceed", "slow", "stop", "defer"]
            normalized_q = re.sub(r"[^a-z]+", " ", proposed_q.lower())
            q_tokens = set(normalized_q.split())
            decision_choices_present = all(
                choice in q_tokens for choice in required_choices
            )

            selected_ranks = gen.get("selected_candidate_ranks", [])
            referents = gen.get("referents", [])
            primary_referent_count = _decision_final_referent_count(gen)
            referent_count_ok = (
                1 <= primary_referent_count <= 3
                and not _question_mentions_excess_primary_entities(
                    proposed_q,
                    referents if isinstance(referents, list) else [],
                )
            )

            if (
                dec == "ACCEPT"
                and all(checks)
                and construction_language_absent
                and decision_choices_present
                and referent_count_ok
            ):
                q = proposed_q
                status = "ACCEPTED"
            elif (
                dec == "REVISE"
                and all(checks)
                and norm(ver.get("suggested_question"))
                and construction_language_absent
                and decision_choices_present
                and referent_count_ok
            ):
                q = proposed_q
                status = "ACCEPTED_AFTER_VERIFIER_REVISION"
            else:
                q = ""
                status = "NEEDS_HUMAN_REVIEW"

            if not construction_language_absent:
                ver["construction_language_guard"] = "FAILED"
                ver["reason"] = (
                    norm(ver.get("reason"))
                    + " Deterministic guard: construction-only rank/candidate/ROI "
                      "language appears in the proposed benchmark question."
                ).strip()
            else:
                ver["construction_language_guard"] = "PASSED"

            if not decision_choices_present:
                ver["answer_choice_guard"] = "FAILED"
                ver["reason"] = (
                    norm(ver.get("reason"))
                    + " Deterministic guard: final decision question does not "
                      "explicitly present PROCEED, SLOW, STOP, and DEFER."
                ).strip()
            else:
                ver["answer_choice_guard"] = "PASSED"


            if not referent_count_ok:
                ver["referent_count_guard"] = "FAILED"
                ver["reason"] = (
                    norm(ver.get("reason"))
                    + " Deterministic guard: decision question selected more than "
                      "3 primary referents or no valid referent set."
                ).strip()
            else:
                ver["referent_count_guard"] = "PASSED"

            out = {
                "case_id": item["case_id"],
                "question_family": "QF_EVIDENCE_CONDITIONED_DECISION",
                "original_question": item.get("question"),
                "refined_question": q,
                "status": status,
                "selected_candidate_ranks": gen.get("selected_candidate_ranks", []),
                "referents": gen.get("referents", []),
                "generator": gen,
                "verifier": ver,
                "reference_answer": item.get("reference_answer", "UNRESOLVED"),
                "reference_answer_exposed_to_construction_models": False,
                "source_record": item,
            }

            all_rows.append(out)
            if status.startswith("ACCEPTED"):
                accepted.append(out)
                print(f"[decision q] {i}/{len(rows)} ACCEPT {item['case_id']}\n  {q}")
            else:
                review.append(out)
                print(f"[decision q] {i}/{len(rows)} REVIEW {item['case_id']} {ver.get('reason','')}")

        except Exception as exc:
            out = {
                "case_id": item["case_id"],
                "status": "NEEDS_HUMAN_REVIEW",
                "reason": f"EXPERT_ERROR: {exc!r}",
                "source_record": item,
            }
            all_rows.append(out)
            review.append(out)
            print(f"[decision q] ERROR {item['case_id']}: {exc}")

    return all_rows, accepted, review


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
        "--generation-dir",
        type=Path,
        default=None,
    )
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--generator-model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--verifier-model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--inspect-scene-count", type=int, default=32)
    ap.add_argument("--temporal-limit", type=int, default=0)
    ap.add_argument("--decision-limit", type=int, default=0)

    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    nuscenes_root = args.nuscenes_root.expanduser().resolve()
    gen_dir = (
        args.generation_dir.expanduser().resolve()
        if args.generation_dir
        else root / "driveanswer_mini_generation_v45b"
    )

    temporal = read_jsonl(gen_dir / "temporal_relation_generated.jsonl")
    decisions = read_jsonl(gen_dir / "decision_sequence_generated_unique.jsonl")

    inspection = inspect_scene_decisions(
        decisions,
        args.inspect_scene_count,
    )

    if args.temporal_limit:
        temporal = temporal[:args.temporal_limit]
    if args.decision_limit:
        decisions = decisions[:args.decision_limit]

    out = root / "driveanswer_stage47f_grounded_questions"
    out.mkdir(parents=True, exist_ok=True)

    write_jsonl(out / "scene_decision_inspection.jsonl", inspection)

    t_all, t_acc, t_rev = run_temporal(
        temporal,
        args.endpoint,
        args.generator_model,
        args.verifier_model,
        root,
        nuscenes_root,
    )

    d_all, d_acc, d_rev = run_decision(
        decisions,
        args.endpoint,
        args.generator_model,
        args.verifier_model,
        root,
        nuscenes_root,
    )

    write_jsonl(out / "temporal_relation_refined.jsonl", t_all)
    write_jsonl(out / "temporal_relation_accepted.jsonl", t_acc)
    write_jsonl(out / "temporal_relation_needs_review.jsonl", t_rev)

    write_jsonl(out / "decision_refined.jsonl", d_all)
    write_jsonl(out / "decision_accepted.jsonl", d_acc)
    write_jsonl(out / "decision_needs_review.jsonl", d_rev)

    summary = {
        "scene_decision_inspection": {
            "scene_level_cases_inspected": len(inspection),
            "status_counts": dict(
                Counter(x["inspection_status"] for x in inspection)
            ),
            "with_at_least_one_usable_agent": sum(
                x["usable_agent_count"] > 0 for x in inspection
            ),
        },
        "temporal_relation": {
            "input_cases": len(temporal),
            "accepted": len(t_acc),
            "needs_review": len(t_rev),
            "status_counts": dict(Counter(x["status"] for x in t_all)),
        },
        "decision": {
            "input_cases": len(decisions),
            "accepted_questions": len(d_acc),
            "needs_review": len(d_rev),
            "status_counts": dict(Counter(x["status"] for x in d_all)),
            "decision_labels_resolved_here": 0,
        },
        "construction_models": {
            "generator": args.generator_model,
            "verifier": args.verifier_model,
        },
        "policy": {
            "gold_answer_exposed_to_generator": False,
            "gold_answer_exposed_to_verifier": False,
            "construction_roi_visible_to_experts": True,
            "benchmark_model_roi_overlay": False,
            "scene_level_decisions_allowed": True,
            "decision_question_max_primary_referents": 3,
        },
    }

    (out / "stage47_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n=== STAGE 47 SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\nWrote:", out)


if __name__ == "__main__":
    main()
