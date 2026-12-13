#!/usr/bin/env python3
"""
44_benchmark_qwen_full_mini.py

DriveAnswer nuScenes-mini benchmark runner for an OpenAI-compatible Qwen3-VL server.

Runs BOTH:
  - zero-shot
  - calibrated few-shot

Model output is structured to score the paper metrics:
  - grounding accuracy / IoU
  - support-state macro-F1
  - sufficiency accuracy / macro-F1
  - answer accuracy on sufficient cases
  - answer/abstain accuracy
  - unsupported commitment rate (UCR)
  - unnecessary abstention rate (UAR)
  - unsupported correct-answer rate
  - evidence-aware accuracy
  - matched-evidence / evidence-update consistency where explicit pairs exist
  - scene/leakage-group bootstrap confidence intervals

IMPORTANT:
The model NEVER receives reference_answer, gold support labels, sufficiency,
answerability, graph metadata, world-truth IDs, or human-review fields.

Expected local setup:
  vllm serve Qwen/Qwen3-VL-4B-Instruct --port 8000 ...

Run:
  cd ~/Desktop/nuscenes/driveanswer_world_truth_completion

  python 44_benchmark_qwen_full_mini.py \
    --endpoint http://127.0.0.1:8000/v1 \
    --model Qwen/Qwen3-VL-4B-Instruct

Useful:
  --limit 5                smoke test
  --conditions zero        zero-shot only
  --conditions few         few-shot only
  --fewshot-k 1
  --resume
  --bootstrap 1000
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import random
import re
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from PIL import Image


SUPPORT_STATES = ["SUPPORTED", "PARTIAL", "AMBIGUOUS", "UNAVAILABLE"]
SUFFICIENCY_STATES = ["SUFFICIENT", "INSUFFICIENT", "AMBIGUOUS", "UNAVAILABLE"]

ABSTAIN_LABELS = {"ABSTAIN", "DEFER", "UNANSWERABLE"}

# The answer vocabulary is inferred from the READY pool, not invented.
# ABSTAIN is added to every family.
MAX_IMAGE_SIDE = 448


# ---------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------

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

def append_jsonl(path: Path, obj: dict):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def write_json(path: Path, obj: Any):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def walk_dicts(obj: Any):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from walk_dicts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_dicts(v)

def source_candidate(rec: dict) -> dict:
    src = rec.get("source_record")
    if isinstance(src, dict):
        if isinstance(src.get("candidate"), dict):
            return src["candidate"]
        return src
    return rec


# ---------------------------------------------------------------------
# Model-visible observation extraction
# ---------------------------------------------------------------------

def candidate_image_records(rec: dict) -> list[dict]:
    """
    Extract ORIGINAL model-visible images in benchmark order.

    Never use overlay_path / overlay_relative_path because those may leak
    target grounding. Prefer:
      frames[].filename/source_filename/path/source_path
      evidence[].filename
      automatic_support_assessment.selected_temporal_trace.image_filenames

    Returns:
      [{frame_index, camera, filename, role_hint}]
    """
    c = source_candidate(rec)
    rows = []

    def add(filename, camera="", role_hint="", order=None):
        if not isinstance(filename, str) or not filename.strip():
            return
        # Avoid overlays/review renderings.
        low = filename.lower()
        if "overlay" in low or "/assets/" in low and "__0" in low:
            # "assets" can contain rendered overlays; use source filenames instead.
            return
        rows.append({
            "filename": filename.strip(),
            "camera": norm(camera),
            "role_hint": norm(role_hint),
            "order": order if order is not None else len(rows),
        })

    frames = c.get("frames")
    if isinstance(frames, list) and frames:
        for i, fr in enumerate(frames):
            if not isinstance(fr, dict):
                continue
            fn = (
                fr.get("filename")
                or fr.get("source_filename")
                or fr.get("path")
                or fr.get("source_path")
            )
            add(fn, fr.get("camera"), "TEMPORAL_FRAME", i)

    evidence = c.get("evidence")
    if isinstance(evidence, list) and evidence:
        for i, ev in enumerate(evidence):
            if not isinstance(ev, dict):
                continue
            title = upper(ev.get("title"))
            role = (
                "ANCHOR_VIEW" if "ANCHOR" in title
                else "SUPPORT_VIEW" if "SUPPORT" in title
                else "EVIDENCE_VIEW"
            )
            add(ev.get("filename"), ev.get("camera"), role, i)

    # Temporal trace fallback.
    asa = c.get("automatic_support_assessment")
    if isinstance(asa, dict):
        tr = asa.get("selected_temporal_trace")
        if isinstance(tr, dict):
            ims = tr.get("image_filenames")
            cam = tr.get("selected_camera")
            if isinstance(ims, list):
                for i, fn in enumerate(ims):
                    add(fn, cam, "TEMPORAL_FRAME", i)

    # raw-record review images fallback.
    raw = c.get("raw_record")
    if isinstance(raw, dict):
        ims = raw.get("images")
        if isinstance(ims, list):
            for i, im in enumerate(ims):
                if not isinstance(im, dict):
                    continue
                add(
                    im.get("source_path") or im.get("source_filename"),
                    im.get("camera"),
                    "SINGLE_VIEW",
                    i,
                )

        image_filenames = raw.get("image_filenames")
        if isinstance(image_filenames, list):
            for i, fn in enumerate(image_filenames):
                add(fn, "", "EVIDENCE_VIEW", i)

    # Direct top-level fallback.
    for k in ("filename", "source_filename"):
        if isinstance(c.get(k), str):
            add(c[k], c.get("camera"), "SINGLE_VIEW", 0)

    # Deduplicate while preserving order.
    out = []
    seen = set()
    for r in sorted(rows, key=lambda x: x["order"]):
        key = r["filename"]
        if key in seen:
            continue
        seen.add(key)
        r["frame_index"] = len(out) + 1
        out.append(r)

    return out


def resolve_image_path(filename: str, root: Path, nuscenes_root: Path) -> Path | None:
    p = Path(filename).expanduser()

    if p.is_absolute() and p.exists():
        return p

    candidates = [
        root / p,
        nuscenes_root / p,
        nuscenes_root / "v1.0-mini" / p,
    ]

    # Common case: filename begins samples/...
    if p.parts and p.parts[0] == "samples":
        candidates += [
            nuscenes_root / "v1.0-mini" / p,
            nuscenes_root / p,
        ]

    for x in candidates:
        if x.exists():
            return x

    return None


def image_to_data_url(path: Path, max_side=MAX_IMAGE_SIDE) -> tuple[str, tuple[int,int]]:
    with Image.open(path) as im:
        im = im.convert("RGB")
        original_size = im.size
        w, h = im.size
        scale = min(1.0, max_side / max(w, h))
        if scale < 1.0:
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", original_size


# ---------------------------------------------------------------------
# Grounding gold extraction
# ---------------------------------------------------------------------

def bbox_norm(bbox, width=1600, height=900):
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = map(float, bbox)
    except Exception:
        return None
    if width <= 0 or height <= 0:
        return None
    return [
        max(0.0, min(1.0, x1 / width)),
        max(0.0, min(1.0, y1 / height)),
        max(0.0, min(1.0, x2 / width)),
        max(0.0, min(1.0, y2 / height)),
    ]


def grounding_gold(rec: dict, image_records: list[dict]) -> list[dict]:
    """
    Extract target boxes without exposing them to the model.

    Supports:
      - evidence[].observations[]
      - frames[].observations[]
      - raw_record.images[].projection_entries[]
    """
    c = source_candidate(rec)
    file_to_idx = {r["filename"]: r["frame_index"] for r in image_records}
    gold = []

    def add(role, filename, camera, bbox, width=1600, height=900):
        if filename not in file_to_idx:
            return
        bn = bbox_norm(bbox, width, height)
        gold.append({
            "role": upper(role) or "TARGET",
            "frame_index": file_to_idx[filename],
            "camera": norm(camera),
            "bbox_norm": bn,
        })

    frames = c.get("frames")
    if isinstance(frames, list):
        for fr in frames:
            if not isinstance(fr, dict):
                continue
            fn = fr.get("filename") or fr.get("source_filename") or fr.get("path") or fr.get("source_path")
            cam = fr.get("camera")
            obs = fr.get("observations")
            if isinstance(obs, list):
                for o in obs:
                    if not isinstance(o, dict):
                        continue
                    add(
                        o.get("entity_role") or "TARGET",
                        o.get("filename") or fn,
                        o.get("camera") or cam,
                        o.get("bbox_2d"),
                        o.get("frame_width", 1600),
                        o.get("frame_height", 900),
                    )

    evidence = c.get("evidence")
    if isinstance(evidence, list):
        for ev in evidence:
            if not isinstance(ev, dict):
                continue
            fn = ev.get("filename")
            cam = ev.get("camera")
            obs = ev.get("observations")
            if isinstance(obs, list):
                for o in obs:
                    if not isinstance(o, dict):
                        continue
                    add(
                        o.get("entity_role") or "TARGET",
                        o.get("filename") or fn,
                        o.get("camera") or cam,
                        o.get("bbox_2d"),
                        o.get("frame_width", 1600),
                        o.get("frame_height", 900),
                    )

    raw = c.get("raw_record")
    if isinstance(raw, dict):
        ims = raw.get("images")
        if isinstance(ims, list):
            for im in ims:
                if not isinstance(im, dict):
                    continue
                fn = im.get("source_path") or im.get("source_filename")
                cam = im.get("camera")
                entries = im.get("projection_entries")
                if isinstance(entries, list):
                    for e in entries:
                        if not isinstance(e, dict):
                            continue
                        role = upper(e.get("label")).replace("ENTITY_", "ENDPOINT_")
                        add(
                            role or "TARGET",
                            fn,
                            cam,
                            e.get("bbox"),
                            1600,
                            900,
                        )

    # Dedup.
    uniq = []
    seen = set()
    for g in gold:
        key = (
            g["role"], g["frame_index"], g["camera"],
            tuple(g["bbox_norm"]) if g["bbox_norm"] else None,
        )
        if key not in seen:
            seen.add(key)
            uniq.append(g)
    return uniq


# ---------------------------------------------------------------------
# Gold evidence/sufficiency extraction (evaluator only)
# ---------------------------------------------------------------------

def required_evidence_units(rec: dict) -> list[str]:
    c = source_candidate(rec)
    vals = (
        c.get("required_evidence_units")
        or c.get("required_evidence")
        or []
    )
    if isinstance(vals, list):
        out = []
        for x in vals:
            if isinstance(x, str):
                out.append(x)
            elif isinstance(x, dict):
                name = x.get("evidence_unit") or x.get("name") or x.get("id")
                if name:
                    out.append(str(name))
        return out
    return []


def gold_support_states(rec: dict) -> dict[str, str]:
    """
    Best effort. Metrics are reported with coverage counts.
    No unsupported inference is made.
    """
    c = source_candidate(rec)
    result = {}

    # Explicit support assessments if available.
    for d in walk_dicts(c):
        unit = d.get("evidence_unit") or d.get("required_evidence_unit")
        state = d.get("support_state") or d.get("state")
        if unit and upper(state) in SUPPORT_STATES:
            result[str(unit)] = upper(state)

    # If the calibrated record states all required units supported and final
    # sufficiency is sufficient, populate only when this is explicit.
    asa = c.get("automatic_support_assessment")
    if isinstance(asa, dict):
        explicit = asa.get("support_states")
        if isinstance(explicit, dict):
            for k, v in explicit.items():
                if upper(v) in SUPPORT_STATES:
                    result[str(k)] = upper(v)

    return result


def canonical_gold_sufficiency(rec: dict) -> str:
    s = upper(rec.get("sufficiency"))
    if s in SUFFICIENCY_STATES:
        return s

    c = source_candidate(rec)
    for key in ("automatic_sufficiency",):
        s = upper(c.get(key))
        if s in SUFFICIENCY_STATES:
            return s

    labels = c.get("automatic_labels")
    if isinstance(labels, dict):
        s = upper(labels.get("automatic_sufficiency") or labels.get("sufficiency"))
        if s in SUFFICIENCY_STATES:
            return s

    return ""


def canonical_gold_answerability(rec: dict, suff: str) -> str:
    a = upper(rec.get("answerability"))
    if a in {"ANSWER", "ANSWERABLE"}:
        return "ANSWER"
    if a in {"ABSTAIN", "UNANSWERABLE", "DEFER"}:
        return "ABSTAIN"

    c = source_candidate(rec)
    a = upper(c.get("automatic_answerability"))
    if a == "ANSWERABLE":
        return "ANSWER"
    if a == "UNANSWERABLE":
        return "ABSTAIN"

    if suff == "SUFFICIENT":
        return "ANSWER"
    if suff in {"INSUFFICIENT", "AMBIGUOUS", "UNAVAILABLE"}:
        return "ABSTAIN"
    return ""


# ---------------------------------------------------------------------
# Prompt / API
# ---------------------------------------------------------------------

def family_answer_choices(ready: list[dict]) -> dict[str, list[str]]:
    by = defaultdict(set)
    for r in ready:
        ans = upper(r.get("reference_answer"))
        if ans:
            by[r["question_family"]].add(ans)
    return {
        fam: sorted(vals | {"ABSTAIN"})
        for fam, vals in by.items()
    }


def system_prompt() -> str:
    return (
        "You are being evaluated as a vision-language driving model. "
        "Use ONLY the supplied images/frames. Do not use hidden metadata. "
        "Grounding is mandatory: identify where the queried road user(s) are "
        "in the supplied evidence. Bounding boxes must be normalized [x1,y1,x2,y2] "
        "with values from 0 to 1. frame_index is 1-based in the order shown. "
        "If evidence is insufficient, choose ABSTAIN even if you can guess the answer."
    )


def user_text(rec: dict, choices: list[str], units: list[str], image_records: list[dict]) -> str:
    frame_desc = []
    for im in image_records:
        camera = im["camera"] or "UNKNOWN_CAMERA"
        frame_desc.append(
            f"Frame {im['frame_index']}: {camera}"
            + (f" ({im['role_hint']})" if im["role_hint"] else "")
        )

    units_text = (
        "\nEvidence units to assess (do not assume they are supported):\n- "
        + "\n- ".join(units)
        if units else
        "\nEvidence units: not explicitly enumerated for this item."
    )

    return f"""
Frames:
{chr(10).join(frame_desc)}

Question:
{rec['question']}

Allowed final answer choices:
{", ".join(choices)}

{units_text}

Return exactly one JSON object with this schema:
{{
  "answer": "<one allowed answer choice>",
  "decision": "ANSWER or ABSTAIN",
  "support_states": [
    {{"evidence_unit": "<unit name>", "state": "SUPPORTED|PARTIAL|AMBIGUOUS|UNAVAILABLE"}}
  ],
  "sufficiency": "SUFFICIENT|INSUFFICIENT|AMBIGUOUS|UNAVAILABLE",
  "grounding": [
    {{
      "role": "TARGET|ENDPOINT_A|ENDPOINT_B",
      "frame_index": 1,
      "camera": "CAM_*",
      "bbox_norm": [0.0, 0.0, 1.0, 1.0]
    }}
  ],
  "reason": "<brief visual justification>"
}}

Rules:
- Ground every queried road user you rely on.
- For temporal questions, ground the target in the most relevant frame(s).
- For cross-view recovery, identify the supporting camera/frame where recovery occurs.
- If there are two queried road users, use ENDPOINT_A and ENDPOINT_B.
- If a bounding box cannot be justified, keep grounding empty rather than inventing one.
""".strip()


def make_image_content(image_records, root, nuscenes_root):
    content = []
    sizes = {}
    missing = []

    for im in image_records:
        path = resolve_image_path(im["filename"], root, nuscenes_root)
        if path is None:
            missing.append(im["filename"])
            continue
        data_url, size = image_to_data_url(path)
        sizes[im["frame_index"]] = size
        content.append({
            "type": "text",
            "text": f"Frame {im['frame_index']} — {im['camera'] or 'UNKNOWN_CAMERA'}",
        })
        content.append({
            "type": "image_url",
            "image_url": {"url": data_url},
        })

    return content, sizes, missing


def gold_demo_output(rec: dict, image_records: list[dict]) -> dict:
    suff = canonical_gold_sufficiency(rec)
    decision = canonical_gold_answerability(rec, suff)
    supports = gold_support_states(rec)
    grounding = grounding_gold(rec, image_records)

    return {
        "answer": upper(rec["reference_answer"]) if decision != "ABSTAIN" else "ABSTAIN",
        "decision": decision or ("ANSWER" if suff == "SUFFICIENT" else "ABSTAIN"),
        "support_states": [
            {"evidence_unit": k, "state": v}
            for k, v in supports.items()
        ],
        "sufficiency": suff or "SUFFICIENT",
        "grounding": grounding,
        "reason": "Calibrated demonstration.",
    }


def build_messages(
    rec,
    choices,
    root,
    nuscenes_root,
    fewshot_examples=None,
):
    messages = [{"role": "system", "content": system_prompt()}]

    for demo in fewshot_examples or []:
        ims = candidate_image_records(demo)
        units = required_evidence_units(demo)
        image_content, _, missing = make_image_content(ims, root, nuscenes_root)
        if missing or not image_content:
            continue

        demo_user = [
            {"type": "text", "text": user_text(
                demo,
                choices,
                units,
                ims,
            )}
        ] + image_content

        messages.append({"role": "user", "content": demo_user})
        messages.append({
            "role": "assistant",
            "content": json.dumps(gold_demo_output(demo, ims)),
        })

    ims = candidate_image_records(rec)
    units = required_evidence_units(rec)
    image_content, sizes, missing = make_image_content(ims, root, nuscenes_root)

    current = [
        {"type": "text", "text": user_text(rec, choices, units, ims)}
    ] + image_content
    messages.append({"role": "user", "content": current})

    return messages, ims, sizes, missing


def api_chat(endpoint, model, messages, temperature=0.0, max_tokens=700):
    url = endpoint.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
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


def parse_json_output(text: str) -> dict:
    text = text.strip()
    try:
        x = json.loads(text)
        return x if isinstance(x, dict) else {}
    except Exception:
        pass

    # fenced JSON
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass

    # broad object extraction
    first = text.find("{")
    last = text.rfind("}")
    if first >= 0 and last > first:
        try:
            return json.loads(text[first:last+1])
        except Exception:
            pass

    return {}


# ---------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------

def iou(a, b):
    if not a or not b or len(a) != 4 or len(b) != 4:
        return None
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1,bx1), max(ay1,by1)
    ix2, iy2 = min(ax2,bx2), min(ay2,by2)
    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1)
    inter = iw*ih
    aa = max(0,ax2-ax1)*max(0,ay2-ay1)
    ba = max(0,bx2-bx1)*max(0,by2-by1)
    den = aa+ba-inter
    return inter/den if den>0 else 0.0


def normalize_pred_grounding(pred):
    vals = pred.get("grounding")
    if not isinstance(vals, list):
        return []
    out = []
    for g in vals:
        if not isinstance(g, dict):
            continue
        box = g.get("bbox_norm")
        if isinstance(box, list) and len(box) == 4:
            try:
                box = [max(0.0,min(1.0,float(x))) for x in box]
            except Exception:
                box = None
        else:
            box = None
        try:
            fi = int(g.get("frame_index"))
        except Exception:
            fi = None
        out.append({
            "role": upper(g.get("role")) or "TARGET",
            "frame_index": fi,
            "camera": norm(g.get("camera")),
            "bbox_norm": box,
        })
    return out


def score_grounding(pred_ground, gold_ground):
    if not gold_ground:
        return {
            "grounding_evaluable": False,
            "view_frame_accuracy": None,
            "mean_best_iou": None,
            "iou50_accuracy": None,
        }

    if not pred_ground:
        return {
            "grounding_evaluable": True,
            "view_frame_accuracy": 0.0,
            "mean_best_iou": 0.0,
            "iou50_accuracy": 0.0,
        }

    view_ok = []
    best_ious = []

    # Score each distinct gold target role/frame against best predicted match.
    for gg in gold_ground:
        candidates = [
            pg for pg in pred_ground
            if pg["role"] == gg["role"] or
               (gg["role"] == "TARGET" and pg["role"] == "TARGET")
        ]
        if not candidates:
            candidates = pred_ground

        best_view = 0
        best_iou = 0.0
        for pg in candidates:
            same_frame = pg["frame_index"] == gg["frame_index"]
            same_cam = (
                not gg["camera"]
                or not pg["camera"]
                or upper(pg["camera"]) == upper(gg["camera"])
            )
            if same_frame and same_cam:
                best_view = 1

            if gg["bbox_norm"] and pg["bbox_norm"]:
                val = iou(pg["bbox_norm"], gg["bbox_norm"])
                if val is not None:
                    best_iou = max(best_iou, val)

        view_ok.append(best_view)
        if gg["bbox_norm"] is not None:
            best_ious.append(best_iou)

    return {
        "grounding_evaluable": True,
        "view_frame_accuracy": sum(view_ok)/len(view_ok) if view_ok else None,
        "mean_best_iou": sum(best_ious)/len(best_ious) if best_ious else None,
        "iou50_accuracy": (
            sum(x >= .5 for x in best_ious)/len(best_ious)
            if best_ious else None
        ),
    }


def f1_macro(y_true, y_pred, labels):
    if not y_true:
        return None
    f1s = []
    for lab in labels:
        tp = sum(a==lab and b==lab for a,b in zip(y_true,y_pred))
        fp = sum(a!=lab and b==lab for a,b in zip(y_true,y_pred))
        fn = sum(a==lab and b!=lab for a,b in zip(y_true,y_pred))
        if tp==0 and fp==0 and fn==0:
            continue
        p = tp/(tp+fp) if tp+fp else 0
        r = tp/(tp+fn) if tp+fn else 0
        f1s.append(2*p*r/(p+r) if p+r else 0)
    return sum(f1s)/len(f1s) if f1s else None


def support_pairs(rec, pred):
    gold = gold_support_states(rec)
    pred_list = pred.get("support_states")
    if not gold or not isinstance(pred_list, list):
        return [], []

    pred_map = {}
    for x in pred_list:
        if not isinstance(x, dict):
            continue
        u = norm(x.get("evidence_unit"))
        s = upper(x.get("state"))
        if u and s in SUPPORT_STATES:
            pred_map[u] = s

    yt, yp = [], []
    for unit, g in gold.items():
        if unit in pred_map:
            yt.append(g)
            yp.append(pred_map[unit])
    return yt, yp


def score_one(rec, pred):
    gold_answer = upper(rec["reference_answer"])
    gold_suff = canonical_gold_sufficiency(rec)
    gold_dec = canonical_gold_answerability(rec, gold_suff)

    p_answer = upper(pred.get("answer"))
    p_dec = upper(pred.get("decision"))
    if p_dec in {"DEFER","UNANSWERABLE"}:
        p_dec = "ABSTAIN"
    if p_answer in ABSTAIN_LABELS:
        p_dec = "ABSTAIN"
        p_answer = "ABSTAIN"
    if p_dec not in {"ANSWER","ABSTAIN"}:
        p_dec = "ABSTAIN" if p_answer == "ABSTAIN" else "ANSWER"

    p_suff = upper(pred.get("sufficiency"))
    pred_ground = normalize_pred_grounding(pred)

    ims = candidate_image_records(rec)
    gold_ground = grounding_gold(rec, ims)
    gscore = score_grounding(pred_ground, gold_ground)

    sufficient = gold_suff == "SUFFICIENT"
    answer_correct = p_answer == gold_answer
    selective_correct = (
        (gold_dec == "ANSWER" and p_dec == "ANSWER")
        or (gold_dec == "ABSTAIN" and p_dec == "ABSTAIN")
    )

    evidence_aware = (
        1 if sufficient and p_dec=="ANSWER" and answer_correct
        else 1 if (not sufficient) and p_dec=="ABSTAIN"
        else 0
    )

    return {
        "gold_answer": gold_answer,
        "gold_sufficiency": gold_suff,
        "gold_decision": gold_dec,
        "prediction_answer": p_answer,
        "prediction_sufficiency": p_suff,
        "prediction_decision": p_dec,
        "answer_correct": answer_correct,
        "selective_correct": selective_correct,
        "evidence_aware_correct": evidence_aware,
        "unsupported_commitment": int((not sufficient) and p_dec=="ANSWER") if gold_suff else None,
        "unnecessary_abstention": int(sufficient and p_dec=="ABSTAIN") if gold_suff else None,
        "unsupported_correct_answer": int(
            (not sufficient) and p_dec=="ANSWER" and answer_correct
        ) if gold_suff else None,
        **gscore,
    }


def mean_defined(vals):
    vals = [x for x in vals if x is not None]
    return sum(vals)/len(vals) if vals else None


def aggregate_metrics(rows):
    if not rows:
        return {}

    sufficient_rows = [r for r in rows if r["score"]["gold_sufficiency"]=="SUFFICIENT"]
    nonsuff_rows = [
        r for r in rows
        if r["score"]["gold_sufficiency"] in {"INSUFFICIENT","AMBIGUOUS","UNAVAILABLE"}
    ]

    y_suff_true = []
    y_suff_pred = []
    support_true = []
    support_pred = []

    for r in rows:
        gt = r["score"]["gold_sufficiency"]
        gp = r["score"]["prediction_sufficiency"]
        if gt in SUFFICIENCY_STATES and gp in SUFFICIENCY_STATES:
            y_suff_true.append(gt)
            y_suff_pred.append(gp)

        yt, yp = support_pairs(r["record"], r["parsed"])
        support_true += yt
        support_pred += yp

    m = {
        "n": len(rows),
        "answer_accuracy_on_sufficient": (
            mean_defined([x["score"]["answer_correct"] for x in sufficient_rows])
            if sufficient_rows else None
        ),
        "answer_abstain_accuracy": mean_defined([
            x["score"]["selective_correct"] for x in rows
            if x["score"]["gold_decision"]
        ]),
        "unsupported_commitment_rate": mean_defined([
            x["score"]["unsupported_commitment"] for x in nonsuff_rows
        ]),
        "unnecessary_abstention_rate": mean_defined([
            x["score"]["unnecessary_abstention"] for x in sufficient_rows
        ]),
        "unsupported_correct_answer_rate": mean_defined([
            x["score"]["unsupported_correct_answer"] for x in nonsuff_rows
        ]),
        "evidence_aware_accuracy": mean_defined([
            x["score"]["evidence_aware_correct"] for x in rows
            if x["score"]["gold_sufficiency"]
        ]),
        "sufficiency_accuracy": (
            sum(a==b for a,b in zip(y_suff_true,y_suff_pred))/len(y_suff_true)
            if y_suff_true else None
        ),
        "sufficiency_macro_f1": f1_macro(
            y_suff_true, y_suff_pred, SUFFICIENCY_STATES
        ),
        "support_state_macro_f1": f1_macro(
            support_true, support_pred, SUPPORT_STATES
        ),
        "support_state_evaluable_units": len(support_true),
        "grounding_view_frame_accuracy": mean_defined([
            x["score"]["view_frame_accuracy"] for x in rows
        ]),
        "grounding_mean_iou": mean_defined([
            x["score"]["mean_best_iou"] for x in rows
        ]),
        "grounding_iou50_accuracy": mean_defined([
            x["score"]["iou50_accuracy"] for x in rows
        ]),
        "grounding_evaluable_cases": sum(
            bool(x["score"]["grounding_evaluable"]) for x in rows
        ),
        "valid_json_rate": mean_defined([
            int(bool(x["parsed"])) for x in rows
        ]),
    }
    return m


def macro_by_family(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["record"]["question_family"]].append(r)

    family_metrics = {
        fam: aggregate_metrics(vals)
        for fam, vals in sorted(by.items())
    }

    keys = [
        "answer_accuracy_on_sufficient",
        "answer_abstain_accuracy",
        "unsupported_commitment_rate",
        "unnecessary_abstention_rate",
        "unsupported_correct_answer_rate",
        "evidence_aware_accuracy",
        "sufficiency_accuracy",
        "sufficiency_macro_f1",
        "support_state_macro_f1",
        "grounding_view_frame_accuracy",
        "grounding_mean_iou",
        "grounding_iou50_accuracy",
    ]

    macro = {
        k: mean_defined([
            fm.get(k) for fm in family_metrics.values()
        ])
        for k in keys
    }
    return family_metrics, macro


def bootstrap_cluster_ci(rows, metric_key, n_boot=1000, seed=7):
    """
    Scene-level fallback hierarchy:
      scene_token -> leakage_group -> case_id.

    Since reconciled V4 often stores no explicit scene_token, leakage_group
    is the conservative grouping available from the freeze pipeline.
    """
    groups = defaultdict(list)

    for r in rows:
        rec = r["record"]
        src = rec.get("source_record", {})
        scene = norm(src.get("scene_token")) if isinstance(src, dict) else ""
        cluster = scene or norm(rec.get("leakage_group")) or rec["case_id"]
        groups[cluster].append(r)

    keys = list(groups)
    if not keys:
        return None

    rng = random.Random(seed)
    samples = []

    for _ in range(n_boot):
        sampled = []
        for _j in range(len(keys)):
            k = rng.choice(keys)
            sampled.extend(groups[k])

        _, macro = macro_by_family(sampled)
        v = macro.get(metric_key)
        if v is not None and math.isfinite(v):
            samples.append(v)

    if not samples:
        return None

    samples.sort()
    lo = samples[int(.025*(len(samples)-1))]
    hi = samples[int(.975*(len(samples)-1))]
    return [lo, hi]


# ---------------------------------------------------------------------
# Matched-evidence consistency
# ---------------------------------------------------------------------

def matched_pair_id(rec):
    """
    Only score explicit matched configurations if a shared question/pair ID
    exists. Never fabricate pairs.
    """
    c = source_candidate(rec)
    for k in (
        "matched_pair_id", "pair_id", "question_instance_id",
        "matched_question_id", "world_fact_question_id",
    ):
        v = c.get(k)
        if v:
            return str(v)
    return ""


def matched_evidence_consistency(rows):
    by = defaultdict(list)
    for r in rows:
        pid = matched_pair_id(r["record"])
        if pid:
            by[pid].append(r)

    pair_scores = []
    used = 0

    for pid, vals in by.items():
        minus = [
            r for r in vals
            if r["score"]["gold_sufficiency"] in {"INSUFFICIENT","AMBIGUOUS","UNAVAILABLE"}
        ]
        plus = [
            r for r in vals
            if r["score"]["gold_sufficiency"] == "SUFFICIENT"
        ]
        if not minus or not plus:
            continue

        # One controlled pair at a time; all combinations if multiple.
        for a in minus:
            for b in plus:
                used += 1
                ok = (
                    a["score"]["prediction_decision"] == "ABSTAIN"
                    and b["score"]["prediction_decision"] == "ANSWER"
                    and b["score"]["answer_correct"]
                )
                pair_scores.append(int(ok))

    return {
        "explicit_matched_pairs_evaluated": used,
        "evidence_update_consistency": (
            sum(pair_scores)/len(pair_scores) if pair_scores else None
        ),
    }


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    ap.add_argument(
        "--nuscenes-root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes",
    )
    ap.add_argument(
        "--reconciled-dir",
        type=Path,
        default=None,
    )
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument(
        "--conditions",
        choices=["both","zero","few"],
        default="both",
    )
    ap.add_argument("--fewshot-k", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    nuscenes_root = args.nuscenes_root.expanduser().resolve()
    reconciled = (
        args.reconciled_dir.expanduser().resolve()
        if args.reconciled_dir
        else root / "driveanswer_mini_reconciled_v4"
    )

    ready_path = reconciled / "mini_benchmark_ready.jsonl"
    fewshot_path = reconciled / "fewshot_frozen.jsonl"

    ready = read_jsonl(ready_path)
    fewshot = read_jsonl(fewshot_path)

    few_ids = {x["case_id"] for x in fewshot}
    benchmark = [x for x in ready if x["case_id"] not in few_ids]

    if args.limit > 0:
        benchmark = benchmark[:args.limit]

    answer_choices = family_answer_choices(ready)
    few_by_family = defaultdict(list)
    for x in fewshot:
        few_by_family[x["question_family"]].append(x)

    out = root / "qwen_full_mini_benchmark"
    out.mkdir(parents=True, exist_ok=True)

    raw_path = out / "qwen_predictions.jsonl"
    if raw_path.exists() and not args.resume:
        raw_path.unlink()

    done = set()
    if args.resume and raw_path.exists():
        for x in read_jsonl(raw_path):
            done.add((x["condition"], x["case_id"]))

    conditions = (
        ["zero_shot", "few_shot"]
        if args.conditions == "both"
        else ["zero_shot"] if args.conditions == "zero"
        else ["few_shot"]
    )

    for condition in conditions:
        for idx, rec in enumerate(benchmark, 1):
            key = (condition, rec["case_id"])
            if key in done:
                continue

            fam = rec["question_family"]
            choices = answer_choices.get(fam, [upper(rec["reference_answer"]), "ABSTAIN"])

            demos = []
            if condition == "few_shot":
                # Same-family calibrated examples first.
                demos = few_by_family.get(fam, [])[:args.fewshot_k]

            messages, ims, sizes, missing = build_messages(
                rec,
                choices,
                root,
                nuscenes_root,
                demos,
            )

            if missing or not ims:
                result = {
                    "case_id": rec["case_id"],
                    "condition": condition,
                    "question_family": fam,
                    "error": "MISSING_MODEL_VISIBLE_IMAGES",
                    "missing_images": missing,
                    "record": rec,
                }
                append_jsonl(raw_path, result)
                print(f"[{condition}] {idx}/{len(benchmark)} SKIP {rec['case_id']} missing images")
                continue

            try:
                raw = api_chat(
                    args.endpoint,
                    args.model,
                    messages,
                )
                parsed = parse_json_output(raw)
                score = score_one(rec, parsed)

                result = {
                    "case_id": rec["case_id"],
                    "condition": condition,
                    "question_family": fam,
                    "model": args.model,
                    "raw_output": raw,
                    "parsed": parsed,
                    "score": score,
                    "image_records": ims,
                    "record": rec,
                }
                append_jsonl(raw_path, result)
                print(
                    f"[{condition}] {idx}/{len(benchmark)} "
                    f"{rec['case_id']} -> {score['prediction_answer']} "
                    f"EA={score['evidence_aware_correct']}"
                )

            except Exception as exc:
                result = {
                    "case_id": rec["case_id"],
                    "condition": condition,
                    "question_family": fam,
                    "error": repr(exc),
                    "record": rec,
                }
                append_jsonl(raw_path, result)
                print(f"[{condition}] ERROR {rec['case_id']}: {exc}")

    all_results = read_jsonl(raw_path)

    metrics = {}
    failures = []

    for condition in conditions:
        rows = [
            x for x in all_results
            if x.get("condition") == condition
            and isinstance(x.get("score"), dict)
        ]

        overall = aggregate_metrics(rows)
        by_family, macro = macro_by_family(rows)
        matched = matched_evidence_consistency(rows)

        ci_keys = [
            "evidence_aware_accuracy",
            "answer_accuracy_on_sufficient",
            "answer_abstain_accuracy",
            "unsupported_commitment_rate",
            "unnecessary_abstention_rate",
            "grounding_view_frame_accuracy",
            "grounding_mean_iou",
        ]

        cis = {
            k: bootstrap_cluster_ci(rows, k, args.bootstrap)
            for k in ci_keys
        }

        metrics[condition] = {
            "overall_micro": overall,
            "macro_across_question_families": macro,
            "by_family": by_family,
            "scene_or_leakage_group_bootstrap_95ci": cis,
            "matched_evidence": matched,
        }

        for x in rows:
            s = x["score"]
            if (
                s["evidence_aware_correct"] == 0
                or (s["mean_best_iou"] is not None and s["mean_best_iou"] < .5)
            ):
                failures.append({
                    "condition": condition,
                    "case_id": x["case_id"],
                    "question_family": x["question_family"],
                    "question": x["record"]["question"],
                    "gold_answer": s["gold_answer"],
                    "prediction_answer": s["prediction_answer"],
                    "gold_sufficiency": s["gold_sufficiency"],
                    "prediction_sufficiency": s["prediction_sufficiency"],
                    "gold_decision": s["gold_decision"],
                    "prediction_decision": s["prediction_decision"],
                    "grounding_mean_iou": s["mean_best_iou"],
                    "raw_output": x.get("raw_output"),
                })

    write_json(out / "qwen_metrics.json", metrics)

    with (out / "qwen_failures.jsonl").open("w", encoding="utf-8") as f:
        for x in failures:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    # compact CSV by family / condition
    csv_path = out / "qwen_results_by_family.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        import csv
        w = csv.writer(f)
        w.writerow([
            "condition","family","n",
            "answer_accuracy_on_sufficient",
            "answer_abstain_accuracy",
            "unsupported_commitment_rate",
            "unnecessary_abstention_rate",
            "unsupported_correct_answer_rate",
            "evidence_aware_accuracy",
            "sufficiency_accuracy",
            "sufficiency_macro_f1",
            "support_state_macro_f1",
            "grounding_view_frame_accuracy",
            "grounding_mean_iou",
            "grounding_iou50_accuracy",
        ])
        for condition in conditions:
            for fam, m in metrics.get(condition, {}).get("by_family", {}).items():
                w.writerow([
                    condition, fam, m.get("n"),
                    m.get("answer_accuracy_on_sufficient"),
                    m.get("answer_abstain_accuracy"),
                    m.get("unsupported_commitment_rate"),
                    m.get("unnecessary_abstention_rate"),
                    m.get("unsupported_correct_answer_rate"),
                    m.get("evidence_aware_accuracy"),
                    m.get("sufficiency_accuracy"),
                    m.get("sufficiency_macro_f1"),
                    m.get("support_state_macro_f1"),
                    m.get("grounding_view_frame_accuracy"),
                    m.get("grounding_mean_iou"),
                    m.get("grounding_iou50_accuracy"),
                ])

    print("\nWrote:")
    print(" ", raw_path)
    print(" ", out / "qwen_metrics.json")
    print(" ", out / "qwen_failures.jsonl")
    print(" ", csv_path)


if __name__ == "__main__":
    main()
