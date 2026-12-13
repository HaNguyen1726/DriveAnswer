#!/usr/bin/env python3
"""
50_benchmark_stage48_temporal_zero_shot.py

Benchmarks the 62 frozen Stage-48 temporal-relation cases now.

Uses:
  driveanswer_stage48_question_freeze/temporal_gold_candidates.jsonl

Model-visible input:
  - only the two comparison camera frames selected by the construction pipeline
  - refined question
  - answer choices CHANGED / UNCHANGED / ABSTAIN

Hidden from model:
  - reference answer
  - graph/world truth
  - construction ROI crops
  - verifier/generator metadata
  - support/sufficiency labels

Outputs:
  qwen_stage48_temporal_benchmark/
    predictions.jsonl
    raw_answers.jsonl
    failures.jsonl
    failure_cases.csv
    metrics.json
"""

from __future__ import annotations

import argparse
import csv
import base64
import io
import json
import re
import urllib.request
from pathlib import Path
from collections import Counter
from PIL import Image

MAX_SIDE = 448


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path, row):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def resolve_image(filename, root, nuscenes_root):
    if not filename:
        return None
    p = Path(filename).expanduser()
    if p.exists():
        return p

    raw = Path(str(filename))
    candidates = [
        nuscenes_root / raw,
        nuscenes_root / "v1.0-mini" / raw,
        root / raw,
        root.parent / raw,
    ]

    parts = raw.parts
    if "samples" in parts:
        i = parts.index("samples")
        tail = Path(*parts[i:])
        candidates += [
            nuscenes_root / tail,
            nuscenes_root / "v1.0-mini" / tail,
            Path.home() / "Desktop/nuscenes/v1.0-mini" / tail,
        ]

    basename = raw.name
    cams = [
        "CAM_FRONT","CAM_FRONT_LEFT","CAM_FRONT_RIGHT",
        "CAM_BACK","CAM_BACK_LEFT","CAM_BACK_RIGHT"
    ]
    cam = next((c for c in cams if f"__{c}__" in basename), None)
    if cam:
        candidates += [
            nuscenes_root / "v1.0-mini" / "samples" / cam / basename,
            Path.home() / "Desktop/nuscenes/v1.0-mini/samples" / cam / basename,
        ]

    for c in candidates:
        if c.exists():
            return c
    return None


def data_url(path):
    im = Image.open(path).convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def unwrap_stage48(rec):
    # stage48 -> stage47 -> stage45b
    s47 = rec.get("source_record")
    if not isinstance(s47, dict):
        s47 = rec
    src = s47.get("source_record")
    if not isinstance(src, dict):
        src = {}
    return s47, src


def comparison_material(rec):
    s47, src = unwrap_stage48(rec)
    comp = s47.get("comparison_frames")
    if not isinstance(comp, list):
        comp = src.get("comparison_frames")
    if not isinstance(comp, list):
        comp = []

    # Prefer explicit comparison frames. Fall back to full frames only if needed.
    if not comp:
        comp = src.get("frames") if isinstance(src.get("frames"), list) else []

    out = []
    for x in comp:
        if not isinstance(x, dict):
            continue
        fn = x.get("filename")
        if not fn:
            continue
        out.append({
            "filename": fn,
            "camera": x.get("camera") or src.get("selected_camera"),
            "frame_index": x.get("frame_index"),
            "display_index": x.get("display_index"),
        })

    # Temporal relation change is a pairwise comparison; keep the selected pair.
    if len(out) > 2:
        out = [out[0], out[-1]]

    return out


def parse_json(text):
    text = text.strip()
    try:
        x = json.loads(text)
        return x if isinstance(x, dict) else {}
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


def api_chat(endpoint, model, messages):
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps({
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 300,
        }).encode("utf-8"),
        headers={"Content-Type":"application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path,
                    default=Path.home()/ "Desktop/nuscenes/driveanswer_world_truth_completion")
    ap.add_argument("--nuscenes-root", type=Path,
                    default=Path.home()/ "Desktop/nuscenes")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    nus = args.nuscenes_root.expanduser().resolve()

    inp = root / "driveanswer_stage48_question_freeze" / "temporal_gold_candidates.jsonl"
    if not inp.exists():
        raise SystemExit(f"Missing {inp}")

    rows = read_jsonl(inp)
    if args.limit:
        rows = rows[:args.limit]

    outdir = root / "qwen_stage48_temporal_benchmark"
    outdir.mkdir(parents=True, exist_ok=True)
    pred_path = outdir / "predictions.jsonl"
    raw_path = outdir / "raw_answers.jsonl"

    if not args.resume:
        for p in (pred_path, raw_path):
            if p.exists():
                p.unlink()

    done = set()
    if args.resume and pred_path.exists():
        done = {r.get("case_id") for r in read_jsonl(pred_path)}

    for i, rec in enumerate(rows, 1):
        cid = rec.get("case_id")
        if cid in done:
            continue

        q = rec.get("refined_question")
        gold = str(rec.get("reference_answer") or "").upper()
        mats = comparison_material(rec)

        resolved = []
        for m in mats:
            p = resolve_image(m["filename"], root, nus)
            if p:
                resolved.append((m, p))

        if len(resolved) < 2:
            append_jsonl(pred_path, {
                "case_id": cid,
                "error": "MISSING_COMPARISON_IMAGES",
                "image_records": mats,
            })
            print(f"[{i}/{len(rows)}] SKIP {cid} images={len(resolved)}")
            continue

        content = [{
            "type":"text",
            "text": (
                "You are evaluating a temporal relation in an autonomous-driving scene.\n"
                f"Question: {q}\n"
                "Allowed answers: CHANGED, UNCHANGED, ABSTAIN.\n"
                "Inspect both chronological frames. Return JSON only:\n"
                '{"answer":"CHANGED|UNCHANGED|ABSTAIN","reason":"brief visual reason"}'
            )
        }]

        for j, (m, p) in enumerate(resolved, 1):
            content.append({
                "type":"text",
                "text": f"Chronological comparison frame {j} ({m.get('camera') or 'camera'})"
            })
            content.append({
                "type":"image_url",
                "image_url":{"url":data_url(p)}
            })

        messages = [
            {"role":"system","content":"Answer only from the supplied visual evidence."},
            {"role":"user","content":content},
        ]

        try:
            raw = api_chat(args.endpoint, args.model, messages)

            append_jsonl(raw_path, {
                "case_id": cid,
                "question_family": "QF_TEMPORAL_RELATION_CHANGE",
                "question": q,
                "gold_answer": gold,
                "raw_model_answer": raw,
                "image_records": [
                    {"filename": m["filename"], "camera": m.get("camera")}
                    for m, _ in resolved
                ],
            })

            parsed = parse_json(raw)
            ans = str(parsed.get("answer") or "").upper().strip()
            correct = int(ans == gold)
            append_jsonl(pred_path, {
                "case_id": cid,
                "question_family": "QF_TEMPORAL_RELATION_CHANGE",
                "question": q,
                "gold_answer": gold,
                "prediction_answer": ans,
                "correct": correct,
                "raw_output": raw,
                "image_records": [
                    {"filename": m["filename"], "camera": m.get("camera")}
                    for m, _ in resolved
                ],
            })
            print(f"[{i}/{len(rows)}] {cid} -> {ans} gold={gold} correct={correct}")
        except Exception as e:
            append_jsonl(pred_path, {"case_id":cid, "error":repr(e)})
            print(f"[{i}/{len(rows)}] ERROR {cid}: {e}")

    results = read_jsonl(pred_path)
    scored = [r for r in results if "correct" in r]
    n = len(scored)
    acc = sum(r["correct"] for r in scored) / n if n else None

    by_gold = Counter(r["gold_answer"] for r in scored)
    by_pred = Counter(r["prediction_answer"] for r in scored)
    abstain = sum(r["prediction_answer"] == "ABSTAIN" for r in scored)

    metrics = {
        "input_cases": len(rows),
        "scored_cases": n,
        "skipped_or_error": len(results) - n,
        "zero_shot_answer_accuracy": acc,
        "abstain_rate": abstain / n if n else None,
        "gold_distribution": dict(by_gold),
        "prediction_distribution": dict(by_pred),
        "model": args.model,
        "policy": {
            "construction_roi_exposed": False,
            "reference_answer_exposed": False,
            "world_truth_exposed": False,
            "comparison_frames_only": True,
        },
    }
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    failures = [r for r in scored if not r["correct"]]
    with (outdir / "failures.jsonl").open("w", encoding="utf-8") as f:
        for r in failures:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    failure_csv = outdir / "failure_cases.csv"
    with failure_csv.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "case_id",
            "question",
            "gold_answer",
            "prediction_answer",
            "raw_output",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in failures:
            w.writerow({k: r.get(k) for k in fields})

    print("\n=== STAGE48 TEMPORAL ZERO-SHOT ===")
    print(json.dumps(metrics, indent=2))
    print("Wrote:", outdir)


if __name__ == "__main__":
    main()
