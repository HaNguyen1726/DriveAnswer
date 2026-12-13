#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

EXPECTED_CHOICES = ["PROCEED", "SLOW", "STOP", "DEFER"]

def read_jsonl(path: Path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def validate(rec: dict):
    problems = []
    required = [
        "case_id","question_family","refined_question","answer_choices",
        "reference_answer","observation_configuration",
        "model_visible_frames_by_camera","original_selected_camera","provenance"
    ]
    for k in required:
        if k not in rec:
            problems.append(f"MISSING_FIELD:{k}")

    if rec.get("question_family") != "QF_EVIDENCE_CONDITIONED_DECISION":
        problems.append(f"BAD_FAMILY:{rec.get('question_family')}")
    if rec.get("answer_choices") != EXPECTED_CHOICES:
        problems.append(f"BAD_CHOICES:{rec.get('answer_choices')}")
    if rec.get("reference_answer") != "UNRESOLVED":
        problems.append(f"REFERENCE_NOT_UNRESOLVED:{rec.get('reference_answer')}")

    cfg = rec.get("observation_configuration")
    frames = rec.get("model_visible_frames_by_camera")
    if not isinstance(cfg, dict):
        problems.append("OBSERVATION_CONFIGURATION_NOT_DICT")
        return problems
    if not isinstance(frames, dict):
        problems.append("FRAMES_BY_CAMERA_NOT_DICT")
        return problems

    if cfg.get("mandatory_camera") != "CAM_FRONT":
        problems.append("MANDATORY_CAMERA_NOT_FRONT")
    if cfg.get("sequence_length") != 5:
        problems.append(f"BAD_SEQUENCE_LENGTH:{cfg.get('sequence_length')}")
    if cfg.get("decision_time") != "LAST_FRAME":
        problems.append(f"BAD_DECISION_TIME:{cfg.get('decision_time')}")

    front = frames.get("CAM_FRONT")
    if not isinstance(front, list) or len(front) != 5:
        problems.append("BAD_CAM_FRONT_COUNT")
        return problems

    for i, fr in enumerate(front):
        for k in [
            "frame_index","display_index","sample_token","timestamp","camera",
            "sample_data_token","filename","resolved_path","file_exists"
        ]:
            if k not in fr:
                problems.append(f"CAM_FRONT_FRAME_{i}_MISSING:{k}")
        if fr.get("camera") != "CAM_FRONT":
            problems.append(f"CAM_FRONT_FRAME_{i}_BAD_CAMERA")
        if not Path(str(fr.get("resolved_path"))).exists():
            problems.append(f"CAM_FRONT_FRAME_{i}_PATH_MISSING")

    aux = cfg.get("auxiliary_camera")
    original = rec.get("original_selected_camera")

    if original == "CAM_FRONT":
        if aux is not None:
            problems.append(f"FRONT_CASE_HAS_AUX:{aux}")
        if set(frames.keys()) != {"CAM_FRONT"}:
            problems.append(f"FRONT_CASE_EXTRA_CAMERAS:{sorted(frames.keys())}")
    else:
        if aux != original:
            problems.append(f"AUX_NOT_ORIGINAL:{aux}!={original}")
        aux_frames = frames.get(aux)
        if not isinstance(aux_frames, list) or len(aux_frames) != 5:
            problems.append("BAD_AUX_COUNT")
        else:
            if [x.get("sample_token") for x in front] != [x.get("sample_token") for x in aux_frames]:
                problems.append("FRONT_AUX_NOT_SYNCHRONIZED")
            for i, fr in enumerate(aux_frames):
                if fr.get("camera") != aux:
                    problems.append(f"AUX_FRAME_{i}_BAD_CAMERA")
                if not Path(str(fr.get("resolved_path"))).exists():
                    problems.append(f"AUX_FRAME_{i}_PATH_MISSING")

    prov = rec.get("provenance")
    if isinstance(prov, dict):
        if prov.get("question_text_changed") is not False:
            problems.append("QUESTION_TEXT_CHANGED_FLAG_NOT_FALSE")
        if prov.get("decision_label_changed") is not False:
            problems.append("DECISION_LABEL_CHANGED_FLAG_NOT_FALSE")
        if prov.get("observation_only_rebuild") is not True:
            problems.append("OBSERVATION_ONLY_REBUILD_FLAG_NOT_TRUE")

    return problems

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    ap.add_argument("--camera", default=None)
    ap.add_argument("--limit", type=int, default=4)
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    inp = root / "driveanswer_stage51_decision_observations" / "decision_observation_packages.jsonl"
    if not inp.exists():
        raise SystemExit(f"Missing {inp}")

    rows = read_jsonl(inp)

    failures = []
    for rec in rows:
        probs = validate(rec)
        if probs:
            failures.append({"case_id": rec.get("case_id"), "problems": probs})

    print("=== STAGE 51 SERIALIZED PACKAGE AUDIT ===")
    print("packages:", len(rows))
    print("valid:", len(rows) - len(failures))
    print("invalid:", len(failures))

    if failures:
        for x in failures[:10]:
            print("FAIL", x)
        raise SystemExit("Serialized package audit failed.")

    targeted = [
        r for r in rows
        if args.camera is None or r.get("original_selected_camera") == args.camera
    ][:args.limit]

    if not targeted:
        raise SystemExit("No targeted records found.")

    out_dir = root / "driveanswer_stage51_decision_observations" / "inspection"
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / f"inspect_{args.camera or 'mixed'}_{len(targeted)}.html"

    cards = []
    for idx, rec in enumerate(targeted, 1):
        cfg = rec["observation_configuration"]
        groups = []
        for camera, frs in rec["model_visible_frames_by_camera"].items():
            figs = []
            for j, fr in enumerate(frs, 1):
                p = Path(fr["resolved_path"]).resolve()
                figs.append(
                    f'<figure><img src="file://{html.escape(str(p))}">'
                    f'<figcaption>{html.escape(camera)} t{j}</figcaption></figure>'
                )
            groups.append(
                f'<h4>{html.escape(camera)}</h4><div class="frames">{"".join(figs)}</div>'
            )

        cards.append(
            f'<section class="case">'
            f'<h2>{idx}. {html.escape(rec["case_id"])}</h2>'
            f'<p><b>Question:</b> {html.escape(str(rec["refined_question"]))}</p>'
            f'<p><b>Config:</b> {html.escape(json.dumps(cfg))}</p>'
            f'{"".join(groups)}'
            f'</section>'
        )

    doc = (
        '<!doctype html><html><head><meta charset="utf-8">'
        '<title>Stage 51 Decision Observation Inspection</title>'
        '<style>'
        'body{font-family:Arial,sans-serif;margin:24px;background:#f5f5f5;}'
        '.case{background:white;border:1px solid #ccc;padding:16px;margin:20px 0;}'
        '.frames{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;}'
        'figure{margin:0;}'
        'img{width:100%;height:170px;object-fit:cover;border:1px solid #bbb;}'
        'figcaption{text-align:center;font-size:12px;}'
        '</style></head><body>'
        f'<h1>Stage 51 Decision Observation Inspection</h1>'
        f'<p>Target camera: {html.escape(args.camera or "mixed")} | Cases: {len(targeted)}</p>'
        + "".join(cards)
        + '</body></html>'
    )
    html_path.write_text(doc, encoding="utf-8")

    print("target camera:", args.camera)
    print("visual inspection cases:", len(targeted))
    for rec in targeted:
        print(
            "CHECK",
            rec["case_id"],
            "cameras=",
            list(rec["model_visible_frames_by_camera"].keys()),
        )
    print("HTML:", html_path)
    print(f"Open with: open '{html_path}'")

if __name__ == "__main__":
    main()
