#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path

from nuscenes.nuscenes import NuScenes

LABELS = ["PROCEED", "SLOW", "STOP", "DEFER"]

def read_jsonl(path: Path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def detect_sdk_root(base: Path, version: str) -> Path:
    candidates = [base, base / version]
    for cand in candidates:
        if (cand / version / "category.json").exists():
            return cand
    tried = "\n".join(str(c / version / "category.json") for c in candidates)
    raise SystemExit(f"Could not locate nuScenes metadata. Tried:\n{tried}")

def image_path_for_sample(nusc: NuScenes, sample_token: str, camera: str) -> Path:
    sample = nusc.get("sample", sample_token)
    sd_token = sample["data"].get(camera) or sample["data"]["CAM_FRONT"]
    sd = nusc.get("sample_data", sd_token)
    return Path(nusc.dataroot) / sd["filename"]

def fmt(v, digits=2):
    if isinstance(v, (int, float)):
        return f"{v:.{digits}f}"
    return "—"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path,
                    default=Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion")
    ap.add_argument("--nuscenes-root", type=Path,
                    default=Path.home() / "Desktop/nuscenes")
    ap.add_argument("--version", default="v1.0-mini")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    sdk_root = detect_sdk_root(args.nuscenes_root.expanduser().resolve(), args.version)

    src = root / "driveanswer_stage49c_decision_label_proposals" / "decision_label_proposals.jsonl"
    if not src.exists():
        raise SystemExit(f"Missing {src}")

    out_dir = root / "driveanswer_stage49d_decision_human_review"
    assets = out_dir / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(src)
    flagged = [r for r in rows if r.get("needs_human_review_before_gold")]

    nusc = NuScenes(version=args.version, dataroot=str(sdk_root), verbose=False)
    review_cases = []

    for i, rec in enumerate(flagged, 1):
        case_id = str(rec.get("case_id"))
        camera = str(rec.get("camera") or "CAM_FRONT")
        sample_tokens = rec.get("sample_tokens") or []

        copied = []
        for j, tok in enumerate(sample_tokens):
            src_img = image_path_for_sample(nusc, tok, camera)
            ext = src_img.suffix.lower() or ".jpg"
            dst_name = f"case_{i:03d}_frame_{j+1:02d}{ext}"
            dst_img = assets / dst_name
            if not dst_img.exists():
                shutil.copy2(src_img, dst_img)
            copied.append(f"assets/{dst_name}")

        review_cases.append({
            "review_index": i,
            "case_id": case_id,
            "camera": camera,
            "images": copied,
            "refined_question": rec.get("refined_question"),
            "proposed_label": rec.get("proposed_label"),
            "proposal_reasons": rec.get("proposal_reasons") or [],
            "review_flags": rec.get("review_flags") or [],
            "metrics": {
                "ego_speed_mps": rec.get("decision_ego_speed_mps"),
                "comfort_stopping_distance_m": rec.get("comfort_stopping_distance_m"),
                "current_corridor_agents": rec.get("num_in_forward_corridor_now"),
                "min_forward_corridor_distance_m": rec.get("min_forward_corridor_distance_m"),
                "corridor_gated_ttc_s": rec.get("min_corridor_gated_longitudinal_ttc_s"),
                "predicted_corridor_time_s": rec.get("min_predicted_corridor_time_s"),
                "predicted_corridor_x_m": rec.get("min_predicted_corridor_x_m"),
                "cpa_distance_m": rec.get("min_distance_at_cpa_m"),
                "cpa_time_s": rec.get("time_at_min_distance_cpa_s"),
            },
        })

    (out_dir / "review_cases.json").write_text(
        json.dumps(review_cases, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    cards = []
    for c in review_cases:
        imgs = "".join(
            f'<figure><img src="{html.escape(p)}"><figcaption>Frame {k+1}</figcaption></figure>'
            for k, p in enumerate(c["images"])
        )
        m = c["metrics"]
        table_rows = "".join([
            f"<tr><th>Ego speed</th><td>{fmt(m['ego_speed_mps'])} m/s</td></tr>",
            f"<tr><th>Comfort stopping distance</th><td>{fmt(m['comfort_stopping_distance_m'])} m</td></tr>",
            f"<tr><th>Current corridor agents</th><td>{m['current_corridor_agents']}</td></tr>",
            f"<tr><th>Nearest current corridor agent</th><td>{fmt(m['min_forward_corridor_distance_m'])} m</td></tr>",
            f"<tr><th>Corridor-gated TTC</th><td>{fmt(m['corridor_gated_ttc_s'])} s</td></tr>",
            f"<tr><th>Predicted corridor entry</th><td>{fmt(m['predicted_corridor_time_s'])} s at {fmt(m['predicted_corridor_x_m'])} m</td></tr>",
            f"<tr><th>CPA</th><td>{fmt(m['cpa_distance_m'])} m at {fmt(m['cpa_time_s'])} s</td></tr>",
        ])
        radios = "".join(
            f'<label class="radio"><input type="radio" name="label_{c["review_index"]}" value="{lab}"> {lab}</label>'
            for lab in LABELS
        )

        cards.append(
            f'''
<section class="case" data-index="{c["review_index"]}" data-case-id="{html.escape(c["case_id"])}">
  <div class="header">
    <h2>{c["review_index"]}. {html.escape(c["case_id"])}</h2>
    <span class="proposal">Proposed: <b>{html.escape(str(c["proposed_label"]))}</b></span>
  </div>
  <p><b>Question:</b> {html.escape(str(c["refined_question"] or ""))}</p>
  <p><b>Review flags:</b> {html.escape(", ".join(c["review_flags"]))}</p>
  <p><b>Proposal reasons:</b> {html.escape(", ".join(c["proposal_reasons"]))}</p>
  <div class="frames">{imgs}</div>
  <table>{table_rows}</table>
  <div class="review">
    <b>Final reviewer label:</b>
    <div class="radios">{radios}</div>
    <label><b>Notes:</b><br><textarea rows="3"></textarea></label>
  </div>
</section>
'''
        )

    cases_json = json.dumps(review_cases, ensure_ascii=False)
    html_doc = f'''<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>DriveAnswer Stage 49D Decision Review</title>
<style>
body {{ font-family: Arial, sans-serif; max-width: 1500px; margin: 24px auto; padding: 0 20px; background:#f6f6f6; }}
.top {{ position: sticky; top:0; background:white; padding:12px; border-bottom:1px solid #bbb; z-index:10; }}
.case {{ background:white; margin:22px 0; padding:18px; border:1px solid #ccc; border-radius:8px; }}
.header {{ display:flex; justify-content:space-between; gap:20px; align-items:center; }}
.proposal {{ font-size:18px; }}
.frames {{ display:grid; grid-template-columns:repeat(5, 1fr); gap:8px; margin:14px 0; }}
figure {{ margin:0; }}
img {{ width:100%; height:180px; object-fit:cover; border:1px solid #bbb; }}
figcaption {{ text-align:center; font-size:12px; }}
table {{ border-collapse:collapse; margin:10px 0; }}
th,td {{ border:1px solid #ccc; padding:6px 10px; text-align:left; }}
.radios {{ display:flex; gap:18px; margin:10px 0; }}
textarea {{ width:100%; box-sizing:border-box; }}
button {{ padding:10px 16px; font-size:16px; }}
#status {{ margin-left:15px; }}
</style>
</head>
<body>
<div class="top">
  <b>DriveAnswer Stage 49D — {len(review_cases)} flagged decision cases</b>
  <button onclick="exportReview()">Export JSON</button>
  <span id="status"></span>
</div>

{''.join(cards)}

<script>
const CASES = {cases_json};

function exportReview() {{
  const out = [];
  let labeled = 0;

  document.querySelectorAll(".case").forEach(sec => {{
    const idx = Number(sec.dataset.index);
    const caseId = sec.dataset.caseId;
    const checked = sec.querySelector('input[type="radio"]:checked');
    const notes = sec.querySelector("textarea").value.trim();
    const base = CASES.find(x => x.review_index === idx);
    const reviewerLabel = checked ? checked.value : null;
    if (reviewerLabel) labeled += 1;

    out.push({{
      case_id: caseId,
      reviewer_label: reviewerLabel,
      reviewer_notes: notes,
      proposed_label: base.proposed_label,
      proposal_reasons: base.proposal_reasons,
      review_flags: base.review_flags
    }});
  }});

  document.getElementById("status").textContent = `${{labeled}}/{len(review_cases)} labeled`;

  const blob = new Blob([JSON.stringify(out, null, 2)], {{type:"application/json"}});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "stage49d_decision_human_review_export.json";
  a.click();
  URL.revokeObjectURL(url);
}}
</script>
</body>
</html>
'''

    (out_dir / "index.html").write_text(html_doc, encoding="utf-8")

    print("=== STAGE 49D REVIEW PACKAGE ===")
    print("flagged cases:", len(flagged))
    print("html:", out_dir / "index.html")
    print("cases:", out_dir / "review_cases.json")
    print()
    print("Open with:")
    print(f"open '{out_dir / 'index.html'}'")

if __name__ == "__main__":
    main()
