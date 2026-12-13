#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

try:
    from openpyxl import load_workbook
except Exception:
    load_workbook = None

FAMILY_ALIASES = {
    "SPATIAL": "QF_SPATIAL_RELATION",
    "SPATIAL_RELATION": "QF_SPATIAL_RELATION",
    "QF_SPATIAL_RELATION": "QF_SPATIAL_RELATION",
    "MAP": "QF_MAP_RELATION",
    "MAP_RELATION": "QF_MAP_RELATION",
    "QF_MAP_RELATION": "QF_MAP_RELATION",
    "MOTION": "QF_MOTION_STATE",
    "MOTION_STATE": "QF_MOTION_STATE",
    "EGO_RELATIVE_MOTION": "QF_MOTION_STATE",
    "QF_MOTION_STATE": "QF_MOTION_STATE",
    "TEMPORAL_RELATION": "QF_TEMPORAL_RELATION",
    "TEMPORAL_RELATION_CHANGE": "QF_TEMPORAL_RELATION",
    "PAIRWISE_DISTANCE_CHANGE": "QF_TEMPORAL_RELATION",
    "TEMPORAL_TRANSITION": "QF_TEMPORAL_RELATION",
    "QF_TEMPORAL_RELATION": "QF_TEMPORAL_RELATION",
    "TEMPORAL_RECOVERY": "QF_TEMPORAL_RECOVERY",
    "QF_TEMPORAL_RECOVERY": "QF_TEMPORAL_RECOVERY",
    "CROSS_VIEW": "QF_CROSS_VIEW_RECOVERY",
    "CROSS_VIEW_RECOVERY": "QF_CROSS_VIEW_RECOVERY",
    "QF_CROSS_VIEW_RECOVERY": "QF_CROSS_VIEW_RECOVERY",
    "EVIDENCE_CONDITIONED_DECISION": "QF_EVIDENCE_CONDITIONED_DECISION",
    "DECISION": "QF_EVIDENCE_CONDITIONED_DECISION",
    "QF_EVIDENCE_CONDITIONED_DECISION": "QF_EVIDENCE_CONDITIONED_DECISION",
}

FOREGROUND_FAMILIES = {
    "QF_TEMPORAL_RECOVERY",
    "QF_TEMPORAL_RELATION",
    "QF_CROSS_VIEW_RECOVERY",
}
DECISION_FAMILY = "QF_EVIDENCE_CONDITIONED_DECISION"

FINAL_ACCEPT = {"ACCEPT", "ACCEPTED"}
FINAL_REJECT = {"REJECT", "REPLACE"}
FINAL_REVIEW = {"REVISE", "NEEDS_ADJUDICATION", "MANUAL_REVIEW"}

BAD_GROUNDING = {"INCORRECT"}
AMBIG_GROUNDING = {"AMBIGUOUS", "UNSUPPORTED"}
BAD_IDENTITY = {"INCORRECT"}
AMBIG_IDENTITY = {"AMBIGUOUS", "UNSUPPORTED"}

ANSWERABLE_POS = {"ANSWER", "ANSWERABLE"}
ANSWERABLE_NEG = {"ABSTAIN", "UNANSWERABLE"}

QUESTION_KEYS = (
    "corrected_question", "benchmark_question", "question",
    "question_text", "generated_question", "query", "query_text",
)
ANSWER_KEYS = (
    "correct_answer", "reference_answer", "answer", "gold_answer",
)
PIXEL_HEIGHT_KEYS = (
    "pixel_height", "projected_height", "bbox_height",
    "target_pixel_height", "current_pixel_height",
    "min_current_pixel_height",
)
VISIBLE_FRACTION_KEYS = (
    "estimated_visible_fraction", "visible_fraction", "visibility_fraction",
)
RISK_SCORE_KEYS = ("risk_score", "visibility_risk_score")
CROWD_KEYS = (
    "overlapping_foreground_objects", "foreground_overlap_count",
    "foreground_crowding",
)
BOUNDARY_KEYS = (
    "boundary_truncation", "boundary_clipped", "truncated",
)

def norm(v: Any) -> str:
    return "" if v is None else str(v).strip()

def upper(v: Any) -> str:
    return norm(v).upper().replace(" ", "_").replace("-", "_")

def recursive_values(obj: Any, keys: Iterable[str]) -> list[Any]:
    wanted = set(keys)
    found = []
    def visit(x: Any):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in wanted:
                    found.append(v)
                if isinstance(v, (dict, list)):
                    visit(v)
        elif isinstance(x, list):
            for v in x:
                visit(v)
    visit(obj)
    return found

def recursive_first_text(obj: Any, keys: Iterable[str]) -> str:
    for key in keys:
        for v in recursive_values(obj, [key]):
            if isinstance(v, str) and v.strip():
                return v.strip()
    return ""

def numeric_values(obj: Any, keys: Iterable[str]) -> list[float]:
    out = []
    for v in recursive_values(obj, keys):
        if isinstance(v, bool):
            continue
        try:
            x = float(v)
            if math.isfinite(x):
                out.append(x)
        except Exception:
            pass
    return out

def case_id(record: dict) -> str:
    for k in ("case_id", "question_id", "id", "candidate_id", "record_id"):
        if record.get(k):
            return str(record[k])
    return ""

def infer_family(record: dict, cid: str = "") -> str:
    vals = []
    for key in ("family", "question_family", "family_id", "review_family", "type"):
        if record.get(key):
            vals.append(record[key])
    cidu = cid.upper()
    if cidu.startswith("TR_"):
        vals.append("TEMPORAL_RECOVERY")
    elif cidu.startswith("CV_"):
        vals.append("CROSS_VIEW_RECOVERY")
    elif cidu.startswith("DD_"):
        vals.append("EVIDENCE_CONDITIONED_DECISION")
    for raw in vals:
        k = upper(raw)
        if k in FAMILY_ALIASES:
            return FAMILY_ALIASES[k]
        for alias, canonical in FAMILY_ALIASES.items():
            if alias in k:
                return canonical
    return "UNKNOWN"

def extract_scene_token(record: dict) -> str:
    for k in ("scene_token", "scene", "scene_id", "scene_name"):
        for v in recursive_values(record, [k]):
            if isinstance(v, str) and v.strip():
                return v.strip()
    return ""

def extract_track_id(record: dict, cid: str) -> str:
    for k in (
        "track_id", "track_token", "instance_token", "target_track",
        "target_track_id", "agent_token",
    ):
        for v in recursive_values(record, [k]):
            if isinstance(v, str) and v.strip():
                return v.strip()
    m = re.match(r"TR_track_([^_]+)_", cid)
    return m.group(1) if m else ""

def leakage_group(record: dict) -> str:
    cid = case_id(record)
    scene = extract_scene_token(record)
    track = extract_track_id(record, cid)
    if scene and track:
        return f"scene:{scene}|track:{track}"
    if scene:
        return f"scene:{scene}"
    if track:
        return f"track:{track}"
    return f"case:{cid}"

def extract_question(candidate: dict, review: dict) -> str:
    q = norm(review.get("corrected_question"))
    return q or recursive_first_text(candidate, QUESTION_KEYS)

def extract_reference_answer(candidate: dict, review: dict) -> str:
    for k in ANSWER_KEYS:
        if norm(review.get(k)):
            return norm(review[k])
    return recursive_first_text(candidate, ANSWER_KEYS)

def read_jsonl(path: Path) -> list[dict]:
    rows = []
    try:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    x = json.loads(line)
                    if isinstance(x, dict):
                        x["_source_file"] = str(path)
                        rows.append(x)
    except Exception as exc:
        print(f"WARNING: could not read {path}: {exc}")
    return rows

def flatten_json_records(payload: Any, path: Path):
    candidates, reviews = [], {}
    if isinstance(payload, dict):
        rev = payload.get("reviews")
        if isinstance(rev, dict):
            for cid, r in rev.items():
                if isinstance(r, dict):
                    rr = deepcopy(r)
                    rr["_source_file"] = str(path)
                    reviews[str(cid)] = rr
        for key in ("candidates", "records", "items", "questions", "examples", "data"):
            vals = payload.get(key)
            if isinstance(vals, list):
                for x in vals:
                    if isinstance(x, dict):
                        xx = deepcopy(x)
                        xx["_source_file"] = str(path)
                        candidates.append(xx)
        if case_id(payload):
            x = deepcopy(payload)
            x["_source_file"] = str(path)
            candidates.append(x)
    elif isinstance(payload, list):
        for x in payload:
            if isinstance(x, dict):
                xx = deepcopy(x)
                xx["_source_file"] = str(path)
                candidates.append(xx)
    return candidates, reviews

def read_json(path: Path):
    try:
        return flatten_json_records(
            json.loads(path.read_text(encoding="utf-8")),
            path,
        )
    except Exception as exc:
        print(f"WARNING: could not read {path}: {exc}")
        return [], {}

def normalize_header(v: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", norm(v).lower()).strip("_")

def workbook_review_rows(path: Path) -> dict[str, dict]:
    if load_workbook is None:
        return {}
    out = {}
    try:
        wb = load_workbook(path, read_only=True, data_only=True)
    except Exception:
        return {}
    interesting = {
        "case_id", "question_id", "id", "final_status", "case_decision",
        "grounding_status", "identity_status", "sufficiency_label",
        "answer_abstain_target", "correct_answer", "reference_answer",
        "question", "corrected_question",
    }
    for ws in wb.worksheets:
        rows = list(ws.iter_rows(values_only=True))
        header_idx = None
        header = None
        for i, row in enumerate(rows[:25]):
            h = [normalize_header(x) for x in row]
            if any(x in {"case_id", "question_id"} for x in h) and len(set(h) & interesting) >= 2:
                header_idx, header = i, h
                break
        if header_idx is None:
            continue
        for row in rows[header_idx + 1:]:
            d = {
                header[j]: row[j]
                for j in range(min(len(header), len(row)))
                if header[j]
            }
            cid = norm(d.get("case_id") or d.get("question_id") or d.get("id"))
            if not cid:
                continue
            mapped = {"_source_file": str(path), "_source_sheet": ws.title}
            aliases = {
                "final_status": "case_decision",
                "grounding_status": "identity_grounding",
                "identity_status": "continuity_support",
                "sufficiency_label": "human_sufficiency",
                "answer_abstain_target": "human_answerability",
                "reference_answer": "correct_answer",
                "question": "corrected_question",
            }
            for k, v in d.items():
                if norm(v):
                    mapped[aliases.get(k, k)] = v
            out[cid] = mapped
    return out

def discover_inputs(root: Path):
    candidates, reviews = {}, {}
    stats = Counter()
    skip_dirs = {
        "driveanswer_mini_release_candidate",
        "open_model_three_case_pilot",
        "qwen_expert_capacity_demo",
        "__pycache__",
    }
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(part in skip_dirs for part in path.parts):
            continue
        suf = path.suffix.lower()
        if suf == ".jsonl":
            rows = read_jsonl(path)
            for r in rows:
                cid = case_id(r)
                if cid:
                    old = candidates.get(cid, {})
                    if len(json.dumps(r, default=str)) >= len(json.dumps(old, default=str)):
                        candidates[cid] = r
            stats["jsonl_files"] += 1
            stats["jsonl_records"] += len(rows)
        elif suf == ".json":
            cands, revs = read_json(path)
            for r in cands:
                cid = case_id(r)
                if cid:
                    old = candidates.get(cid, {})
                    if len(json.dumps(r, default=str)) >= len(json.dumps(old, default=str)):
                        candidates[cid] = r
            for cid, r in revs.items():
                merged = deepcopy(reviews.get(cid, {}))
                merged.update(r)
                reviews[cid] = merged
            stats["json_files"] += 1
            stats["json_candidates"] += len(cands)
            stats["json_reviews"] += len(revs)
        elif suf == ".xlsx":
            revs = workbook_review_rows(path)
            for cid, r in revs.items():
                merged = deepcopy(reviews.get(cid, {}))
                merged.update(r)
                reviews[cid] = merged
            stats["xlsx_files"] += 1
            stats["xlsx_reviews"] += len(revs)
    return candidates, reviews, dict(stats)

def observation_like_dicts(obj: Any) -> list[dict]:
    keys = set(
        PIXEL_HEIGHT_KEYS + VISIBLE_FRACTION_KEYS + RISK_SCORE_KEYS
        + CROWD_KEYS + BOUNDARY_KEYS
    )
    out = []
    def visit(x: Any):
        if isinstance(x, dict):
            if set(x) & keys:
                out.append(x)
            for v in x.values():
                if isinstance(v, (dict, list)):
                    visit(v)
        elif isinstance(x, list):
            for v in x:
                visit(v)
    visit(obj)
    return out

def obs_features(obs: dict) -> dict:
    heights = numeric_values(obs, PIXEL_HEIGHT_KEYS)
    visible = numeric_values(obs, VISIBLE_FRACTION_KEYS)
    risk = numeric_values(obs, RISK_SCORE_KEYS)
    crowd = numeric_values(obs, CROWD_KEYS)
    boundary = any(
        v is True or upper(v) in {"TRUE", "YES", "1", "CLIPPED"}
        for v in recursive_values(obs, BOUNDARY_KEYS)
    )
    return {
        "pixel_height": max(heights) if heights else None,
        "visible_fraction": max(visible) if visible else None,
        "risk_score": min(risk) if risk else None,
        "crowding": max(crowd) if crowd else None,
        "boundary": boundary,
    }

def is_foreground_usable(feat: dict, min_px: float) -> bool | None:
    known = False
    h = feat["pixel_height"]
    if h is not None:
        known = True
        if h < min_px:
            return False
    vf = feat["visible_fraction"]
    if vf is not None:
        known = True
        if vf < 0.10:
            return False
    crowd = feat["crowding"]
    if crowd is not None:
        known = True
        if crowd >= 2:
            return False
    if feat["boundary"]:
        return None
    return True if known else None

def visibility_audit(candidate: dict, family: str, foreground_min_px: float) -> dict:
    obs = observation_like_dicts(candidate)
    feats = [obs_features(x) for x in obs]
    fg = [is_foreground_usable(f, foreground_min_px) for f in feats]
    usable = sum(x is True for x in fg)
    unknown = sum(x is None for x in fg)
    risk_scores = [f["risk_score"] for f in feats if f["risk_score"] is not None]
    result = {
        "observation_records_found": len(obs),
        "foreground_usable_observations": usable,
        "foreground_unusable_observations": sum(x is False for x in fg),
        "foreground_unknown_observations": unknown,
        "visibility_risk_review_flag": any(x >= 2 for x in risk_scores),
        "foreground_check": "NOT_APPLICABLE",
        "recovery_contrast_check": "NOT_APPLICABLE",
    }
    if family not in FOREGROUND_FAMILIES:
        return result
    if not feats:
        result["foreground_check"] = "UNKNOWN_METADATA"
        if family in {"QF_TEMPORAL_RECOVERY", "QF_CROSS_VIEW_RECOVERY"}:
            result["recovery_contrast_check"] = "UNKNOWN_METADATA"
        return result
    result["foreground_check"] = "PASS" if usable else (
        "UNKNOWN_METADATA" if unknown else "FAIL_NO_FOREGROUND_OBSERVATION"
    )
    if family in {"QF_TEMPORAL_RECOVERY", "QF_CROSS_VIEW_RECOVERY"}:
        if len(feats) < 2:
            result["recovery_contrast_check"] = "FAIL_TOO_FEW_OBSERVATIONS"
        else:
            heights = [f["pixel_height"] for f in feats if f["pixel_height"] is not None]
            vis = [f["visible_fraction"] for f in feats if f["visible_fraction"] is not None]
            contrast = False
            if len(heights) >= 2:
                lo, hi = min(heights), max(heights)
                if hi >= foreground_min_px and (
                    lo < foreground_min_px or hi >= 1.5 * max(lo, 1.0)
                ):
                    contrast = True
            if len(vis) >= 2 and max(vis) - min(vis) >= 0.30:
                contrast = True
            result["recovery_contrast_check"] = (
                "PASS" if contrast else "UNKNOWN_OR_WEAK_CONTRAST"
            )
    return result

def review_fields(review: dict) -> dict:
    return {
        "case_decision": upper(review.get("case_decision") or review.get("final_status")),
        "grounding": upper(
            review.get("identity_grounding")
            or review.get("grounding_status")
            or review.get("grounding")
        ),
        "identity": upper(
            review.get("continuity_support")
            or review.get("identity_status")
            or review.get("identity")
        ),
        "sufficiency": upper(
            review.get("human_sufficiency")
            or review.get("sufficiency_label")
            or review.get("sufficiency")
        ),
        "answerability": upper(
            review.get("human_answerability")
            or review.get("answer_abstain_target")
            or review.get("answerability")
        ),
        "automatic_label_validity": upper(review.get("automatic_label_validity")),
        "question_quality": upper(review.get("question_quality")),
    }

def deterministic_consistency(fields: dict) -> list[str]:
    suff = fields["sufficiency"]
    ans = fields["answerability"]
    bad = []
    if suff == "SUFFICIENT" and ans in ANSWERABLE_NEG:
        bad.append("SUFFICIENT_BUT_ABSTAIN")
    elif suff in {"AMBIGUOUS", "INSUFFICIENT", "UNAVAILABLE"} and ans in ANSWERABLE_POS:
        bad.append("NONSUFFICIENT_BUT_ANSWER")
    return bad

def audit_record(candidate: dict, review: dict, foreground_min_px: float) -> dict:
    cid = case_id(candidate) or norm(review.get("case_id"))
    family = infer_family(candidate, cid)
    q = extract_question(candidate, review)
    ref = extract_reference_answer(candidate, review)
    fields = review_fields(review)
    vis = visibility_audit(candidate, family, foreground_min_px)

    reasons, warnings = [], []
    if family == "UNKNOWN":
        reasons.append("UNKNOWN_FAMILY")
    if not q:
        reasons.append("MISSING_QUESTION")
    if not ref:
        reasons.append("MISSING_REFERENCE_ANSWER")
    if not review:
        reasons.append("NO_HUMAN_REVIEW")

    decision = fields["case_decision"]
    if decision in FINAL_REJECT:
        status = "REJECT"
        reasons.append(f"HUMAN_{decision}")
    elif family == DECISION_FAMILY:
        status = "NEEDS_REGENERATION"
        reasons.append("DECISION_MUST_BE_TEMPORAL_SEQUENCE")
    elif decision in FINAL_REVIEW:
        status = "NEEDS_REVIEW"
        reasons.append(f"HUMAN_{decision}")
    elif fields["grounding"] in BAD_GROUNDING:
        status = "REJECT"
        reasons.append("GROUNDING_INCORRECT")
    elif fields["grounding"] in AMBIG_GROUNDING:
        status = "NEEDS_REVIEW"
        reasons.append("GROUNDING_AMBIGUOUS")
    elif family in FOREGROUND_FAMILIES and vis["foreground_check"] != "PASS":
        status = "NEEDS_REVIEW"
        reasons.append("FOREGROUND_" + vis["foreground_check"])
    elif (
        family in {"QF_TEMPORAL_RECOVERY", "QF_CROSS_VIEW_RECOVERY"}
        and vis["recovery_contrast_check"].startswith("FAIL")
    ):
        status = "NEEDS_REGENERATION"
        reasons.append("RECOVERY_" + vis["recovery_contrast_check"])
    elif not q or not ref:
        status = "NEEDS_REVIEW"
    elif decision in FINAL_ACCEPT:
        status = "VALID_ACCEPTED"
    else:
        status = "NEEDS_REVIEW"
        reasons.append("NO_FINAL_ACCEPTANCE")

    if family in FOREGROUND_FAMILIES:
        ident = fields["identity"]
        if ident in BAD_IDENTITY:
            status = "REJECT"
            reasons.append("IDENTITY_INCORRECT")
        elif ident in AMBIG_IDENTITY and status == "VALID_ACCEPTED":
            status = "NEEDS_REVIEW"
            reasons.append("IDENTITY_AMBIGUOUS")

    consistency = deterministic_consistency(fields)
    if consistency:
        if status == "VALID_ACCEPTED":
            status = "NEEDS_REVIEW"
        reasons.extend(consistency)

    if vis["visibility_risk_review_flag"]:
        warnings.append("VISIBILITY_RISK_REVIEW_FLAG_TRIAGE_ONLY")
    if (
        family in {"QF_TEMPORAL_RECOVERY", "QF_CROSS_VIEW_RECOVERY"}
        and vis["recovery_contrast_check"] == "UNKNOWN_OR_WEAK_CONTRAST"
    ):
        warnings.append("RECOVERY_CONTRAST_NEEDS_MANUAL_CONFIRMATION")

    return {
        "case_id": cid,
        "family": family,
        "scene_token": extract_scene_token(candidate),
        "track_id": extract_track_id(candidate, cid),
        "leakage_group": leakage_group(candidate),
        "question": q,
        "reference_answer": ref,
        "audit_status": status,
        "audit_reasons": sorted(set(reasons)),
        "audit_warnings": sorted(set(warnings)),
        "human": fields,
        "visibility_foreground_audit": vis,
        "candidate_source": candidate.get("_source_file"),
        "review_source": review.get("_source_file"),
        "candidate": candidate,
        "review": review,
    }

def boundary_key(rec: dict) -> str:
    h = rec["human"]
    return (
        f"{h['sufficiency'] or 'UNKNOWN'}|"
        f"{h['answerability'] or 'UNKNOWN'}|"
        f"{upper(rec['reference_answer']) or 'UNKNOWN'}"
    )

def choose_fewshot(valid: list[dict], per_family: int):
    by_family = defaultdict(list)
    for r in valid:
        by_family[r["family"]].append(r)

    fewshot, used_groups = [], set()
    for family, rows in sorted(by_family.items()):
        buckets = defaultdict(list)
        for r in rows:
            buckets[boundary_key(r)].append(r)
        keys = sorted(
            buckets,
            key=lambda k: (0 if k.startswith("SUFFICIENT|") else 1, k),
        )
        chosen = []
        while len(chosen) < per_family and keys:
            progressed = False
            for k in list(keys):
                options = [
                    r for r in buckets[k]
                    if r["leakage_group"] not in used_groups
                ]
                if not options:
                    keys.remove(k)
                    continue
                options.sort(
                    key=lambda r: (
                        len(r["audit_warnings"]),
                        0 if r["visibility_foreground_audit"]["observation_records_found"] else 1,
                        r["case_id"],
                    )
                )
                pick = options[0]
                chosen.append(pick)
                used_groups.add(pick["leakage_group"])
                buckets[k].remove(pick)
                progressed = True
                if len(chosen) >= per_family:
                    break
            if not progressed:
                break
        fewshot.extend(chosen)

    fewshot_ids = {r["case_id"] for r in fewshot}
    gold = [
        r for r in valid
        if r["case_id"] not in fewshot_ids
        and r["leakage_group"] not in used_groups
    ]
    return fewshot, gold

def compact_record(r: dict) -> dict:
    return {
        "case_id": r["case_id"],
        "family": r["family"],
        "scene_token": r["scene_token"],
        "track_id": r["track_id"],
        "leakage_group": r["leakage_group"],
        "question": r["question"],
        "reference_answer": r["reference_answer"],
        "audit_status": r["audit_status"],
        "audit_reasons": r["audit_reasons"],
        "audit_warnings": r["audit_warnings"],
        "human": r["human"],
        "visibility_foreground_audit": r["visibility_foreground_audit"],
        "candidate_source": r["candidate_source"],
        "review_source": r["review_source"],
    }

def write_jsonl(path: Path, rows: list[dict], compact=False):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(compact_record(r) if compact else r, ensure_ascii=False) + "\n")

def write_csv_summary(path: Path, audit: list[dict]):
    fields = [
        "case_id", "family", "audit_status", "scene_token", "track_id",
        "question", "reference_answer", "human_sufficiency",
        "human_answerability", "human_decision", "foreground_check",
        "recovery_contrast_check", "visibility_risk_review_flag",
        "audit_reasons", "audit_warnings",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in audit:
            v = r["visibility_foreground_audit"]
            w.writerow({
                "case_id": r["case_id"],
                "family": r["family"],
                "audit_status": r["audit_status"],
                "scene_token": r["scene_token"],
                "track_id": r["track_id"],
                "question": r["question"],
                "reference_answer": r["reference_answer"],
                "human_sufficiency": r["human"]["sufficiency"],
                "human_answerability": r["human"]["answerability"],
                "human_decision": r["human"]["case_decision"],
                "foreground_check": v["foreground_check"],
                "recovery_contrast_check": v["recovery_contrast_check"],
                "visibility_risk_review_flag": v["visibility_risk_review_flag"],
                "audit_reasons": ";".join(r["audit_reasons"]),
                "audit_warnings": ";".join(r["audit_warnings"]),
            })

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fewshot-per-family", type=int, default=3)
    ap.add_argument(
        "--foreground-min-px",
        type=float,
        default=24.0,
        help="Eligibility gate only; never used as a gold sufficiency label.",
    )
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    out = (
        args.out.expanduser().resolve()
        if args.out
        else root / "driveanswer_mini_release_candidate"
    )
    out.mkdir(parents=True, exist_ok=True)

    print("DriveAnswer mini benchmark-readiness audit")
    print("Root:", root)

    candidates, reviews, discovery = discover_inputs(root)
    print("Candidate records discovered:", len(candidates))
    print("Human reviews discovered:", len(reviews))

    audit = []
    for cid in sorted(set(candidates) | set(reviews)):
        c = deepcopy(candidates.get(cid, {"case_id": cid}))
        c.setdefault("case_id", cid)
        r = deepcopy(reviews.get(cid, {}))
        audit.append(audit_record(c, r, args.foreground_min_px))

    valid = [r for r in audit if r["audit_status"] == "VALID_ACCEPTED"]
    fewshot, gold = choose_fewshot(valid, args.fewshot_per_family)

    buckets = {
        "needs_review": [r for r in audit if r["audit_status"] == "NEEDS_REVIEW"],
        "needs_regeneration": [r for r in audit if r["audit_status"] == "NEEDS_REGENERATION"],
        "rejected": [r for r in audit if r["audit_status"] == "REJECT"],
    }

    write_jsonl(out / "audit_all.jsonl", audit)
    write_jsonl(out / "gold_candidates.jsonl", gold)
    write_jsonl(out / "fewshot_candidates.jsonl", fewshot)
    write_jsonl(out / "gold_candidates_compact.jsonl", gold, compact=True)
    write_jsonl(out / "fewshot_candidates_compact.jsonl", fewshot, compact=True)

    for name, rows in buckets.items():
        write_jsonl(out / f"{name}.jsonl", rows)
        write_jsonl(out / f"{name}_compact.jsonl", rows, compact=True)

    write_csv_summary(out / "audit_summary.csv", audit)

    status_counts = Counter(r["audit_status"] for r in audit)
    family_status = defaultdict(Counter)
    for r in audit:
        family_status[r["family"]][r["audit_status"]] += 1

    summary = {
        "input_discovery": discovery,
        "policy": {
            "visibility_risk_is_triage_only": True,
            "foreground_families": sorted(FOREGROUND_FAMILIES),
            "foreground_min_pixel_height_for_auto_clean_pass": args.foreground_min_px,
            "decision_family_policy": "REGENERATE_AS_TEMPORAL_SEQUENCE",
            "fewshot_gold_disjoint_by_scene_track_group": True,
        },
        "total_audited": len(audit),
        "status_counts": dict(status_counts),
        "family_status_counts": {
            fam: dict(cnt) for fam, cnt in sorted(family_status.items())
        },
        "fewshot_count": len(fewshot),
        "fewshot_by_family": dict(Counter(r["family"] for r in fewshot)),
        "gold_candidate_count": len(gold),
        "gold_candidates_by_family": dict(Counter(r["family"] for r in gold)),
    }

    (out / "readiness_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== READINESS SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\nWrote:", out)

if __name__ == "__main__":
    main()
