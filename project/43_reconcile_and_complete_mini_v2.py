#!/usr/bin/env python3
"""
43_reconcile_and_complete_mini_v2.py

Schema-correct reconciliation for the DriveAnswer nuScenes-mini benchmark.

Important corrections from v1
-----------------------------
1. Preserve the REAL question subfamily. Do not collapse:
      QF_RELATIVE_MOTION
      QF_PAIRWISE_DISTANCE_CHANGE
      QF_TEMPORAL_RELATION_PERSISTENCE
      QF_TEMPORAL_RELATION_TRANSITION
   into generic motion/temporal labels.
2. Accept the calibrated pipeline's explicit `reference_answer` /
   `automatic_answer` when present, before trying to re-derive an answer.
3. Read the actual visibility fields used by the calibrated temporal pipeline:
      pixel_height
      visible_fraction_estimate
      boundary_clipped
      observability
      entity_role
      timestep_index
4. Apply family-specific foreground/visibility eligibility:
      - temporal relation: both endpoints must be visually usable at the
        evidence-critical timesteps;
      - persistence: both endpoints must remain usable throughout;
      - temporal/cross-view recovery: require a genuine weak->strong contrast.
5. Layer-3 visibility remains eligibility/triage only. It never directly
   creates the final sufficiency label.
6. Existing decision cases are routed for regeneration as temporal sequences.

Run:
    cd ~/Desktop/nuscenes/driveanswer_world_truth_completion
    python 43_reconcile_and_complete_mini_v2.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------
# Family taxonomy
# ---------------------------------------------------------------------

EXACT_FAMILIES = {
    "QF_SPATIAL_RELATION",
    "QF_MAP_RELATION",
    "QF_MOTION_STATE",
    "QF_RELATIVE_MOTION",
    "QF_TEMPORAL_RELATION_CHANGE",
    "QF_PAIRWISE_DISTANCE_CHANGE",
    "QF_TEMPORAL_RELATION_PERSISTENCE",
    "QF_TEMPORAL_RELATION_TRANSITION",
    "QF_TEMPORAL_RECOVERY",
    "QF_CROSS_VIEW_RECOVERY",
    "QF_EVIDENCE_CONDITIONED_DECISION",
}

REPORT_GROUP = {
    "QF_SPATIAL_RELATION": "QF_SPATIAL_RELATION",
    "QF_MAP_RELATION": "QF_MAP_RELATION",
    "QF_MOTION_STATE": "QF_MOTION_STATE",
    "QF_RELATIVE_MOTION": "QF_RELATIVE_MOTION",
    "QF_TEMPORAL_RELATION_CHANGE": "QF_TEMPORAL_RELATION",
    "QF_PAIRWISE_DISTANCE_CHANGE": "QF_TEMPORAL_RELATION",
    "QF_TEMPORAL_RELATION_PERSISTENCE": "QF_TEMPORAL_RELATION",
    "QF_TEMPORAL_RELATION_TRANSITION": "QF_TEMPORAL_RELATION",
    "QF_TEMPORAL_RECOVERY": "QF_TEMPORAL_RECOVERY",
    "QF_CROSS_VIEW_RECOVERY": "QF_CROSS_VIEW_RECOVERY",
    "QF_EVIDENCE_CONDITIONED_DECISION": "QF_EVIDENCE_CONDITIONED_DECISION",
}

DETERMINISTIC = {
    "QF_SPATIAL_RELATION",
    "QF_MAP_RELATION",
    "QF_MOTION_STATE",
    "QF_RELATIVE_MOTION",
    "QF_TEMPORAL_RELATION_CHANGE",
    "QF_PAIRWISE_DISTANCE_CHANGE",
    "QF_TEMPORAL_RELATION_PERSISTENCE",
    "QF_TEMPORAL_RELATION_TRANSITION",
}

TEMPORAL_RELATION_FAMILIES = {
    "QF_TEMPORAL_RELATION_CHANGE",
    "QF_PAIRWISE_DISTANCE_CHANGE",
    "QF_TEMPORAL_RELATION_PERSISTENCE",
    "QF_TEMPORAL_RELATION_TRANSITION",
}

RECOVERY_FAMILIES = {
    "QF_TEMPORAL_RECOVERY",
    "QF_CROSS_VIEW_RECOVERY",
}

FOREGROUND_FAMILIES = TEMPORAL_RELATION_FAMILIES | RECOVERY_FAMILIES

DECISION = "QF_EVIDENCE_CONDITIONED_DECISION"

# These are the labels actually produced by the calibrated temporal pipeline.
PREFIXES_BY_FAMILY = {
    "QF_RELATIVE_MOTION": (
        "RELATIVE_DISTANCE_",
    ),
    "QF_PAIRWISE_DISTANCE_CHANGE": (
        "PAIRWISE_DISTANCE_",
    ),
    "QF_TEMPORAL_RELATION_PERSISTENCE": (
        "PERSISTS_",
    ),
}

QUESTION_KEYS = (
    "corrected_question", "benchmark_question", "question", "question_text",
    "generated_question", "query", "query_text",
)

ANSWER_KEYS = (
    "correct_answer", "reference_answer", "automatic_answer",
    "gold_answer", "provisional_target_label",
)

VISIBILITY_KEYS = {
    "pixel_height",
    "visible_fraction_estimate",
    "visible_fraction",
    "boundary_clipped",
    "observability",
    "entity_role",
    "timestep_index",
    "camera",
    "filename",
    "support_mechanism",
    "risk_score",
    "visibility_risk_score",
    "review_flag",
}


# ---------------------------------------------------------------------
# Generic utilities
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

def write_jsonl(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def walk_dicts(obj: Any):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from walk_dicts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from walk_dicts(v)

def recursive_values(obj: Any, keys):
    wanted = set(keys)
    out = []
    for d in walk_dicts(obj):
        for k in wanted:
            if k in d:
                out.append(d[k])
    return out

def recursive_first_text(obj: Any, keys) -> str:
    for key in keys:
        for v in recursive_values(obj, [key]):
            if isinstance(v, str) and v.strip():
                return v.strip()
    return ""

def case_id(rec: dict) -> str:
    return norm(
        rec.get("case_id")
        or rec.get("question_id")
        or rec.get("development_case_id")
        or rec.get("candidate_id")
        or rec.get("id")
    )

def source_candidate(rec: dict) -> dict:
    """
    Script 42 embeds the original candidate under `candidate`.
    Script 43 embeds script-42 record under `source_record`.
    This function tolerates either layout.
    """
    if isinstance(rec.get("candidate"), dict):
        return rec["candidate"]

    src = rec.get("source_record")
    if isinstance(src, dict):
        if isinstance(src.get("candidate"), dict):
            return src["candidate"]
        return src

    return rec

def human_payload(rec: dict) -> dict:
    review = {}
    if isinstance(rec.get("review"), dict):
        review.update(rec["review"])
    if isinstance(rec.get("human"), dict):
        review.update(rec["human"])
    src = rec.get("source_record")
    if isinstance(src, dict):
        if isinstance(src.get("review"), dict):
            review.update(src["review"])
        if isinstance(src.get("human"), dict):
            review.update(src["human"])
    return review

def human_field(rec: dict, *keys) -> str:
    h = human_payload(rec)
    for k in keys:
        if norm(h.get(k)):
            return upper(h[k])
    return ""


# ---------------------------------------------------------------------
# Preserve exact question family
# ---------------------------------------------------------------------

def exact_family(rec: dict) -> str:
    cand = source_candidate(rec)

    # Most trustworthy: actual candidate question_family.
    for obj in (cand, rec):
        for key in ("question_family", "normalized_family", "family"):
            raw = upper(obj.get(key))
            if raw in EXACT_FAMILIES:
                return raw

    # Search nested records.
    for v in recursive_values(
        cand,
        ["question_family", "normalized_family", "family"],
    ):
        raw = upper(v)
        if raw in EXACT_FAMILIES:
            return raw

    # Older audit collapsed temporal subfamilies; recover from case id.
    cid = case_id(rec).upper()

    patterns = (
        ("PAIRWISE_DISTANCE_CHANGE", "QF_PAIRWISE_DISTANCE_CHANGE"),
        ("TEMPORAL_RELATION_PERSISTENCE", "QF_TEMPORAL_RELATION_PERSISTENCE"),
        ("TEMPORAL_RELATION_TRANSITION", "QF_TEMPORAL_RELATION_TRANSITION"),
        ("TEMPORAL_RELATION_CHANGE", "QF_TEMPORAL_RELATION_CHANGE"),
        ("RELATIVE_MOTION", "QF_RELATIVE_MOTION"),
        ("MOTION_STATE", "QF_MOTION_STATE"),
        ("SPATIAL_RELATION", "QF_SPATIAL_RELATION"),
        ("MAP_RELATION", "QF_MAP_RELATION"),
    )
    for token, fam in patterns:
        if token in cid:
            return fam

    if cid.startswith("TR_"):
        return "QF_TEMPORAL_RECOVERY"
    if cid.startswith("CV_"):
        return "QF_CROSS_VIEW_RECOVERY"
    if cid.startswith("DD_"):
        return DECISION

    return "UNKNOWN"


# ---------------------------------------------------------------------
# Question / reference answer recovery
# ---------------------------------------------------------------------

def question_text(rec: dict) -> str:
    cand = source_candidate(rec)
    corrected = human_payload(rec).get("corrected_question")
    if norm(corrected):
        return norm(corrected)

    # Prefer candidate top-level question.
    for obj in (cand, rec):
        for k in QUESTION_KEYS:
            if norm(obj.get(k)):
                return norm(obj[k])

    return recursive_first_text(cand, QUESTION_KEYS)


def source_answer_candidates(rec: dict):
    cand = source_candidate(rec)

    # Explicit top-level calibrated fields first.
    for key in (
        "reference_answer",
        "automatic_answer",
        "correct_answer",
        "gold_answer",
        "provisional_target_label",
    ):
        for obj_name, obj in (("candidate", cand), ("audit", rec)):
            if norm(obj.get(key)):
                yield upper(obj[key]), f"{obj_name}:{key}"

    # Human corrected answer next.
    h = human_payload(rec)
    for key in ("correct_answer", "reference_answer", "corrected_answer"):
        if norm(h.get(key)):
            yield upper(h[key]), f"human:{key}"

    # Layer-2 world truth.
    truth = cand.get("world_truth_fact")
    if isinstance(truth, dict):
        for key in (
            "relation",
            "motion_state",
            "relative_motion_label",
            "temporal_relation_label",
            "temporal_change_type",
        ):
            if norm(truth.get(key)):
                yield upper(truth[key]), f"world_truth_fact:{key}"


def valid_answer_for_family(answer: str, family: str) -> bool:
    if not answer:
        return False

    # Recovery.
    if family in RECOVERY_FAMILIES:
        return answer in {
            "RECOVERABLE", "NOT_RECOVERABLE", "AMBIGUOUS",
            "UNAVAILABLE", "ABSTAIN",
        }

    # Static relation families.
    if family == "QF_SPATIAL_RELATION":
        return answer in {
            "LEFT_OF", "RIGHT_OF", "AHEAD_OF", "BEHIND",
            "NEAR", "SAME_LANE_AS", "NONE", "UNKNOWN",
        }

    if family == "QF_MAP_RELATION":
        return answer in {
            "INSIDE", "NEAR", "OUTSIDE", "UNKNOWN",
        }

    if family == "QF_MOTION_STATE":
        # Preserve the calibrated project's actual label if explicit.
        return bool(re.fullmatch(r"[A-Z][A-Z0-9_]*", answer))

    if family in PREFIXES_BY_FAMILY:
        return answer.startswith(PREFIXES_BY_FAMILY[family])

    if family in {
        "QF_TEMPORAL_RELATION_CHANGE",
        "QF_TEMPORAL_RELATION_TRANSITION",
    }:
        # These calibrated labels are compositional (e.g. LEFT_AHEAD_OF)
        # and should not be collapsed into a generic APPROACHING class.
        return bool(re.fullmatch(r"[A-Z][A-Z0-9_]*", answer))

    return bool(re.fullmatch(r"[A-Z][A-Z0-9_]*", answer))


def recover_answer(rec: dict, family: str):
    for answer, prov in source_answer_candidates(rec):
        if valid_answer_for_family(answer, family):
            return answer, prov
    return "", ""


# ---------------------------------------------------------------------
# Calibrated Layer-3 visibility records
# ---------------------------------------------------------------------

def visibility_records(rec: dict) -> list[dict]:
    cand = source_candidate(rec)
    out = []

    # Prefer the exact temporal trace used by the calibrated Layer-4 builder.
    asa = cand.get("automatic_support_assessment")
    if isinstance(asa, dict):
        trace = asa.get("selected_temporal_trace")
        if isinstance(trace, dict):
            vals = trace.get("observation_records")
            if isinstance(vals, list):
                out.extend(x for x in vals if isinstance(x, dict))

    # Older temporal-v2 field.
    ste = cand.get("selected_temporal_evidence")
    if isinstance(ste, dict):
        vals = ste.get("observation_records")
        if isinstance(vals, list):
            out.extend(x for x in vals if isinstance(x, dict))

    # Recovery/cross-view records can use other observation containers.
    if not out:
        for d in walk_dicts(cand):
            if set(d) & VISIBILITY_KEYS and (
                "filename" in d
                or "pixel_height" in d
                or "observability" in d
            ):
                out.append(d)

    # De-duplicate repeated nested references.
    seen = set()
    dedup = []
    for x in out:
        key = (
            norm(x.get("state_id")),
            norm(x.get("frame_id")),
            norm(x.get("filename")),
            norm(x.get("entity_role")),
            x.get("timestep_index"),
        )
        if key in seen:
            continue
        seen.add(key)
        dedup.append(x)

    return dedup


def visible_fraction(obs: dict):
    for k in ("visible_fraction_estimate", "visible_fraction"):
        v = obs.get(k)
        if isinstance(v, (int, float)):
            x = float(v)
            if x > 1:
                x /= 100.0
            return x
    return None


def pixel_height(obs: dict):
    v = obs.get("pixel_height")
    return float(v) if isinstance(v, (int, float)) else None


def observation_usability(obs: dict, min_px: float):
    """
    Foreground/groundability eligibility only.

    CLEAN:
        large enough, adequately visible, not badly clipped.
    WEAK:
        expected recovery-anchor style evidence.
    FAIL:
        too small / mostly invisible / metadata says unobservable.
    UNKNOWN:
        insufficient metadata.
    """
    ph = pixel_height(obs)
    vf = visible_fraction(obs)
    clipped = bool(obs.get("boundary_clipped"))
    observability = upper(obs.get("observability"))

    known = False

    if observability:
        known = True
        if observability in {"UNOBSERVABLE", "NOT_OBSERVABLE", "UNAVAILABLE"}:
            return "FAIL"

    if ph is not None:
        known = True
    if vf is not None:
        known = True

    # Clearly unusable.
    if ph is not None and ph < min_px:
        return "FAIL"
    if vf is not None and vf < 0.10:
        return "FAIL"

    # Weak evidence is allowed only in recovery-anchor contexts.
    if clipped:
        return "WEAK"
    if vf is not None and vf < 0.40:
        return "WEAK"
    if observability == "PARTIALLY_OBSERVABLE":
        return "WEAK"

    if known:
        return "CLEAN"

    return "UNKNOWN"


def temporal_pair_visibility(rec: dict, family: str, min_px: float) -> dict:
    obs = visibility_records(rec)

    by_t = defaultdict(dict)
    for o in obs:
        role = upper(o.get("entity_role"))
        t = o.get("timestep_index")
        if role in {"ENDPOINT_A", "ENDPOINT_B"} and isinstance(t, int):
            by_t[t][role] = o

    result = {
        "record_count": len(obs),
        "pair_timesteps_found": sorted(by_t),
        "policy": "",
        "pass": None,
        "failure_details": [],
    }

    if not by_t:
        result["policy"] = "pair visibility metadata unavailable"
        return result

    timesteps = sorted(by_t)

    # Persistence explicitly claims relation remains true throughout the sequence.
    if family == "QF_TEMPORAL_RELATION_PERSISTENCE":
        required_t = timesteps
        result["policy"] = (
            "both endpoints must be CLEAN at every selected timestep "
            "for a throughout-sequence persistence question"
        )
    else:
        # Change/distance questions require early + late relation evidence.
        required_t = [timesteps[0], timesteps[-1]]
        result["policy"] = (
            "both endpoints must be CLEAN at the early and late evidence timesteps"
        )

    ok = True
    for t in required_t:
        pair = by_t[t]
        for role in ("ENDPOINT_A", "ENDPOINT_B"):
            o = pair.get(role)
            if o is None:
                ok = False
                result["failure_details"].append({
                    "timestep": t,
                    "role": role,
                    "reason": "MISSING_OBSERVATION",
                })
                continue

            state = observation_usability(o, min_px)
            if state != "CLEAN":
                ok = False
                result["failure_details"].append({
                    "timestep": t,
                    "role": role,
                    "state": state,
                    "pixel_height": pixel_height(o),
                    "visible_fraction": visible_fraction(o),
                    "boundary_clipped": bool(o.get("boundary_clipped")),
                    "observability": o.get("observability"),
                    "filename": o.get("filename"),
                })

    result["pass"] = ok
    return result


def recovery_visibility(rec: dict, min_px: float) -> dict:
    obs = visibility_records(rec)
    states = [observation_usability(o, min_px) for o in obs]

    clean = sum(s == "CLEAN" for s in states)
    weak = sum(s in {"WEAK", "FAIL"} for s in states)

    return {
        "record_count": len(obs),
        "states": states,
        "clean_count": clean,
        "weak_or_failed_count": weak,
        "pass": bool(clean >= 1 and weak >= 1),
        "policy": (
            "recovery requires at least one materially weak/unavailable "
            "observation and at least one CLEAN supporting observation"
        ),
    }


# ---------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------

def automatic_family_eligible(rec: dict):
    cand = source_candidate(rec)
    v = cand.get("automatic_family_eligibility")
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        u = upper(v)
        if u in {"TRUE", "YES", "ELIGIBLE", "PASS", "SUPPORTED"}:
            return True
        if u in {"FALSE", "NO", "INELIGIBLE", "FAIL"}:
            return False
    return None


def classify(rec: dict, min_px: float):
    family = exact_family(rec)
    group = REPORT_GROUP.get(family, family)
    q = question_text(rec)
    answer, answer_prov = recover_answer(rec, family)

    decision = human_field(rec, "case_decision", "final_status", "human_review_decision")
    grounding = human_field(
        rec, "grounding", "identity_grounding", "grounding_status", "grounding_verified"
    )
    identity = human_field(
        rec, "identity", "continuity_support", "identity_status"
    )
    suff = human_field(
        rec, "sufficiency", "human_sufficiency", "sufficiency_label"
    )
    answerability = human_field(
        rec, "answerability", "human_answerability",
        "answer_abstain_target", "answer_or_abstain_target"
    )

    reasons = []
    warnings = []

    vis = {
        "type": "NOT_APPLICABLE",
        "pass": None,
    }

    if family in TEMPORAL_RELATION_FAMILIES:
        vis = temporal_pair_visibility(rec, family, min_px)
        vis["type"] = "TEMPORAL_PAIR_FOREGROUND"

    elif family in RECOVERY_FAMILIES:
        vis = recovery_visibility(rec, min_px)
        vis["type"] = "RECOVERY_CONTRAST"

    # Human veto always wins.
    if decision in {"REJECT", "REPLACE"}:
        status = "EXCLUDE_REJECTED"
        reasons.append("HUMAN_REJECTED")

    elif family == DECISION:
        status = "NEEDS_GENERATION"
        reasons.append("REGENERATE_AS_TEMPORAL_DECISION_SEQUENCE")

    elif family == "UNKNOWN":
        status = "EXCLUDE_NONBENCHMARK"
        reasons.append("UNKNOWN_FAMILY")

    elif grounding in {"INCORRECT", "FALSE"}:
        status = "EXCLUDE_REJECTED"
        reasons.append("GROUNDING_FAILED")

    elif grounding in {"AMBIGUOUS", "UNSUPPORTED"}:
        status = "NEEDS_HUMAN_REVIEW"
        reasons.append("GROUNDING_AMBIGUOUS")

    elif family in TEMPORAL_RELATION_FAMILIES and vis["pass"] is False:
        status = "NEEDS_REGENERATION"
        reasons.append("TEMPORAL_FOREGROUND_VISIBILITY_FAILED")

    elif family in TEMPORAL_RELATION_FAMILIES and vis["pass"] is None:
        status = "NEEDS_HUMAN_REVIEW"
        reasons.append("TEMPORAL_VISIBILITY_METADATA_MISSING")

    elif family in RECOVERY_FAMILIES and vis["pass"] is False:
        # Human-accepted reviewed recovery can remain, but it must be flagged.
        if decision in {"ACCEPT", "ACCEPTED"} and identity == "SUPPORTED":
            status = "READY"
            warnings.append("HUMAN_ACCEPTED_RECOVERY_CONTRAST_OVERRIDES_METADATA_GAP")
        else:
            status = "NEEDS_HUMAN_REVIEW"
            reasons.append("RECOVERY_WEAK_STRONG_CONTRAST_NOT_CONFIRMED")

    elif family in RECOVERY_FAMILIES and vis["pass"] is None:
        status = "NEEDS_HUMAN_REVIEW"
        reasons.append("RECOVERY_VISIBILITY_METADATA_MISSING")

    elif not q:
        status = "NEEDS_GENERATION"
        reasons.append("MISSING_QUESTION")

    elif not answer:
        status = "NEEDS_GENERATION" if family in DETERMINISTIC else "NEEDS_HUMAN_REVIEW"
        reasons.append("REFERENCE_ANSWER_NOT_RECOVERED")

    elif automatic_family_eligible(rec) is False:
        status = "NEEDS_REGENERATION"
        reasons.append("CALIBRATED_PIPELINE_MARKED_FAMILY_INELIGIBLE")

    else:
        status = "READY"

    # Keep L3 review flags as triage only.
    cand = source_candidate(rec)
    asa = cand.get("automatic_support_assessment")
    if isinstance(asa, dict):
        flag = asa.get("review_flag")
        if flag is True:
            warnings.append("L3_REVIEW_FLAG_TRIAGE_ONLY")

    return {
        "case_id": case_id(rec),
        "question_family": family,
        "report_group": group,
        "question": q,
        "reference_answer": answer,
        "reference_answer_provenance": answer_prov,
        "sufficiency": suff,
        "answerability": answerability,
        "human_decision": decision,
        "grounding": grounding,
        "identity": identity,
        "reconciliation_status": status,
        "reconciliation_reasons": reasons,
        "reconciliation_warnings": warnings,
        "visibility_eligibility": vis,
        "source_audit_status": rec.get("audit_status"),
        "leakage_group": rec.get("leakage_group"),
        "source_record": rec,
    }


def decision_candidate(rec: dict):
    src = source_candidate(rec)
    image_paths = []
    for key in ("filename", "image_path", "frame_path"):
        for v in recursive_values(src, [key]):
            if isinstance(v, str):
                image_paths.append(v)

    return {
        "case_id": case_id(rec),
        "question_family": DECISION,
        "status": "REGENERATE_AS_TEMPORAL_SEQUENCE",
        "sequence_length_target": 5,
        "allowed_answers": ["PROCEED", "SLOW", "STOP", "DEFER"],
        "policy": (
            "Use an ordered same-camera temporal window centered on the decision "
            "anchor. Require ego state, relevant foreground-agent continuity, and "
            "sequence-level path/conflict evidence. Do not derive the reference "
            "answer from a single-frame distance threshold."
        ),
        "existing_question": question_text(rec),
        "existing_reference_answer": recover_answer(rec, DECISION)[0],
        "candidate_image_filenames": sorted(set(image_paths)),
        "source_record": rec,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    ap.add_argument("--foreground-min-px", type=float, default=24.0)
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    audit_path = root / "driveanswer_mini_release_candidate" / "audit_all.jsonl"
    out = root / "driveanswer_mini_reconciled_v2"
    out.mkdir(parents=True, exist_ok=True)

    if not audit_path.exists():
        raise FileNotFoundError(
            f"{audit_path}\nRun 42_audit_and_freeze_driveanswer_mini.py first."
        )

    audit = read_jsonl(audit_path)

    # Remove obvious nonbenchmark/intermediate records.
    candidates = []
    for r in audit:
        fam = exact_family(r)
        if fam in EXACT_FAMILIES:
            candidates.append(r)

    reconciled = [classify(r, args.foreground_min_px) for r in candidates]

    ready = [r for r in reconciled if r["reconciliation_status"] == "READY"]
    review = [
        r for r in reconciled
        if r["reconciliation_status"] == "NEEDS_HUMAN_REVIEW"
    ]
    generation = [
        r for r in reconciled
        if r["reconciliation_status"] == "NEEDS_GENERATION"
    ]
    regeneration = [
        r for r in reconciled
        if r["reconciliation_status"] == "NEEDS_REGENERATION"
    ]
    excluded = [
        r for r in reconciled
        if r["reconciliation_status"].startswith("EXCLUDE")
    ]

    decisions = [
        decision_candidate(r)
        for r in reconciled
        if r["question_family"] == DECISION
    ]

    write_jsonl(out / "mini_reconciled_all.jsonl", reconciled)
    write_jsonl(out / "mini_benchmark_ready.jsonl", ready)
    write_jsonl(out / "mini_needs_human_review.jsonl", review)
    write_jsonl(out / "mini_needs_generation.jsonl", generation)
    write_jsonl(out / "mini_needs_regeneration.jsonl", regeneration)
    write_jsonl(out / "mini_excluded.jsonl", excluded)
    write_jsonl(out / "mini_decision_sequence_candidates.jsonl", decisions)

    # Benchmark index retains exact family and exact answer vocabulary.
    qwen = []
    for r in ready:
        qwen.append({
            "case_id": r["case_id"],
            "question_family": r["question_family"],
            "report_group": r["report_group"],
            "question": r["question"],
            "reference_answer": r["reference_answer"],
            "sufficiency": r["sufficiency"],
            "answerability": r["answerability"],
            "leakage_group": r["leakage_group"],
        })
    write_jsonl(out / "mini_qwen_ready_index.jsonl", qwen)

    status = Counter(r["reconciliation_status"] for r in reconciled)
    exact = defaultdict(Counter)
    grouped = defaultdict(Counter)
    provenance = Counter()
    reasons = Counter()

    for r in reconciled:
        exact[r["question_family"]][r["reconciliation_status"]] += 1
        grouped[r["report_group"]][r["reconciliation_status"]] += 1
        provenance[r["reference_answer_provenance"] or "missing"] += 1
        for reason in r["reconciliation_reasons"]:
            reasons[reason] += 1

    summary = {
        "input": {
            "audit_records": len(audit),
            "benchmark_candidate_records": len(candidates),
            "nonbenchmark_removed": len(audit) - len(candidates),
        },
        "policy": {
            "preserve_exact_temporal_subfamilies": True,
            "use_calibrated_reference_answer_before_rederivation": True,
            "visibility_metadata_role": "ELIGIBILITY_AND_TRIAGE_ONLY",
            "foreground_min_pixel_height": args.foreground_min_px,
            "temporal_relation_foreground_policy": (
                "pair endpoints CLEAN at evidence-critical timesteps; "
                "persistence requires CLEAN throughout"
            ),
            "recovery_policy": "weak/unavailable observation -> CLEAN support observation",
            "decision_policy": "TEMPORAL_SEQUENCE_REQUIRED",
        },
        "status_counts": dict(status),
        "exact_family_status_counts": {
            k: dict(v) for k, v in sorted(exact.items())
        },
        "report_group_status_counts": {
            k: dict(v) for k, v in sorted(grouped.items())
        },
        "benchmark_ready_count": len(ready),
        "benchmark_ready_by_exact_family": dict(
            Counter(r["question_family"] for r in ready)
        ),
        "benchmark_ready_by_report_group": dict(
            Counter(r["report_group"] for r in ready)
        ),
        "reference_answer_provenance": dict(provenance),
        "top_reconciliation_reasons": dict(reasons.most_common(30)),
        "decision_sequence_candidate_count": len(decisions),
    }

    (out / "reconciliation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    with (out / "reconciliation_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.writer(f)
        w.writerow(["question_family", "status", "count"])
        for fam, counts in sorted(exact.items()):
            for st, n in sorted(counts.items()):
                w.writerow([fam, st, n])

    print("=== DRIVEANSWER MINI RECONCILIATION V2 ===")
    print(json.dumps(summary, indent=2))
    print()
    print("Wrote:", out)
    print("Next inspect:")
    print(" ", out / "reconciliation_summary.json")
    print(" ", out / "mini_benchmark_ready.jsonl")
    print(" ", out / "mini_needs_regeneration.jsonl")
    print(" ", out / "mini_needs_human_review.jsonl")


if __name__ == "__main__":
    main()
