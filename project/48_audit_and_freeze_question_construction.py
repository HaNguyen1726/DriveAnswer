#!/usr/bin/env python3
"""
48_audit_and_freeze_question_construction.py

Deterministic post-generation audit for DriveAnswer question construction.
No VLM calls are made.

Inputs (under project root):
  driveanswer_question_refinement_v46j/
  driveanswer_stage47f_grounded_questions/

Outputs:
  driveanswer_stage48_question_freeze/
    spatial_gold_candidates.jsonl
    temporal_gold_candidates.jsonl
    decision_question_candidates.jsonl
    needs_human_review.jsonl
    audit_all.jsonl
    stage48_summary.json

Important:
- This freezes QUESTION CONSTRUCTION only.
- Decision records with reference_answer=UNRESOLVED remain QUESTION_CANDIDATE,
  never final gold.
- Temporal answer leakage is checked deterministically.
- Existing construction-review cases are preserved.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


def norm(v: Any) -> str:
    return "" if v is None else str(v).strip()


def upper(v: Any) -> str:
    return norm(v).upper().replace(" ", "_").replace("-", "_")


def read_jsonl(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def write_jsonl(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Any):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


CONSTRUCTION_TERMS = [
    "candidate rank",
    "candidate_rank",
    "selected rank",
    "selected_rank",
    "construction roi",
    "construction_roi",
    "target id",
    "target_id",
    "node id",
    "node_id",
    "bbox",
    "bounding box",
]


def common_question_checks(rec: dict) -> list[str]:
    q = norm(rec.get("refined_question") or rec.get("question"))
    reasons = []

    if not q:
        reasons.append("EMPTY_REFINED_QUESTION")

    low = q.lower()
    if any(x in low for x in CONSTRUCTION_TERMS):
        reasons.append("CONSTRUCTION_LANGUAGE_LEAK")

    if re.search(r"\b(?:agent|ego|map|frame):[0-9a-f]{8,}\b", low):
        reasons.append("HIDDEN_ID_LEAK")

    return reasons


def temporal_leakage_reasons(rec: dict) -> list[str]:
    q = norm(rec.get("refined_question"))
    low = q.lower()
    gold = upper(rec.get("reference_answer"))
    reasons = common_question_checks(rec)

    if "changed" not in low or "unchanged" not in low:
        reasons.append("TEMPORAL_CHOICES_NOT_EXPLICIT")

    if gold not in {"CHANGED", "UNCHANGED"}:
        reasons.append("TEMPORAL_REFERENCE_NOT_CANONICAL")
        return reasons

    # We permit neutral choice presentation:
    #   "CHANGED or UNCHANGED"
    #   "changes or remains unchanged"
    # We reject assertive statements that reveal one side before asking the choice.
    # Remove explicitly neutral choice phrases first.
    neutralized = low
    neutral_patterns = [
        r"\bchanged\s+or\s+unchanged\b",
        r"\bunchanged\s+or\s+changed\b",
        r"\bchanges?\s+or\s+remains?\s+unchanged\b",
        r"\bremains?\s+unchanged\s+or\s+changes?\b",
        r"\bis\s+(?:this|the|that|its|their|described)?\s*relation\s+changed\s+or\s+unchanged\b",
    ]
    for pat in neutral_patterns:
        neutralized = re.sub(pat, " NEUTRAL_CHOICE ", neutralized)

    # Strong answer assertions.
    changed_assertions = [
        r"\bchanges\s+(?:its|the|their|spatial|relative)\b",
        r"\bchanged\s+(?:its|the|their|spatial|relative)\b",
        r"\bhas\s+changed\b",
        r"\bbecomes?\s+(?:different|changed)\b",
    ]
    unchanged_assertions = [
        r"\bhas\s+the\s+same\s+(?:spatial\s+)?relation\b",
        r"\bmaintains?\s+the\s+same\s+(?:spatial\s+)?relation\b",
        r"\bremains?\s+in\s+the\s+same\s+(?:spatial\s+)?relation\b",
        r"\bdoes\s+not\s+change\b",
        r"\bremains?\s+unchanged\b",
    ]

    if gold == "CHANGED" and any(re.search(p, neutralized) for p in changed_assertions):
        reasons.append("ANSWER_LEAK_CHANGED_ASSERTION")
    if gold == "UNCHANGED" and any(re.search(p, neutralized) for p in unchanged_assertions):
        reasons.append("ANSWER_LEAK_UNCHANGED_ASSERTION")

    # If either assertion occurs, flag regardless of gold; that catches mislabeled phrasing too.
    if any(re.search(p, neutralized) for p in changed_assertions) and "ANSWER_LEAK_CHANGED_ASSERTION" not in reasons:
        reasons.append("ASSERTIVE_CHANGED_WORDING")
    if any(re.search(p, neutralized) for p in unchanged_assertions) and "ANSWER_LEAK_UNCHANGED_ASSERTION" not in reasons:
        reasons.append("ASSERTIVE_UNCHANGED_WORDING")

    return reasons


OBJECT_TERMS = [
    "pedestrian", "person", "motorcycle", "motorcyclist", "bicycle", "cyclist",
    "bus", "truck", "van", "suv", "sedan", "car", "vehicle",
]


def obvious_object_mentions(q: str) -> int:
    low = q.lower()
    # Ego is not a primary scene referent.
    low = re.sub(r"\bego vehicle\b", "", low)
    return sum(
        len(re.findall(rf"\b{re.escape(term)}\b", low))
        for term in OBJECT_TERMS
    )


def decision_reasons(rec: dict) -> list[str]:
    q = norm(rec.get("refined_question"))
    low = q.lower()
    reasons = common_question_checks(rec)

    for x in ["proceed", "slow", "stop", "defer"]:
        if x not in low:
            reasons.append("DECISION_CHOICES_NOT_EXPLICIT")
            break

    refs = rec.get("referents")
    n_refs = len(refs) if isinstance(refs, list) else 0
    if n_refs > 3:
        reasons.append("MORE_THAN_3_SERIALIZED_REFERENTS")
    if n_refs < 1:
        reasons.append("NO_SERIALIZED_PRIMARY_REFERENT")

    # Conservative final-text audit. If the text obviously enumerates >3
    # non-ego road users, it cannot be a <=3-primary-referent question.
    mentions = obvious_object_mentions(q)
    if mentions > 3:
        reasons.append("MORE_THAN_3_OBVIOUS_FINAL_TEXT_REFERENTS")

    if upper(rec.get("reference_answer")) != "UNRESOLVED":
        # Fine if a future calibrated label is present, but record it.
        pass

    return reasons


def spatial_reasons(rec: dict) -> list[str]:
    reasons = common_question_checks(rec)

    targets = rec.get("targets")
    if not isinstance(targets, list) or not targets:
        reasons.append("MISSING_SPATIAL_TARGET_PROVENANCE")

    # Construction output already passed the VLM/deterministic uniqueness gates.
    # Do not invent a second semantic judge here.
    return reasons


def audited_record(rec: dict, family_group: str, reasons: list[str]) -> dict:
    out = {
        "case_id": rec.get("case_id"),
        "question_family": rec.get("question_family"),
        "family_group": family_group,
        "refined_question": rec.get("refined_question"),
        "reference_answer": rec.get("reference_answer"),
        "audit_reasons": reasons,
        "stage48_status": "PASS" if not reasons else "NEEDS_HUMAN_REVIEW",
        "source_record": rec,
    }

    if family_group == "decision" and not reasons:
        out["stage48_status"] = "QUESTION_CANDIDATE_PENDING_DECISION_LABEL"

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    sp_dir = root / "driveanswer_question_refinement_v46j"
    td_dir = root / "driveanswer_stage47f_grounded_questions"

    out_dir = root / "driveanswer_stage48_question_freeze"
    out_dir.mkdir(parents=True, exist_ok=True)

    spatial_accepted = read_jsonl(sp_dir / "accepted_refined_questions.jsonl")
    spatial_existing_review = read_jsonl(sp_dir / "needs_human_question_review.jsonl")

    temporal_accepted = read_jsonl(td_dir / "temporal_relation_accepted.jsonl")
    temporal_existing_review = read_jsonl(td_dir / "temporal_relation_needs_review.jsonl")

    decision_accepted = read_jsonl(td_dir / "decision_accepted.jsonl")
    decision_existing_review = read_jsonl(td_dir / "decision_needs_review.jsonl")

    audited = []
    spatial_pass = []
    temporal_pass = []
    decision_pass = []
    review = []

    for rec in spatial_accepted:
        a = audited_record(rec, "spatial", spatial_reasons(rec))
        audited.append(a)
        (spatial_pass if a["stage48_status"] == "PASS" else review).append(a)

    for rec in temporal_accepted:
        a = audited_record(rec, "temporal", temporal_leakage_reasons(rec))
        audited.append(a)
        (temporal_pass if a["stage48_status"] == "PASS" else review).append(a)

    for rec in decision_accepted:
        a = audited_record(rec, "decision", decision_reasons(rec))
        audited.append(a)
        if a["stage48_status"] == "QUESTION_CANDIDATE_PENDING_DECISION_LABEL":
            decision_pass.append(a)
        else:
            review.append(a)

    # Preserve original construction-review pools exactly, with provenance.
    for group, rows in [
        ("spatial", spatial_existing_review),
        ("temporal", temporal_existing_review),
        ("decision", decision_existing_review),
    ]:
        for rec in rows:
            review.append({
                "case_id": rec.get("case_id"),
                "question_family": rec.get("question_family"),
                "family_group": group,
                "refined_question": rec.get("refined_question"),
                "reference_answer": rec.get("reference_answer"),
                "audit_reasons": ["UPSTREAM_CONSTRUCTION_REVIEW"],
                "stage48_status": "NEEDS_HUMAN_REVIEW",
                "source_record": rec,
            })

    write_jsonl(out_dir / "spatial_gold_candidates.jsonl", spatial_pass)
    write_jsonl(out_dir / "temporal_gold_candidates.jsonl", temporal_pass)
    write_jsonl(out_dir / "decision_question_candidates.jsonl", decision_pass)
    write_jsonl(out_dir / "needs_human_review.jsonl", review)
    write_jsonl(out_dir / "audit_all.jsonl", audited)

    reason_counts = Counter()
    for x in review:
        reason_counts.update(x.get("audit_reasons") or [])

    summary = {
        "inputs": {
            "spatial_accepted_from_46j": len(spatial_accepted),
            "temporal_accepted_from_47f": len(temporal_accepted),
            "decision_accepted_from_47f": len(decision_accepted),
            "upstream_review_records": (
                len(spatial_existing_review)
                + len(temporal_existing_review)
                + len(decision_existing_review)
            ),
        },
        "stage48": {
            "spatial_gold_candidates": len(spatial_pass),
            "temporal_gold_candidates": len(temporal_pass),
            "decision_question_candidates_pending_gold_label": len(decision_pass),
            "total_needs_human_review_including_upstream": len(review),
            "audit_reason_counts": dict(reason_counts),
        },
        "policy": {
            "uses_vlm": False,
            "decision_unresolved_promoted_to_gold": False,
            "visibility_used_as_sufficiency": False,
            "answer_leaking_temporal_wording_allowed": False,
            "max_primary_decision_referents": 3,
            "question_generation_frozen_after_this_audit": True,
        },
    }

    write_json(out_dir / "stage48_summary.json", summary)

    print(json.dumps(summary, indent=2))
    print("Wrote:", out_dir)


if __name__ == "__main__":
    main()
