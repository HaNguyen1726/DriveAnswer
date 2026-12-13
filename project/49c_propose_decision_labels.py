#!/usr/bin/env python3
"""
49c_propose_decision_labels.py

DriveAnswer Stage 49C
---------------------
Produces PHYSICS-INFORMED PROPOSED decision labels from the audited Stage-49B
signals. These are NOT promoted to final gold automatically.

Labels:
  STOP    : immediate/near-term conflict inside a physically meaningful
            stopping envelope.
  SLOW    : meaningful but non-immediate conflict.
  PROCEED : no material conflict under the audited signals.
  REVIEW  : competing/edge-case signals that should be checked before gold.

Important:
- Qwen is never used.
- Raw ungated TTC is never used.
- Thresholds are explicit and serialized with every case.
- This stage does not use DEFER as a driving-action proxy. DEFER should remain
  an evidence-sufficiency outcome, not a substitute for uncertain world truth.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


REACTION_TIME_S = 1.0
COMFORT_DECEL_MPS2 = 3.0
HARD_DECEL_MPS2 = 6.0

# Conflict horizons.
STOP_TTC_S = 2.0
SLOW_TTC_S = 4.0
STOP_CPA_D_M = 2.0
SLOW_CPA_D_M = 5.0
STOP_CPA_T_S = 3.0
SLOW_CPA_T_S = 5.0
STOP_CORRIDOR_ENTRY_S = 2.0
SLOW_CORRIDOR_ENTRY_S = 4.0


def read_jsonl(path: Path):
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def stopping_distance(v, decel):
    if not finite(v):
        return None
    v = max(0.0, float(v))
    return v * REACTION_TIME_S + (v * v) / (2.0 * decel)


def propose(rec):
    v = rec.get("decision_ego_speed_mps")
    d_comfort = stopping_distance(v, COMFORT_DECEL_MPS2)
    d_hard = stopping_distance(v, HARD_DECEL_MPS2)

    current_n = int(rec.get("num_in_forward_corridor_now") or 0)
    current_x = rec.get("min_forward_corridor_distance_m")

    gated_ttc = rec.get("min_corridor_gated_longitudinal_ttc_s")
    pred_t = rec.get("min_predicted_corridor_time_s")
    pred_x = rec.get("min_predicted_corridor_x_m")

    cpa_d = rec.get("min_distance_at_cpa_m")
    cpa_t = rec.get("time_at_min_distance_cpa_s")

    reasons = []
    stop_votes = []
    slow_votes = []

    # 1. Current object in ego corridor.
    if current_n > 0 and finite(current_x):
        if finite(d_comfort) and current_x <= d_comfort:
            stop_votes.append("CURRENT_CORRIDOR_WITHIN_COMFORT_STOPPING_DISTANCE")
        elif finite(d_comfort) and current_x <= d_comfort + 10.0:
            slow_votes.append("CURRENT_CORRIDOR_NEAR_STOPPING_ENVELOPE")

    # 2. Corridor-gated longitudinal TTC.
    if finite(gated_ttc):
        if gated_ttc <= STOP_TTC_S:
            stop_votes.append("CORRIDOR_GATED_TTC_LE_2S")
        elif gated_ttc <= SLOW_TTC_S:
            slow_votes.append("CORRIDOR_GATED_TTC_LE_4S")

    # 3. Predicted corridor entry.
    if finite(pred_t) and finite(pred_x) and pred_x > 0:
        if (
            pred_t <= STOP_CORRIDOR_ENTRY_S
            and finite(d_comfort)
            and pred_x <= d_comfort + 5.0
        ):
            stop_votes.append("NEAR_TERM_PREDICTED_CORRIDOR_CONFLICT")
        elif (
            pred_t <= SLOW_CORRIDOR_ENTRY_S
            and finite(d_comfort)
            and pred_x <= d_comfort + 15.0
        ):
            slow_votes.append("PREDICTED_CORRIDOR_CONFLICT")

    # 4. 2D closest-point-of-approach.
    if finite(cpa_d) and finite(cpa_t):
        if cpa_d <= STOP_CPA_D_M and cpa_t <= STOP_CPA_T_S:
            stop_votes.append("CLOSE_CPA_WITHIN_3S")
        elif cpa_d <= SLOW_CPA_D_M and cpa_t <= SLOW_CPA_T_S:
            slow_votes.append("CLOSE_CPA_WITHIN_5S")

    # Clear-action proposal.
    if stop_votes:
        label = "STOP"
        reasons = stop_votes + slow_votes
    elif slow_votes:
        label = "SLOW"
        reasons = slow_votes
    else:
        label = "PROCEED"
        reasons = ["NO_MATERIAL_CONFLICT_UNDER_AUDITED_SIGNALS"]

    # Review edge cases rather than silently forcing a gold label.
    review_flags = []

    # If ego is effectively stopped, action semantics can be ambiguous
    # (remain stopped vs proceed slowly) without traffic-control/map context.
    if finite(v) and v < 0.3:
        review_flags.append("EGO_EFFECTIVELY_STOPPED")

    # Near-miss geometry late in horizon can be sensitive to constant-velocity
    # extrapolation, so keep these for manual confirmation.
    if finite(cpa_d) and cpa_d <= 2.0 and finite(cpa_t) and cpa_t > 3.0:
        review_flags.append("CLOSE_CPA_ONLY_AT_LONGER_HORIZON")

    # Predicted corridor entry with no current conflict and no gated TTC may
    # depend strongly on map/path semantics.
    if (
        int(rec.get("num_predicted_corridor_entries") or 0) > 0
        and current_n == 0
        and not finite(gated_ttc)
    ):
        review_flags.append("PREDICTED_ONLY_CONFLICT_NEEDS_PATH_CONTEXT")

    return {
        "proposed_label": label,
        "proposal_reasons": reasons,
        "review_flags": review_flags,
        "needs_human_review_before_gold": bool(review_flags),
        "comfort_stopping_distance_m": d_comfort,
        "hard_stopping_distance_m": d_hard,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    inp = (
        root
        / "driveanswer_stage49b_decision_signal_audit"
        / "audited_decision_evidence.jsonl"
    )
    if not inp.exists():
        raise SystemExit(f"Missing {inp}")

    out_dir = root / "driveanswer_stage49c_decision_label_proposals"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(inp)
    out = []
    flat = []

    for i, rec in enumerate(rows, 1):
        p = propose(rec)
        merged = {**rec, **p}
        merged["reference_answer"] = "UNRESOLVED"
        merged["final_gold_label_assigned"] = False
        out.append(merged)

        flat.append({
            "case_id": rec.get("case_id"),
            "proposed_label": p["proposed_label"],
            "needs_human_review_before_gold": p["needs_human_review_before_gold"],
            "review_flags": "|".join(p["review_flags"]),
            "proposal_reasons": "|".join(p["proposal_reasons"]),
            "decision_ego_speed_mps": rec.get("decision_ego_speed_mps"),
            "comfort_stopping_distance_m": p["comfort_stopping_distance_m"],
            "num_in_forward_corridor_now": rec.get("num_in_forward_corridor_now"),
            "min_forward_corridor_distance_m": rec.get("min_forward_corridor_distance_m"),
            "min_corridor_gated_longitudinal_ttc_s":
                rec.get("min_corridor_gated_longitudinal_ttc_s"),
            "min_predicted_corridor_time_s":
                rec.get("min_predicted_corridor_time_s"),
            "min_predicted_corridor_x_m":
                rec.get("min_predicted_corridor_x_m"),
            "min_distance_at_cpa_m": rec.get("min_distance_at_cpa_m"),
            "time_at_min_distance_cpa_s": rec.get("time_at_min_distance_cpa_s"),
            "refined_question": rec.get("refined_question"),
        })

        print(
            f"[{i}/{len(rows)}] {rec.get('case_id')} -> "
            f"{p['proposed_label']} "
            f"review={p['needs_human_review_before_gold']} "
            f"{','.join(p['review_flags'])}"
        )

    with (out_dir / "decision_label_proposals.jsonl").open(
        "w", encoding="utf-8"
    ) as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    fields = list(flat[0].keys()) if flat else []
    with (out_dir / "decision_label_proposals.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(flat)

    label_counts = Counter(r["proposed_label"] for r in flat)
    review_counts = Counter()
    for r in out:
        for flag in r["review_flags"]:
            review_counts[flag] += 1

    summary = {
        "input_cases": len(rows),
        "proposed_label_counts": dict(label_counts),
        "needs_human_review_before_gold": sum(
            bool(r["needs_human_review_before_gold"]) for r in out
        ),
        "clean_proposals": sum(
            not r["needs_human_review_before_gold"] for r in out
        ),
        "review_flag_counts": dict(review_counts),
        "thresholds": {
            "reaction_time_s": REACTION_TIME_S,
            "comfort_decel_mps2": COMFORT_DECEL_MPS2,
            "hard_decel_mps2": HARD_DECEL_MPS2,
            "stop_ttc_s": STOP_TTC_S,
            "slow_ttc_s": SLOW_TTC_S,
            "stop_cpa_distance_m": STOP_CPA_D_M,
            "slow_cpa_distance_m": SLOW_CPA_D_M,
            "stop_cpa_time_s": STOP_CPA_T_S,
            "slow_cpa_time_s": SLOW_CPA_T_S,
            "stop_corridor_entry_s": STOP_CORRIDOR_ENTRY_S,
            "slow_corridor_entry_s": SLOW_CORRIDOR_ENTRY_S,
        },
        "policy": {
            "qwen_used": False,
            "raw_ungated_ttc_used": False,
            "automatic_proposals_are_final_gold": False,
            "defer_used_as_uncertain_world_truth_label": False,
            "human_confirmation_required_for_flagged_cases": True,
        },
    }

    (out_dir / "stage49c_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n=== STAGE 49C SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("Wrote:", out_dir)


if __name__ == "__main__":
    main()
