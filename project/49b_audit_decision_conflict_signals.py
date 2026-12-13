#!/usr/bin/env python3
"""
49b_audit_decision_conflict_signals.py

DriveAnswer Stage 49B
---------------------
Sanity-audits Stage-49A privileged decision evidence before assigning
PROCEED / SLOW / STOP / DEFER.

Why this stage exists:
The raw 49A longitudinal TTC is mathematically valid only for agents whose
motion is meaningfully aligned with the ego corridor. Side/crossing agents can
produce extremely small longitudinal TTC values even when longitudinal TTC is
not the right conflict measure.

49B therefore computes two safer, interpretable signals:
1. corridor-gated longitudinal TTC
2. 2-D closest-point-of-approach (CPA): time-to-CPA and distance-at-CPA

NO final driving labels are assigned here.

Outputs:
  driveanswer_stage49b_decision_signal_audit/
    audited_decision_evidence.jsonl
    decision_signal_summary.csv
    stage49b_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict]:
    out = []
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
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def finite(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def q(vals, p):
    vals = sorted(float(v) for v in vals if finite(v))
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * p
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    a = pos - lo
    return vals[lo] * (1 - a) + vals[hi] * a


def cpa(x, y, vx, vy, horizon=6.0):
    """
    Constant-relative-velocity closest point of approach in ego coordinates.
    Returns (t_cpa, d_cpa). Only future CPA within horizon is reported.
    """
    if not all(finite(v) for v in [x, y, vx, vy]):
        return None, None

    vv = vx * vx + vy * vy
    if vv < 1e-6:
        return None, None

    t = -((x * vx) + (y * vy)) / vv
    if t < 0.0 or t > horizon:
        return None, None

    xc = x + vx * t
    yc = y + vy * t
    d = math.hypot(xc, yc)
    return float(t), float(d)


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
        / "driveanswer_stage49a_decision_evidence"
        / "decision_evidence.jsonl"
    )
    if not inp.exists():
        raise SystemExit(f"Missing {inp}")

    out_dir = root / "driveanswer_stage49b_decision_signal_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(inp)
    audited = []
    summary_rows = []

    all_raw_ttc = []
    all_gated_ttc = []
    all_cpa_t = []
    all_cpa_d = []

    implausibly_tiny_raw = 0
    cases_with_gated_ttc = 0
    cases_with_cpa_under_3m = 0
    cases_with_cpa_under_5m = 0

    for i, rec in enumerate(rows, 1):
        agents = rec.get("agents") if isinstance(rec.get("agents"), list) else []

        case_gated_ttc = []
        case_cpa = []

        for a in agents:
            x = a.get("decision_rel_x_m")
            y = a.get("decision_rel_y_m")
            vx = a.get("decision_rel_vx_mps")
            vy = a.get("decision_rel_vy_mps")
            raw_ttc = a.get("longitudinal_ttc_s")

            if finite(raw_ttc):
                all_raw_ttc.append(raw_ttc)
                if raw_ttc < 0.25:
                    implausibly_tiny_raw += 1

            # Longitudinal TTC is only meaningful when the object is already
            # close to the ego corridor and ahead of ego.
            gated_ttc = None
            if (
                finite(raw_ttc)
                and finite(x)
                and finite(y)
                and 0.0 < x <= 50.0
                and abs(y) <= 3.5
            ):
                gated_ttc = float(raw_ttc)
                case_gated_ttc.append(gated_ttc)
                all_gated_ttc.append(gated_ttc)

            t_cpa, d_cpa = cpa(x, y, vx, vy, horizon=6.0)
            if t_cpa is not None and d_cpa is not None:
                case_cpa.append((t_cpa, d_cpa))
                all_cpa_t.append(t_cpa)
                all_cpa_d.append(d_cpa)

            a["corridor_gated_longitudinal_ttc_s"] = gated_ttc
            a["time_to_cpa_s"] = t_cpa
            a["distance_at_cpa_m"] = d_cpa

        min_gated_ttc = min(case_gated_ttc) if case_gated_ttc else None

        min_cpa_d = None
        t_at_min_cpa = None
        if case_cpa:
            t_at_min_cpa, min_cpa_d = min(case_cpa, key=lambda z: z[1])

        if min_gated_ttc is not None:
            cases_with_gated_ttc += 1
        if min_cpa_d is not None and min_cpa_d <= 3.0:
            cases_with_cpa_under_3m += 1
        if min_cpa_d is not None and min_cpa_d <= 5.0:
            cases_with_cpa_under_5m += 1

        rec["min_corridor_gated_longitudinal_ttc_s"] = min_gated_ttc
        rec["min_distance_at_cpa_m"] = min_cpa_d
        rec["time_at_min_distance_cpa_s"] = t_at_min_cpa
        rec["stage49b_status"] = "SIGNALS_AUDITED"
        rec["automatic_label_assigned"] = False
        audited.append(rec)

        summary_rows.append({
            "case_id": rec.get("case_id"),
            "decision_ego_speed_mps": rec.get("decision_ego_speed_mps"),
            "num_in_forward_corridor_now": rec.get("num_in_forward_corridor_now"),
            "num_predicted_corridor_entries": rec.get("num_predicted_corridor_entries"),
            "raw_min_longitudinal_ttc_s": rec.get("min_longitudinal_ttc_s"),
            "min_corridor_gated_longitudinal_ttc_s": min_gated_ttc,
            "min_predicted_corridor_time_s": rec.get("min_predicted_corridor_time_s"),
            "min_distance_at_cpa_m": min_cpa_d,
            "time_at_min_distance_cpa_s": t_at_min_cpa,
            "refined_question": rec.get("refined_question"),
        })

        print(
            f"[{i}/{len(rows)}] {rec.get('case_id')} "
            f"raw_ttc={rec.get('min_longitudinal_ttc_s')} "
            f"gated_ttc={min_gated_ttc} "
            f"cpa_d={min_cpa_d} "
            f"cpa_t={t_at_min_cpa}"
        )

    write_jsonl(out_dir / "audited_decision_evidence.jsonl", audited)

    fields = list(summary_rows[0].keys()) if summary_rows else []
    with (out_dir / "decision_signal_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary_rows)

    summary = {
        "input_cases": len(rows),
        "cases_with_corridor_gated_longitudinal_ttc": cases_with_gated_ttc,
        "cases_with_future_cpa_distance_le_3m": cases_with_cpa_under_3m,
        "cases_with_future_cpa_distance_le_5m": cases_with_cpa_under_5m,
        "raw_ttc_values_below_0_25s": implausibly_tiny_raw,
        "distributions": {
            "raw_longitudinal_ttc_s": {
                "n": len(all_raw_ttc),
                "p10": q(all_raw_ttc, 0.10),
                "p25": q(all_raw_ttc, 0.25),
                "median": q(all_raw_ttc, 0.50),
                "p75": q(all_raw_ttc, 0.75),
                "p90": q(all_raw_ttc, 0.90),
            },
            "corridor_gated_longitudinal_ttc_s": {
                "n": len(all_gated_ttc),
                "p10": q(all_gated_ttc, 0.10),
                "p25": q(all_gated_ttc, 0.25),
                "median": q(all_gated_ttc, 0.50),
                "p75": q(all_gated_ttc, 0.75),
                "p90": q(all_gated_ttc, 0.90),
            },
            "future_cpa_distance_m": {
                "n": len(all_cpa_d),
                "p10": q(all_cpa_d, 0.10),
                "p25": q(all_cpa_d, 0.25),
                "median": q(all_cpa_d, 0.50),
                "p75": q(all_cpa_d, 0.75),
                "p90": q(all_cpa_d, 0.90),
            },
            "future_cpa_time_s": {
                "n": len(all_cpa_t),
                "p10": q(all_cpa_t, 0.10),
                "p25": q(all_cpa_t, 0.25),
                "median": q(all_cpa_t, 0.50),
                "p75": q(all_cpa_t, 0.75),
                "p90": q(all_cpa_t, 0.90),
            },
        },
        "policy": {
            "final_labels_assigned": False,
            "raw_longitudinal_ttc_used_without_corridor_gate": False,
            "cpa_horizon_s": 6.0,
            "longitudinal_ttc_corridor_half_width_m": 3.5,
            "qwen_used": False,
        },
    }

    write_json(out_dir / "stage49b_summary.json", summary)

    print("\n=== STAGE 49B SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("Wrote:", out_dir)


if __name__ == "__main__":
    main()
