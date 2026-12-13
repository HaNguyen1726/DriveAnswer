#!/usr/bin/env python3

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

CALIBRATION_DIR = (
    PROJECT_ROOT
    / "DriveAnswer_Layer3_Visibility_Audit"
    / "visibility_risk_calibration"
)

INPUT_JSONL = (
    CALIBRATION_DIR
    / "audit_risk_evaluation_grouped.jsonl"
)

OUTPUT_SEARCH = (
    CALIBRATION_DIR
    / "optimized_visibility_policy_search.json"
)

OUTPUT_ROWS = (
    CALIBRATION_DIR
    / "audit_risk_evaluation_optimized.jsonl"
)

OUTPUT_SUMMARY = (
    CALIBRATION_DIR
    / "optimized_visibility_policy_summary.json"
)


FEATURES = [
    "severe_small",
    "moderate_small",
    "blur_risk",
    "low_contrast_risk",
    "difficult_illumination",
    "weak_dataset_support",
    "geometric_risk",
]

# Search small, interpretable integer weights.
WEIGHT_OPTIONS = {
    "severe_small": [0, 1, 2, 3],
    "moderate_small": [0, 1],
    "blur_risk": [0, 1, 2],
    "low_contrast_risk": [0, 1, 2],
    "difficult_illumination": [0, 1, 2],
    "weak_dataset_support": [0, 1, 2],
    "geometric_risk": [0, 1, 2],
}

INTERACTION_WEIGHT_OPTIONS = [0, 1, 2]

MIN_THRESHOLD = 2
MAX_THRESHOLD = 10


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(path)

    rows = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON at {path}:{line_number}: {exc}"
                ) from exc

    return rows


def save_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )


def comparable_rows(rows: list[dict]) -> list[dict]:
    return [
        row
        for row in rows
        if row.get("human_visibility")
        and row.get("automatic_visibility")
    ]


def feature_value(row: dict, feature: str) -> int:
    groups = row.get("risk_groups") or {}
    return int(bool(groups.get(feature)))


def calculate_score(
    row: dict,
    weights: dict[str, int],
    interaction_weight: int,
) -> tuple[int, list[dict]]:
    score = 0
    reasons = []

    for feature in FEATURES:
        active = bool(
            (row.get("risk_groups") or {}).get(feature)
        )

        weight = weights[feature]

        if active and weight > 0:
            score += weight
            reasons.append({
                "feature": feature,
                "points": weight,
            })

    groups = row.get("risk_groups") or {}

    quality_count = sum([
        bool(groups.get("blur_risk")),
        bool(groups.get("low_contrast_risk")),
        bool(groups.get("difficult_illumination")),
    ])

    # More selective interaction than Script 23:
    # severe smallness must occur with at least one quality problem.
    small_quality_interaction = (
        bool(groups.get("severe_small"))
        and quality_count >= 1
    )

    if (
        small_quality_interaction
        and interaction_weight > 0
    ):
        score += interaction_weight
        reasons.append({
            "feature": "small_quality_interaction",
            "points": interaction_weight,
            "quality_group_count": quality_count,
        })

    return score, reasons


def evaluate_policy(
    rows: list[dict],
    weights: dict[str, int],
    interaction_weight: int,
    threshold: int,
) -> dict:
    high_risk = [
        row
        for row in rows
        if row.get("high_risk_visibility_failure")
    ]

    non_high_risk = [
        row
        for row in rows
        if not row.get("high_risk_visibility_failure")
    ]

    scored = []

    for row in rows:
        score, _ = calculate_score(
            row,
            weights,
            interaction_weight,
        )

        scored.append({
            "audit_id": row["audit_id"],
            "score": score,
            "flagged": score >= threshold,
            "high_risk": bool(
                row.get("high_risk_visibility_failure")
            ),
        })

    flagged = [
        item
        for item in scored
        if item["flagged"]
    ]

    flagged_high_risk = [
        item
        for item in scored
        if item["flagged"] and item["high_risk"]
    ]

    missed_high_risk = [
        item
        for item in scored
        if not item["flagged"] and item["high_risk"]
    ]

    false_flags = [
        item
        for item in scored
        if item["flagged"] and not item["high_risk"]
    ]

    recall = (
        len(flagged_high_risk) / len(high_risk)
        if high_risk
        else 0.0
    )

    review_rate = (
        len(flagged) / len(rows)
        if rows
        else 0.0
    )

    false_flag_rate = (
        len(false_flags) / len(non_high_risk)
        if non_high_risk
        else 0.0
    )

    nonzero_weight_count = sum(
        weight > 0
        for weight in weights.values()
    ) + int(interaction_weight > 0)

    total_weight = (
        sum(weights.values())
        + interaction_weight
    )

    return {
        "weights": weights,
        "interaction_weight": interaction_weight,
        "threshold": threshold,
        "high_risk_count": len(high_risk),
        "high_risk_flagged_count":
            len(flagged_high_risk),
        "high_risk_missed_count":
            len(missed_high_risk),
        "high_risk_recall": recall,
        "manual_review_count": len(flagged),
        "manual_review_rate": review_rate,
        "false_flag_count": len(false_flags),
        "false_flag_rate": false_flag_rate,
        "nonzero_weight_count": nonzero_weight_count,
        "total_weight": total_weight,
        "flagged_high_risk_audit_ids": [
            item["audit_id"]
            for item in flagged_high_risk
        ],
        "missed_high_risk_audit_ids": [
            item["audit_id"]
            for item in missed_high_risk
        ],
        "false_flag_audit_ids": [
            item["audit_id"]
            for item in false_flags
        ],
        "all_flagged_audit_ids": [
            item["audit_id"]
            for item in flagged
        ],
    }


def policy_sort_key(policy: dict):
    """
    Primary requirement: retain all high-risk cases.

    Among equal-recall policies:
    1. minimize false flags;
    2. minimize total review count;
    3. minimize number of active terms;
    4. minimize total weight;
    5. prefer a higher threshold.
    """
    return (
        -policy["high_risk_recall"],
        policy["false_flag_count"],
        policy["manual_review_count"],
        policy["nonzero_weight_count"],
        policy["total_weight"],
        -policy["threshold"],
    )


def optimize(rows: list[dict]) -> list[dict]:
    feature_names = list(WEIGHT_OPTIONS)

    weight_spaces = [
        WEIGHT_OPTIONS[name]
        for name in feature_names
    ]

    candidates = []
    tested = 0

    for values in itertools.product(*weight_spaces):
        weights = dict(
            zip(feature_names, values)
        )

        if sum(weights.values()) == 0:
            continue

        for interaction_weight in INTERACTION_WEIGHT_OPTIONS:
            maximum_possible_score = (
                sum(weights.values())
                + interaction_weight
            )

            upper_threshold = min(
                MAX_THRESHOLD,
                maximum_possible_score,
            )

            for threshold in range(
                MIN_THRESHOLD,
                upper_threshold + 1,
            ):
                result = evaluate_policy(
                    rows,
                    weights,
                    interaction_weight,
                    threshold,
                )

                tested += 1

                # Retain only policies that catch all seven.
                if result["high_risk_recall"] == 1.0:
                    candidates.append(result)

        if tested % 100000 == 0:
            print(
                "Policies tested:",
                tested,
                "perfect-recall policies:",
                len(candidates),
            )

    candidates.sort(key=policy_sort_key)

    print("Total policies tested:", tested)
    print(
        "Perfect-recall policies:",
        len(candidates),
    )

    return candidates


def leave_one_high_risk_out_stability(
    rows: list[dict],
    policy: dict,
) -> dict:
    """
    Reports each high-risk case's score and margin above/below threshold.

    This does not retrain the rule and is not a true held-out estimate,
    but it identifies cases barely captured by the selected policy.
    """
    results = {}

    for row in rows:
        if not row.get("high_risk_visibility_failure"):
            continue

        score, reasons = calculate_score(
            row,
            policy["weights"],
            policy["interaction_weight"],
        )

        results[row["audit_id"]] = {
            "score": score,
            "threshold": policy["threshold"],
            "margin": score - policy["threshold"],
            "flagged": score >= policy["threshold"],
            "reasons": reasons,
        }

    return results


def apply_policy(
    rows: list[dict],
    policy: dict,
) -> list[dict]:
    output = []

    for row in rows:
        updated = dict(row)

        score, reasons = calculate_score(
            updated,
            policy["weights"],
            policy["interaction_weight"],
        )

        updated["optimized_risk_score"] = score
        updated["optimized_risk_reasons"] = reasons
        updated["optimized_manual_review_required"] = (
            score >= policy["threshold"]
        )
        updated["optimized_policy_threshold"] = (
            policy["threshold"]
        )

        output.append(updated)

    return output


def summarize_flagged_features(
    rows: list[dict],
) -> dict:
    counts = Counter()

    for row in rows:
        if not row.get(
            "optimized_manual_review_required"
        ):
            continue

        for reason in row.get(
            "optimized_risk_reasons",
            [],
        ):
            counts[reason["feature"]] += 1

    return dict(counts.most_common())


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_JSONL,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=25,
    )

    args = parser.parse_args()

    rows = comparable_rows(
        load_jsonl(args.input)
    )

    print("Comparable observations:", len(rows))
    print(
        "High-risk observations:",
        sum(
            bool(
                row.get(
                    "high_risk_visibility_failure"
                )
            )
            for row in rows
        ),
    )

    policies = optimize(rows)

    if not policies:
        raise RuntimeError(
            "No tested policy achieved 100% high-risk recall."
        )

    best = policies[0]

    optimized_rows = apply_policy(
        rows,
        best,
    )

    save_jsonl(
        OUTPUT_ROWS,
        optimized_rows,
    )

    search_payload = {
        "objective": (
            "Preserve 100% recall on the seven "
            "high-risk visibility failures, then "
            "minimize false flags and manual review."
        ),
        "warning": (
            "The policy is tuned and evaluated on the "
            "same 104-case audit set. Results are "
            "development-set estimates and require "
            "validation on additional reviewed cases."
        ),
        "tested_feature_weights":
            WEIGHT_OPTIONS,
        "tested_interaction_weights":
            INTERACTION_WEIGHT_OPTIONS,
        "tested_threshold_range": [
            MIN_THRESHOLD,
            MAX_THRESHOLD,
        ],
        "perfect_recall_policy_count":
            len(policies),
        "best_policy": best,
        "top_policies":
            policies[:args.top_k],
    }

    OUTPUT_SEARCH.write_text(
        json.dumps(
            search_payload,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    summary = {
        "selected_policy": best,
        "high_risk_case_stability":
            leave_one_high_risk_out_stability(
                rows,
                best,
            ),
        "flagged_feature_counts":
            summarize_flagged_features(
                optimized_rows
            ),
        "comparison_with_previous_policy": {
            "previous_manual_review_count": 44,
            "previous_manual_review_rate":
                44 / 104,
            "previous_false_flag_count": 37,
            "previous_high_risk_recall": 1.0,
            "optimized_manual_review_count":
                best["manual_review_count"],
            "optimized_manual_review_rate":
                best["manual_review_rate"],
            "optimized_false_flag_count":
                best["false_flag_count"],
            "optimized_high_risk_recall":
                best["high_risk_recall"],
            "manual_reviews_removed":
                44
                - best["manual_review_count"],
            "false_flags_removed":
                37
                - best["false_flag_count"],
        },
        "important_limitation": (
            "This is an exploratory policy fitted to "
            "the same 104 audited observations. Freeze "
            "the selected policy and test it on a new "
            "human-reviewed sample before treating the "
            "rates as benchmark estimates."
        ),
    }

    OUTPUT_SUMMARY.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print()
    print("Best policy:")
    print(
        json.dumps(
            best,
            indent=2,
        )
    )

    print()
    print("Wrote:")
    print(OUTPUT_SEARCH)
    print(OUTPUT_ROWS)
    print(OUTPUT_SUMMARY)


if __name__ == "__main__":
    main()
