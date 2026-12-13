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
    / "false_answerable_policy_search.json"
)

OUTPUT_ROWS = (
    CALIBRATION_DIR
    / "audit_risk_evaluation_false_answerable_optimized.jsonl"
)

OUTPUT_SUMMARY = (
    CALIBRATION_DIR
    / "false_answerable_policy_summary.json"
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

ANSWERABLE_AUTOMATIC_LABELS = {
    "VISIBLE",
    "PARTIALLY_VISIBLE",
}

UNAVAILABLE_HUMAN_LABELS = {
    "NOT_VISIBLE",
    "OUT_OF_VIEW",
}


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
                    f"Invalid JSON at "
                    f"{path}:{line_number}: {exc}"
                ) from exc

    return rows


def save_jsonl(
    path: Path,
    rows: list[dict],
) -> None:
    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for row in rows:
            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )


def comparable_rows(
    rows: list[dict],
) -> list[dict]:
    return [
        row
        for row in rows
        if (
            row.get("human_visibility")
            and row.get(
                "automatic_visibility"
            )
        )
    ]


def automatic_is_answerable(
    row: dict,
) -> bool:
    return (
        row.get(
            "automatic_visibility"
        )
        in ANSWERABLE_AUTOMATIC_LABELS
    )


def is_false_answerable(
    row: dict,
) -> bool:
    return (
        row.get(
            "human_visibility"
        )
        in UNAVAILABLE_HUMAN_LABELS
        and automatic_is_answerable(row)
    )


def calculate_score(
    row: dict,
    weights: dict[str, int],
    interaction_weight: int,
) -> tuple[int, list[dict]]:
    groups = row.get(
        "risk_groups"
    ) or {}

    score = 0
    reasons = []

    for feature in FEATURES:
        active = bool(
            groups.get(feature)
        )

        weight = weights[feature]

        if active and weight > 0:
            score += weight

            reasons.append({
                "feature": feature,
                "points": weight,
            })

    quality_group_count = sum([
        bool(
            groups.get("blur_risk")
        ),
        bool(
            groups.get(
                "low_contrast_risk"
            )
        ),
        bool(
            groups.get(
                "difficult_illumination"
            )
        ),
    ])

    small_quality_interaction = (
        bool(
            groups.get(
                "severe_small"
            )
        )
        and quality_group_count >= 1
    )

    if (
        small_quality_interaction
        and interaction_weight > 0
    ):
        score += interaction_weight

        reasons.append({
            "feature":
                "small_quality_interaction",
            "points":
                interaction_weight,
            "quality_group_count":
                quality_group_count,
        })

    return score, reasons


def evaluate_policy(
    rows: list[dict],
    weights: dict[str, int],
    interaction_weight: int,
    threshold: int,
) -> dict:
    automatic_answerable_rows = [
        row
        for row in rows
        if automatic_is_answerable(row)
    ]

    false_answerable_rows = [
        row
        for row in automatic_answerable_rows
        if is_false_answerable(row)
    ]

    non_false_answerable_rows = [
        row
        for row in automatic_answerable_rows
        if not is_false_answerable(row)
    ]

    scored = []

    for row in rows:
        score, _ = calculate_score(
            row,
            weights,
            interaction_weight,
        )

        eligible_for_review = (
            automatic_is_answerable(row)
        )

        flagged = (
            eligible_for_review
            and score >= threshold
        )

        scored.append({
            "audit_id":
                row["audit_id"],
            "score":
                score,
            "eligible_for_review":
                eligible_for_review,
            "flagged":
                flagged,
            "false_answerable":
                is_false_answerable(row),
        })

    flagged = [
        item
        for item in scored
        if item["flagged"]
    ]

    flagged_false_answerable = [
        item
        for item in flagged
        if item["false_answerable"]
    ]

    missed_false_answerable = [
        item
        for item in scored
        if (
            item["false_answerable"]
            and not item["flagged"]
        )
    ]

    false_flags = [
        item
        for item in flagged
        if not item[
            "false_answerable"
        ]
    ]

    false_answerable_recall = (
        len(flagged_false_answerable)
        / len(false_answerable_rows)
        if false_answerable_rows
        else 0.0
    )

    review_rate_over_all = (
        len(flagged) / len(rows)
        if rows
        else 0.0
    )

    review_rate_over_answerable = (
        len(flagged)
        / len(
            automatic_answerable_rows
        )
        if automatic_answerable_rows
        else 0.0
    )

    false_flag_rate = (
        len(false_flags)
        / len(
            non_false_answerable_rows
        )
        if non_false_answerable_rows
        else 0.0
    )

    nonzero_weight_count = (
        sum(
            weight > 0
            for weight
            in weights.values()
        )
        + int(
            interaction_weight > 0
        )
    )

    total_weight = (
        sum(weights.values())
        + interaction_weight
    )

    return {
        "weights":
            weights,
        "interaction_weight":
            interaction_weight,
        "threshold":
            threshold,
        "total_comparable_count":
            len(rows),
        "automatic_answerable_count":
            len(
                automatic_answerable_rows
            ),
        "false_answerable_count":
            len(
                false_answerable_rows
            ),
        "false_answerable_flagged_count":
            len(
                flagged_false_answerable
            ),
        "false_answerable_missed_count":
            len(
                missed_false_answerable
            ),
        "false_answerable_recall":
            false_answerable_recall,
        "manual_review_count":
            len(flagged),
        "manual_review_rate_over_all":
            review_rate_over_all,
        "manual_review_rate_over_automatic_answerable":
            review_rate_over_answerable,
        "false_flag_count":
            len(false_flags),
        "false_flag_rate":
            false_flag_rate,
        "nonzero_weight_count":
            nonzero_weight_count,
        "total_weight":
            total_weight,
        "flagged_false_answerable_audit_ids": [
            item["audit_id"]
            for item
            in flagged_false_answerable
        ],
        "missed_false_answerable_audit_ids": [
            item["audit_id"]
            for item
            in missed_false_answerable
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


def policy_sort_key(
    policy: dict,
):
    return (
        -policy[
            "false_answerable_recall"
        ],
        policy[
            "false_flag_count"
        ],
        policy[
            "manual_review_count"
        ],
        policy[
            "nonzero_weight_count"
        ],
        policy[
            "total_weight"
        ],
        -policy["threshold"],
    )


def optimize(
    rows: list[dict],
) -> list[dict]:
    feature_names = list(
        WEIGHT_OPTIONS
    )

    weight_spaces = [
        WEIGHT_OPTIONS[name]
        for name in feature_names
    ]

    candidates = []
    tested = 0

    for values in itertools.product(
        *weight_spaces
    ):
        weights = dict(
            zip(
                feature_names,
                values,
            )
        )

        if sum(
            weights.values()
        ) == 0:
            continue

        for interaction_weight in (
            INTERACTION_WEIGHT_OPTIONS
        ):
            maximum_score = (
                sum(
                    weights.values()
                )
                + interaction_weight
            )

            upper_threshold = min(
                MAX_THRESHOLD,
                maximum_score,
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

                if (
                    result[
                        "false_answerable_recall"
                    ]
                    == 1.0
                ):
                    candidates.append(
                        result
                    )

    candidates.sort(
        key=policy_sort_key
    )

    print(
        "Total policies tested:",
        tested,
    )

    print(
        "Perfect false-answerable "
        "recall policies:",
        len(candidates),
    )

    return candidates


def apply_policy(
    rows: list[dict],
    policy: dict,
) -> list[dict]:
    output = []

    for row in rows:
        updated = dict(row)

        score, reasons = (
            calculate_score(
                updated,
                policy["weights"],
                policy[
                    "interaction_weight"
                ],
            )
        )

        eligible = (
            automatic_is_answerable(
                updated
            )
        )

        flagged = (
            eligible
            and score
            >= policy["threshold"]
        )

        updated[
            "false_answerable_target"
        ] = is_false_answerable(
            updated
        )

        updated[
            "review_eligible_automatic_answerable"
        ] = eligible

        updated[
            "optimized_false_answerable_risk_score"
        ] = score

        updated[
            "optimized_false_answerable_risk_reasons"
        ] = reasons

        updated[
            "optimized_manual_review_required"
        ] = flagged

        updated[
            "optimized_policy_threshold"
        ] = policy["threshold"]

        output.append(updated)

    return output


def summarize_selected_policy(
    rows: list[dict],
    best: dict,
) -> dict:
    flagged_rows = [
        row
        for row in rows
        if row.get(
            "optimized_manual_review_required"
        )
    ]

    reason_counts = Counter()

    for row in flagged_rows:
        for reason in row.get(
            "optimized_false_answerable_risk_reasons",
            [],
        ):
            reason_counts[
                reason["feature"]
            ] += 1

    case_stability = {}

    for row in rows:
        if not row.get(
            "false_answerable_target"
        ):
            continue

        case_stability[
            row["audit_id"]
        ] = {
            "score":
                row[
                    "optimized_false_answerable_risk_score"
                ],
            "threshold":
                best["threshold"],
            "margin": (
                row[
                    "optimized_false_answerable_risk_score"
                ]
                - best["threshold"]
            ),
            "flagged":
                row[
                    "optimized_manual_review_required"
                ],
            "human_visibility":
                row.get(
                    "human_visibility"
                ),
            "automatic_visibility":
                row.get(
                    "automatic_visibility"
                ),
            "reasons":
                row.get(
                    "optimized_false_answerable_risk_reasons"
                ),
        }

    return {
        "selected_policy":
            best,
        "flag_reason_counts":
            dict(
                reason_counts.most_common()
            ),
        "false_answerable_case_stability":
            case_stability,
        "important_definition": {
            "review_eligible": (
                "automatic label is "
                "VISIBLE or PARTIALLY_VISIBLE"
            ),
            "false_answerable": (
                "human label is NOT_VISIBLE "
                "or OUT_OF_VIEW while automatic "
                "label is VISIBLE or "
                "PARTIALLY_VISIBLE"
            ),
            "automatic_ambiguous_policy": (
                "AMBIGUOUS is not manually "
                "reviewed by this visibility "
                "risk stage because it already "
                "routes to abstention"
            ),
        },
        "important_limitation": (
            "This rule is fitted and evaluated "
            "on the same 104 audited cases. "
            "Freeze it and validate it on a new "
            "human-reviewed sample."
        ),
    }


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

    print(
        "Comparable observations:",
        len(rows),
    )

    print(
        "Automatic-answerable observations:",
        sum(
            automatic_is_answerable(row)
            for row in rows
        ),
    )

    print(
        "False-answerable observations:",
        sum(
            is_false_answerable(row)
            for row in rows
        ),
    )

    policies = optimize(rows)

    if not policies:
        raise RuntimeError(
            "No tested policy achieved "
            "100% false-answerable recall."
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
            "Catch all false-answerable "
            "visibility cases while minimizing "
            "manual review among automatic "
            "VISIBLE or PARTIALLY_VISIBLE cases."
        ),
        "target_definition": (
            "human is NOT_VISIBLE or OUT_OF_VIEW "
            "and automatic is VISIBLE or "
            "PARTIALLY_VISIBLE"
        ),
        "review_gate": (
            "Only automatic VISIBLE and "
            "PARTIALLY_VISIBLE cases are eligible "
            "for manual review."
        ),
        "best_policy":
            best,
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

    summary = summarize_selected_policy(
        optimized_rows,
        best,
    )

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
