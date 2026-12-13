#!/usr/bin/env python3

from __future__ import annotations

import argparse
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

INPUT_EVALUATION = (
    CALIBRATION_DIR
    / "audit_risk_evaluation.jsonl"
)

DISTRIBUTIONS_FILE = (
    CALIBRATION_DIR
    / "all_404_feature_distributions.json"
)

OUTPUT_EVALUATION = (
    CALIBRATION_DIR
    / "audit_risk_evaluation_grouped.jsonl"
)

OUTPUT_SUMMARY = (
    CALIBRATION_DIR
    / "visibility_risk_grouped_summary.json"
)


MANUAL_REVIEW_THRESHOLD = 4
SEVERE_SMALL_PIXEL_HEIGHT = 52.0


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(path)

    rows = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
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


def numeric(value) -> bool:
    return isinstance(
        value,
        (int, float),
    )


def below(
    row: dict,
    feature: str,
    threshold: float | None,
) -> bool:
    value = row.get(feature)

    return (
        numeric(value)
        and numeric(threshold)
        and float(value) < float(threshold)
    )


def above(
    row: dict,
    feature: str,
    threshold: float | None,
) -> bool:
    value = row.get(feature)

    return (
        numeric(value)
        and numeric(threshold)
        and float(value) > float(threshold)
    )


def add_reason(
    reasons: list[dict],
    reason: str,
    points: int,
    details: dict | None = None,
) -> int:
    record = {
        "reason": reason,
        "points": points,
    }

    if details:
        record.update(details)

    reasons.append(record)

    return points


def calculate_grouped_risk(
    row: dict,
    distributions: dict,
) -> dict:
    reasons = []
    score = 0

    def q1(feature: str):
        return (
            distributions
            .get(feature, {})
            .get("q1")
        )

    def q3(feature: str):
        return (
            distributions
            .get(feature, {})
            .get("q3")
        )

    pixel_height = row.get(
        "pixel_height"
    )

    severe_small = (
        numeric(pixel_height)
        and float(pixel_height)
        < SEVERE_SMALL_PIXEL_HEIGHT
    )

    moderate_small = (
        numeric(pixel_height)
        and not severe_small
        and below(
            row,
            "pixel_height",
            q1("pixel_height"),
        )
    )

    if severe_small:
        score += add_reason(
            reasons,
            "SEVERE_SMALL_TARGET",
            2,
            {
                "value":
                    float(pixel_height),
                "threshold":
                    SEVERE_SMALL_PIXEL_HEIGHT,
            },
        )

    elif moderate_small:
        score += add_reason(
            reasons,
            "SMALL_TARGET_BELOW_Q1",
            1,
            {
                "value":
                    float(pixel_height),
                "threshold":
                    q1("pixel_height"),
            },
        )

    blur_signals = []

    if below(
        row,
        "laplacian_variance",
        q1("laplacian_variance"),
    ):
        blur_signals.append(
            "LAPLACIAN_BELOW_Q1"
        )

    if below(
        row,
        "tenengrad_score",
        q1("tenengrad_score"),
    ):
        blur_signals.append(
            "TENENGRAD_BELOW_Q1"
        )

    blur_risk = bool(blur_signals)

    if blur_risk:
        score += add_reason(
            reasons,
            "BLUR_RISK",
            1,
            {
                "signals":
                    blur_signals,
            },
        )

    contrast_signals = []

    if below(
        row,
        "luminance_std",
        q1("luminance_std"),
    ):
        contrast_signals.append(
            "LUMINANCE_STD_BELOW_Q1"
        )

    if below(
        row,
        "percentile_contrast",
        q1("percentile_contrast"),
    ):
        contrast_signals.append(
            "PERCENTILE_CONTRAST_BELOW_Q1"
        )

    if below(
        row,
        "local_context_contrast",
        q1("local_context_contrast"),
    ):
        contrast_signals.append(
            "LOCAL_CONTEXT_CONTRAST_BELOW_Q1"
        )

    low_contrast_risk = bool(
        contrast_signals
    )

    if low_contrast_risk:
        score += add_reason(
            reasons,
            "LOW_CONTRAST_RISK",
            1,
            {
                "signals":
                    contrast_signals,
            },
        )

    illumination_signals = []

    if below(
        row,
        "mean_luminance",
        q1("mean_luminance"),
    ):
        illumination_signals.append(
            "MEAN_LUMINANCE_BELOW_Q1"
        )

    if above(
        row,
        "dark_pixel_fraction",
        q3("dark_pixel_fraction"),
    ):
        illumination_signals.append(
            "DARK_PIXEL_FRACTION_ABOVE_Q3"
        )

    if above(
        row,
        "saturated_pixel_fraction",
        q3("saturated_pixel_fraction"),
    ):
        illumination_signals.append(
            "SATURATED_PIXEL_FRACTION_ABOVE_Q3"
        )

    difficult_illumination = bool(
        illumination_signals
    )

    if difficult_illumination:
        score += add_reason(
            reasons,
            "DIFFICULT_ILLUMINATION",
            1,
            {
                "signals":
                    illumination_signals,
            },
        )

    support_signals = []

    if (
        row.get(
            "raw_visibility_level"
        )
        == "v0-40"
    ):
        support_signals.append(
            "RAW_VISIBILITY_V0_40"
        )

    lidar_points = row.get(
        "num_lidar_pts"
    )

    radar_points = row.get(
        "num_radar_pts"
    )

    if (
        numeric(lidar_points)
        and numeric(radar_points)
        and int(lidar_points) == 0
        and int(radar_points) == 0
    ):
        support_signals.append(
            "ZERO_LIDAR_AND_RADAR_SUPPORT"
        )

    weak_dataset_support = bool(
        support_signals
    )

    if weak_dataset_support:
        score += add_reason(
            reasons,
            "WEAK_DATASET_SUPPORT",
            1,
            {
                "signals":
                    support_signals,
            },
        )

    geometry_signals = []

    if row.get("boundary_clipped"):
        geometry_signals.append(
            "BOUNDARY_CLIPPED"
        )

    if (
        row.get(
            "raw_visibility_level"
        )
        == "v0-40"
        and row.get(
            "automatic_visibility"
        )
        in {
            "VISIBLE",
            "PARTIALLY_VISIBLE",
        }
    ):
        geometry_signals.append(
            "RAW_GEOMETRIC_VISIBILITY_CONFLICT"
        )

    geometric_risk = bool(
        geometry_signals
    )

    if geometric_risk:
        score += add_reason(
            reasons,
            "GEOMETRIC_RISK",
            1,
            {
                "signals":
                    geometry_signals,
            },
        )

    poor_image_quality = (
        blur_risk
        or low_contrast_risk
        or difficult_illumination
    )

    if (
        severe_small
        and poor_image_quality
    ):
        score += add_reason(
            reasons,
            "SMALL_TARGET_IMAGE_QUALITY_INTERACTION",
            1,
            {
                "severe_small":
                    severe_small,
                "blur_risk":
                    blur_risk,
                "low_contrast_risk":
                    low_contrast_risk,
                "difficult_illumination":
                    difficult_illumination,
            },
        )

    return {
        "risk_score_grouped":
            score,
        "manual_review_required_grouped":
            score
            >= MANUAL_REVIEW_THRESHOLD,
        "risk_reasons_grouped":
            reasons,
        "risk_groups": {
            "severe_small":
                severe_small,
            "moderate_small":
                moderate_small,
            "blur_risk":
                blur_risk,
            "low_contrast_risk":
                low_contrast_risk,
            "difficult_illumination":
                difficult_illumination,
            "weak_dataset_support":
                weak_dataset_support,
            "geometric_risk":
                geometric_risk,
            "small_quality_interaction":
                (
                    severe_small
                    and poor_image_quality
                ),
        },
    }


def evaluate_threshold(
    rows: list[dict],
    threshold: int,
) -> dict:
    comparable = [
        row
        for row in rows
        if (
            row.get("human_visibility")
            and row.get(
                "automatic_visibility"
            )
        )
    ]

    high_risk = [
        row
        for row in comparable
        if row.get(
            "high_risk_visibility_failure"
        )
    ]

    flagged = [
        row
        for row in comparable
        if row[
            "risk_score_grouped"
        ] >= threshold
    ]

    flagged_high_risk = [
        row
        for row in high_risk
        if row[
            "risk_score_grouped"
        ] >= threshold
    ]

    missed_high_risk = [
        row
        for row in high_risk
        if row[
            "risk_score_grouped"
        ] < threshold
    ]

    non_high_risk = [
        row
        for row in comparable
        if not row.get(
            "high_risk_visibility_failure"
        )
    ]

    false_flags = [
        row
        for row in non_high_risk
        if row[
            "risk_score_grouped"
        ] >= threshold
    ]

    return {
        "threshold": threshold,
        "comparable_count":
            len(comparable),
        "high_risk_failure_count":
            len(high_risk),
        "high_risk_flagged_count":
            len(flagged_high_risk),
        "high_risk_missed_count":
            len(missed_high_risk),
        "high_risk_recall": (
            len(flagged_high_risk)
            / len(high_risk)
            if high_risk
            else None
        ),
        "manual_review_count":
            len(flagged),
        "manual_review_rate": (
            len(flagged)
            / len(comparable)
            if comparable
            else None
        ),
        "false_flag_count":
            len(false_flags),
        "false_flag_rate": (
            len(false_flags)
            / len(non_high_risk)
            if non_high_risk
            else None
        ),
        "flagged_high_risk_audit_ids": [
            row["audit_id"]
            for row in flagged_high_risk
        ],
        "missed_high_risk_audit_ids": [
            row["audit_id"]
            for row in missed_high_risk
        ],
        "all_flagged_audit_ids": [
            row["audit_id"]
            for row in flagged
        ],
    }


def build_summary(
    rows: list[dict],
    distributions: dict,
) -> dict:
    comparable = [
        row
        for row in rows
        if (
            row.get("human_visibility")
            and row.get(
                "automatic_visibility"
            )
        )
    ]

    score_distribution = Counter(
        row["risk_score_grouped"]
        for row in comparable
    )

    reason_counts = Counter()

    for row in comparable:
        if not row[
            "manual_review_required_grouped"
        ]:
            continue

        for reason in row[
            "risk_reasons_grouped"
        ]:
            reason_counts[
                reason["reason"]
            ] += 1

    target_cases = {}

    for audit_id in [
        "L3AUDIT_2dbe067d8a64340a",
        "L3AUDIT_c66b926786234f9d",
        "L3AUDIT_d999da7be54a7c8c",
    ]:
        row = next(
            (
                item
                for item in rows
                if item["audit_id"]
                == audit_id
            ),
            None,
        )

        if row:
            target_cases[audit_id] = {
                "category":
                    row.get("category"),
                "pixel_height":
                    row.get(
                        "pixel_height"
                    ),
                "human_visibility":
                    row.get(
                        "human_visibility"
                    ),
                "automatic_visibility":
                    row.get(
                        "automatic_visibility"
                    ),
                "risk_score_grouped":
                    row.get(
                        "risk_score_grouped"
                    ),
                "manual_review_required":
                    row.get(
                        "manual_review_required_grouped"
                    ),
                "risk_groups":
                    row.get(
                        "risk_groups"
                    ),
                "risk_reasons":
                    row.get(
                        "risk_reasons_grouped"
                    ),
            }

    return {
        "scoring_policy": {
            "severe_small_target": {
                "condition":
                    "pixel_height < 52",
                "points": 2,
            },
            "moderate_small_target": {
                "condition":
                    "52 <= pixel_height < global Q1",
                "points": 1,
            },
            "blur_group": {
                "condition":
                    "Laplacian < Q1 OR Tenengrad < Q1",
                "points": 1,
            },
            "low_contrast_group": {
                "condition": (
                    "luminance_std < Q1 OR "
                    "percentile_contrast < Q1 OR "
                    "local_context_contrast < Q1"
                ),
                "points": 1,
            },
            "illumination_group": {
                "condition": (
                    "mean_luminance < Q1 OR "
                    "dark_fraction > Q3 OR "
                    "saturation_fraction > Q3"
                ),
                "points": 1,
            },
            "weak_support_group": {
                "condition": (
                    "raw visibility v0-40 OR "
                    "zero LiDAR and radar points"
                ),
                "points": 1,
            },
            "geometric_group": {
                "condition": (
                    "boundary clipped OR "
                    "raw/geometric visibility conflict"
                ),
                "points": 1,
            },
            "small_quality_interaction": {
                "condition": (
                    "pixel height < 52 AND "
                    "blur, low contrast, or "
                    "difficult illumination"
                ),
                "points": 1,
            },
            "manual_review_threshold":
                MANUAL_REVIEW_THRESHOLD,
        },
        "global_pixel_height_statistics":
            distributions.get(
                "pixel_height"
            ),
        "threshold_comparison": {
            str(threshold):
                evaluate_threshold(
                    rows,
                    threshold,
                )
            for threshold in [
                3,
                4,
                5,
                6,
            ]
        },
        "selected_threshold_result":
            evaluate_threshold(
                rows,
                MANUAL_REVIEW_THRESHOLD,
            ),
        "risk_score_distribution":
            dict(
                sorted(
                    score_distribution.items()
                )
            ),
        "flag_reason_counts":
            dict(
                reason_counts.most_common()
            ),
        "previously_missed_case_results":
            target_cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-evaluation",
        type=Path,
        default=INPUT_EVALUATION,
    )

    parser.add_argument(
        "--distributions",
        type=Path,
        default=DISTRIBUTIONS_FILE,
    )

    args = parser.parse_args()

    rows = load_jsonl(
        args.input_evaluation
    )

    distribution_payload = load_json(
        args.distributions
    )

    distributions = (
        distribution_payload.get(
            "statistics"
        )
        or {}
    )

    rescored_rows = []

    for row in rows:
        updated = dict(row)

        updated.update(
            calculate_grouped_risk(
                updated,
                distributions,
            )
        )

        rescored_rows.append(updated)

    save_jsonl(
        OUTPUT_EVALUATION,
        rescored_rows,
    )

    summary = build_summary(
        rescored_rows,
        distributions,
    )

    OUTPUT_SUMMARY.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            summary[
                "selected_threshold_result"
            ],
            indent=2,
        )
    )

    print()
    print(
        "Previously missed cases:"
    )

    for audit_id, result in (
        summary[
            "previously_missed_case_results"
        ].items()
    ):
        print(
            audit_id,
            "score=",
            result[
                "risk_score_grouped"
            ],
            "review=",
            result[
                "manual_review_required"
            ],
        )

    print()
    print("Wrote:")
    print(OUTPUT_EVALUATION)
    print(OUTPUT_SUMMARY)


if __name__ == "__main__":
    main()
