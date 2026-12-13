#!/usr/bin/env python3

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path


ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
).resolve()

OUTPUT = ROOT / "latest_layer4_script_candidates.txt"

EXCLUDED_DIRS = {
    ".git",
    "__pycache__",
    "venv",
    ".venv",
    "env",
    "node_modules",
    "DriveAnswer_Track_A_Annotated_Review",
    "driveanswer_layer4_development_set",
}

CATEGORIES = {
    "MOTION_AND_TEMPORAL_ELIGIBILITY": {
        "filename_terms": [
            "eligibility",
            "motion",
            "temporal",
            "candidate",
            "family",
            "stage2",
            "stage_ii",
        ],
        "content_patterns": [
            r"QF_MOTION_STATE",
            r"QF_RELATIVE_MOTION",
            r"QF_TEMPORAL_RELATION_CHANGE",
            r"temporal.*eligib",
            r"motion.*eligib",
            r"consecutive_timesteps",
            r"resolved_track_ids",
            r"development_evidence_route",
        ],
    },
    "LAYER4_CONSTRUCTION": {
        "filename_terms": [
            "layer4",
            "layer_4",
            "question",
            "evidence",
            "construct",
            "build",
            "stage2",
            "stage_ii",
        ],
        "content_patterns": [
            r"layer4_annotation",
            r"manual_review_material",
            r"required_evidence",
            r"observation_configurations",
            r"provisional_target_label",
            r"question_family",
            r"source_candidate",
        ],
    },
    "PRIMARY_BACKUP_SAMPLING": {
        "filename_terms": [
            "sample",
            "sampling",
            "development",
            "primary",
            "backup",
            "select",
            "curate",
        ],
        "content_patterns": [
            r"PRIMARY",
            r"BACKUP",
            r"development_case_id",
            r"selection_quality",
            r"primary_10",
            r"backup_5",
            r"semantic_signature",
            r"distance_bucket",
        ],
    },
}


def is_excluded(path: Path) -> bool:
    return any(part in EXCLUDED_DIRS for part in path.parts)


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def score_script(
    path: Path,
    text: str,
    filename_terms: list[str],
    content_patterns: list[str],
) -> tuple[int, list[str]]:
    score = 0
    reasons = []

    filename = path.name.lower()

    for term in filename_terms:
        if term.lower() in filename:
            score += 3
            reasons.append(f"filename:{term}")

    for pattern in content_patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            score += 2
            reasons.append(f"content:{pattern}")

    # Prefer scripts that appear to produce known development artifacts.
    artifact_patterns = [
        r"layer4_primary_10",
        r"layer4_backup_5",
        r"driveanswer_layer4_development_set",
        r"QF_MOTION_STATE",
        r"QF_TEMPORAL_RELATION_CHANGE",
    ]

    for pattern in artifact_patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            score += 2
            reasons.append(f"artifact:{pattern}")

    # Penalize diagnostics, checkers, review renderers, and patches.
    penalty_terms = [
        "inspect",
        "diagnostic",
        "check_",
        "audit",
        "review",
        "overlay",
        "patch_",
        "fix_",
        "schema",
    ]

    for term in penalty_terms:
        if term in filename:
            score -= 4
            reasons.append(f"penalty:{term}")

    return score, reasons


def modified_time(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def format_time(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def main() -> None:
    python_files = [
        path
        for path in ROOT.rglob("*.py")
        if path.is_file() and not is_excluded(path)
    ]

    results = {}

    for category, rules in CATEGORIES.items():
        candidates = []

        for path in python_files:
            text = read_text(path)

            score, reasons = score_script(
                path=path,
                text=text,
                filename_terms=rules["filename_terms"],
                content_patterns=rules["content_patterns"],
            )

            if score <= 0:
                continue

            candidates.append(
                {
                    "path": path,
                    "score": score,
                    "mtime": modified_time(path),
                    "reasons": reasons,
                }
            )

        # Highest relevance first, then newest modification time.
        candidates.sort(
            key=lambda item: (
                item["score"],
                item["mtime"],
            ),
            reverse=True,
        )

        results[category] = candidates

    lines = []

    lines.append("=" * 110)
    lines.append("LATEST LAYER-4 SCRIPT CANDIDATES")
    lines.append(f"Project root: {ROOT}")
    lines.append("=" * 110)

    selected_paths = []

    for category, candidates in results.items():
        lines.append("")
        lines.append(category)
        lines.append("-" * 110)

        if not candidates:
            lines.append("No matching scripts found.")
            continue

        # Show the ten strongest results, but identify the newest among
        # high-scoring candidates separately.
        top_score = candidates[0]["score"]

        strong_candidates = [
            item
            for item in candidates
            if item["score"] >= max(4, top_score - 3)
        ]

        newest_strong = max(
            strong_candidates,
            key=lambda item: item["mtime"],
        )

        selected_paths.append(newest_strong["path"])

        lines.append(
            "RECOMMENDED LATEST MATCH:"
        )
        lines.append(
            f"  {newest_strong['path']}"
        )
        lines.append(
            f"  modified: "
            f"{format_time(newest_strong['mtime'])}"
        )
        lines.append(
            f"  relevance score: "
            f"{newest_strong['score']}"
        )
        lines.append(
            "  matched: "
            + ", ".join(newest_strong["reasons"])
        )

        lines.append("")
        lines.append("OTHER TOP MATCHES:")

        for rank, item in enumerate(
            candidates[:10],
            start=1,
        ):
            marker = (
                "  <-- recommended"
                if item["path"] == newest_strong["path"]
                else ""
            )

            lines.append(
                f"{rank:2d}. {item['path']}{marker}"
            )
            lines.append(
                f"    modified: "
                f"{format_time(item['mtime'])}"
            )
            lines.append(
                f"    score: {item['score']}"
            )
            lines.append(
                "    matched: "
                + ", ".join(item["reasons"])
            )

    lines.append("")
    lines.append("=" * 110)
    lines.append("UNIQUE RECOMMENDED FILES")
    lines.append("=" * 110)

    unique_selected = []

    for path in selected_paths:
        if path not in unique_selected:
            unique_selected.append(path)

    for path in unique_selected:
        lines.append(str(path))

    lines.append("")
    lines.append("Inspect them with:")
    lines.append("")

    for path in unique_selected:
        lines.append(
            f'sed -n "1,260p" "{path}"'
        )

    OUTPUT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\n".join(lines))
    print()
    print(f"Saved report:\n{OUTPUT}")


if __name__ == "__main__":
    main()
