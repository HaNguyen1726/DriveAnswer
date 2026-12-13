#!/usr/bin/env python3

from pathlib import Path
from datetime import datetime
import re


ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
).resolve()

OUTPUT = ROOT / "actual_layer4_generator_candidates.txt"

EXCLUDED_NAMES = {
    "find_latest_layer4_scripts.py",
    "find_actual_layer4_generators.py",
    "13b_enrich_development_temporal_images.py",
}

EXCLUDED_TERMS = [
    "inspect",
    "diagnostic",
    "check",
    "audit",
    "review",
    "overlay",
    "patch",
    "fix",
    "render",
    "enrich",
]

REQUIRED_CONTENT_GROUPS = {
    "ELIGIBILITY_GENERATOR": [
        [
            r"QF_MOTION_STATE",
            r"QF_TEMPORAL_RELATION_CHANGE",
        ],
        [
            r"eligible",
            r"candidate",
        ],
        [
            r"save_jsonl|write_text|json\.dump|open\(.+[\"']w",
        ],
    ],
    "LAYER4_BUILDER": [
        [
            r"layer4_annotation",
            r"manual_review_material",
        ],
        [
            r"source_candidate",
            r"question_family",
        ],
        [
            r"save_jsonl|write_text|json\.dump|open\(.+[\"']w",
        ],
    ],
    "DEVELOPMENT_SAMPLER": [
        [
            r"development_case_id",
            r"selection_quality",
        ],
        [
            r"PRIMARY",
            r"BACKUP",
        ],
        [
            r"save_jsonl|write_text|json\.dump|open\(.+[\"']w",
        ],
    ],
}


def excluded(path: Path) -> bool:
    name = path.name.lower()

    if path.name in EXCLUDED_NAMES:
        return True

    if any(term in name for term in EXCLUDED_TERMS):
        return True

    if any(
        part in {
            ".git",
            "__pycache__",
            "venv",
            ".venv",
            "DriveAnswer_Track_A_Annotated_Review",
            "driveanswer_layer4_development_set",
        }
        for part in path.parts
    ):
        return True

    return False


def matches_group(text: str, alternatives: list[str]) -> bool:
    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in alternatives
    )


def score(path: Path, text: str, groups) -> tuple[int, list[str]]:
    matched = []
    total = 0

    for group in groups:
        if matches_group(text, group):
            total += 10
            matched.append(" OR ".join(group))
        else:
            return 0, []

    filename = path.name.lower()

    for term in [
        "eligibility",
        "candidate",
        "layer4",
        "construct",
        "build",
        "sample",
        "select",
        "development",
    ]:
        if term in filename:
            total += 2
            matched.append(f"filename:{term}")

    for output_name in [
        "layer4_primary_10",
        "layer4_backup_5",
        "development_set",
        "eligibility",
        "candidate",
    ]:
        if output_name in text.lower():
            total += 3
            matched.append(f"output:{output_name}")

    return total, matched


def main():
    scripts = [
        path
        for path in ROOT.rglob("*.py")
        if path.is_file() and not excluded(path)
    ]

    lines = []
    recommendations = []

    for category, groups in REQUIRED_CONTENT_GROUPS.items():
        candidates = []

        for path in scripts:
            try:
                text = path.read_text(
                    encoding="utf-8",
                    errors="ignore",
                )
            except OSError:
                continue

            relevance, reasons = score(path, text, groups)

            if relevance == 0:
                continue

            candidates.append(
                {
                    "path": path,
                    "score": relevance,
                    "mtime": path.stat().st_mtime,
                    "reasons": reasons,
                }
            )

        candidates.sort(
            key=lambda item: (
                item["score"],
                item["mtime"],
            ),
            reverse=True,
        )

        lines.append("=" * 110)
        lines.append(category)
        lines.append("=" * 110)

        if not candidates:
            lines.append("No matching generator found.")
            lines.append("")
            continue

        for index, item in enumerate(candidates[:15], start=1):
            modified = datetime.fromtimestamp(
                item["mtime"]
            ).strftime("%Y-%m-%d %H:%M:%S")

            lines.append(
                f"{index:2d}. {item['path']}"
            )
            lines.append(
                f"    modified: {modified}"
            )
            lines.append(
                f"    score: {item['score']}"
            )
            lines.append(
                f"    matched: {', '.join(item['reasons'])}"
            )

        newest_high_score = max(
            [
                item
                for item in candidates
                if item["score"] >= candidates[0]["score"] - 3
            ],
            key=lambda item: item["mtime"],
        )

        recommendations.append(
            (category, newest_high_score["path"])
        )

        lines.append("")
        lines.append(
            f"RECOMMENDED: {newest_high_score['path']}"
        )
        lines.append("")

    lines.append("=" * 110)
    lines.append("RECOMMENDED FILES")
    lines.append("=" * 110)

    for category, path in recommendations:
        lines.append(f"{category}:")
        lines.append(str(path))
        lines.append("")

    OUTPUT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n".join(lines))
    print(f"\nSaved:\n{OUTPUT}")


if __name__ == "__main__":
    main()
