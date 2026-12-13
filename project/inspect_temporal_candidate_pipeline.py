#!/usr/bin/env python3

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
).resolve()

CANDIDATE_FILE = (
    ROOT
    / "driveanswer_question_family_eligibility"
    / "refined_five_family_candidates.jsonl"
)

OUTPUT = ROOT / "temporal_candidate_pipeline_diagnostic.txt"

TARGET_FAMILIES = {
    "QF_MOTION_STATE",
    "QF_TEMPORAL_RELATION_CHANGE",
}


def load_jsonl(path: Path):
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON at {path}:{line_number}: {exc}"
                ) from exc


def find_candidate_producers():
    matches = []

    excluded_terms = {
        "inspect_temporal_candidate_pipeline.py",
        "find_latest_layer4_scripts.py",
        "find_actual_layer4_generators.py",
    }

    for path in ROOT.rglob("*.py"):
        if path.name in excluded_terms:
            continue

        if any(
            part in {
                ".git",
                "__pycache__",
                "venv",
                ".venv",
                "DriveAnswer_Track_A_Annotated_Review",
            }
            for part in path.parts
        ):
            continue

        try:
            text = path.read_text(
                encoding="utf-8",
                errors="ignore",
            )
        except OSError:
            continue

        score = 0
        reasons = []

        patterns = [
            (
                r"refined_five_family_candidates\.jsonl",
                20,
            ),
            (
                r"driveanswer_question_family_eligibility",
                8,
            ),
            (
                r"QF_MOTION_STATE",
                4,
            ),
            (
                r"QF_TEMPORAL_RELATION_CHANGE",
                4,
            ),
            (
                r"save_jsonl|json\.dump|open\(.+[\"']w",
                4,
            ),
            (
                r"eligible",
                2,
            ),
        ]

        for pattern, points in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                score += points
                reasons.append(pattern)

        name = path.name.lower()

        for term in [
            "eligibility",
            "refine",
            "candidate",
            "question_family",
        ]:
            if term in name:
                score += 3
                reasons.append(f"filename:{term}")

        for penalty in [
            "inspect",
            "check",
            "audit",
            "review",
            "overlay",
            "patch",
            "fix",
            "sample",
            "enrich",
        ]:
            if penalty in name:
                score -= 5
                reasons.append(f"penalty:{penalty}")

        if score > 0:
            matches.append(
                {
                    "path": path,
                    "score": score,
                    "mtime": path.stat().st_mtime,
                    "reasons": reasons,
                }
            )

    matches.sort(
        key=lambda item: (
            item["score"],
            item["mtime"],
        ),
        reverse=True,
    )

    return matches


def compact_record(record):
    return {
        "graph_id": record.get("graph_id"),
        "question_family": record.get("question_family"),
        "eligible": record.get("eligible"),
        "candidate_key": record.get("candidate_key"),
        "candidate_ids": record.get("candidate_ids"),
        "world_truth_fact": record.get("world_truth_fact"),
        "difficulty_attributes": record.get(
            "difficulty_attributes"
        ),
        "evidence_route": record.get("evidence_route"),
        "review_required": record.get("review_required"),
        "refinement_status": record.get(
            "refinement_status"
        ),
        "refinement_details": record.get(
            "refinement_details"
        ),
    }


def walk_keys(value, path="$", output=None):
    if output is None:
        output = []

    if isinstance(value, dict):
        for key, child in value.items():
            current = f"{path}.{key}"

            lowered = key.lower()

            if any(
                term in lowered
                for term in [
                    "track",
                    "state",
                    "sample",
                    "time",
                    "camera",
                    "motion",
                    "distance",
                    "relation",
                    "change",
                    "window",
                    "duration",
                    "consecutive",
                ]
            ):
                if isinstance(child, (dict, list)):
                    output.append(
                        f"{current}: <{type(child).__name__}>"
                    )
                else:
                    output.append(f"{current}: {child}")

            walk_keys(child, current, output)

    elif isinstance(value, list):
        for index, child in enumerate(value):
            walk_keys(
                child,
                f"{path}[{index}]",
                output,
            )

    return output


def main():
    if not CANDIDATE_FILE.exists():
        raise FileNotFoundError(
            f"Candidate file not found:\n{CANDIDATE_FILE}"
        )

    records_by_family = {
        family: []
        for family in TARGET_FAMILIES
    }

    family_counts = Counter()
    label_counts = Counter()

    for record in load_jsonl(CANDIDATE_FILE):
        family = record.get("question_family")
        family_counts[family] += 1

        if family not in TARGET_FAMILIES:
            continue

        fact = record.get("world_truth_fact", {}) or {}

        label = (
            fact.get("relation")
            or fact.get("motion_state")
            or fact.get("temporal_change_type")
            or "UNLABELED"
        )

        label_counts[(family, label)] += 1

        if len(records_by_family[family]) < 5:
            records_by_family[family].append(record)

    producers = find_candidate_producers()

    lines = []

    lines.append("=" * 110)
    lines.append("TEMPORAL CANDIDATE PIPELINE DIAGNOSTIC")
    lines.append("=" * 110)
    lines.append(f"Candidate file: {CANDIDATE_FILE}")
    lines.append("")

    lines.append("FAMILY COUNTS")
    lines.append("-" * 110)

    for family, count in sorted(family_counts.items()):
        lines.append(f"{family}: {count}")

    lines.append("")
    lines.append("LABEL COUNTS")
    lines.append("-" * 110)

    for (family, label), count in sorted(
        label_counts.items()
    ):
        lines.append(f"{family} | {label}: {count}")

    for family in sorted(TARGET_FAMILIES):
        lines.append("")
        lines.append("=" * 110)
        lines.append(f"SAMPLE RECORDS: {family}")
        lines.append("=" * 110)

        for index, record in enumerate(
            records_by_family[family],
            start=1,
        ):
            lines.append("")
            lines.append(f"RECORD {index}")
            lines.append("-" * 110)

            lines.append(
                json.dumps(
                    compact_record(record),
                    indent=2,
                    ensure_ascii=False,
                )
            )

            lines.append("")
            lines.append("RELEVANT FIELD PATHS")

            for item in walk_keys(record):
                lines.append(item)

    lines.append("")
    lines.append("=" * 110)
    lines.append("LIKELY UPSTREAM PRODUCERS")
    lines.append("=" * 110)

    if not producers:
        lines.append("No likely producer found.")
    else:
        for rank, item in enumerate(
            producers[:20],
            start=1,
        ):
            lines.append(
                f"{rank:2d}. {item['path']}"
            )
            lines.append(
                f"    score: {item['score']}"
            )
            lines.append(
                "    matched: "
                + ", ".join(item["reasons"])
            )

    OUTPUT.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print(f"Saved:\n{OUTPUT}")
    print()
    print("Likely producer files:")

    for item in producers[:10]:
        print(f"  {item['path']}")


if __name__ == "__main__":
    main()
