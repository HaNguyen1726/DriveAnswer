#!/usr/bin/env python3

import json
from pathlib import Path


ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

DEV = ROOT / "driveanswer_layer4_development_set"

INPUTS = [
    DEV / "layer4_primary_10_annotations_final.jsonl",
    DEV / "layer4_backup_5_annotations_final.jsonl",
]


def load_jsonl(path):
    records = []

    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                records.append(json.loads(line))

    return records


def walk(data, path="$"):
    if isinstance(data, dict):
        for key, value in data.items():
            current = f"{path}.{key}"
            lowered = key.lower()

            if any(
                term in lowered
                for term in [
                    "source",
                    "target",
                    "agent",
                    "map",
                    "lane",
                    "walkway",
                    "cross",
                    "road",
                    "node",
                    "relation",
                    "endpoint",
                    "candidate",
                    "fact",
                    "observ",
                ]
            ):
                if isinstance(value, (dict, list)):
                    print(
                        f"{current}: "
                        f"<{type(value).__name__}>"
                    )
                else:
                    print(f"{current}: {value}")

            walk(value, current)

    elif isinstance(data, list):
        for index, item in enumerate(data):
            walk(item, f"{path}[{index}]")


records = []

for path in INPUTS:
    records.extend(load_jsonl(path))


map_cases = [
    record
    for record in records
    if record.get("question_family") == "QF_MAP_RELATION"
]


for record in map_cases:
    case_id = record.get("development_case_id")

    print()
    print("=" * 100)
    print(case_id)
    print("=" * 100)

    print("\nSOURCE CANDIDATE")
    print(json.dumps(
        record.get("source_candidate"),
        indent=2,
    ))

    print("\nMANUAL REVIEW MATERIAL")
    print(json.dumps(
        record.get("manual_review_material"),
        indent=2,
    ))

    print("\nRELEVANT FIELD PATHS")
    walk(record)


output = ROOT / "map_case_schema_diagnostic.txt"

with output.open("w", encoding="utf-8") as f:
    import contextlib

    with contextlib.redirect_stdout(f):
        for record in map_cases:
            case_id = record.get("development_case_id")

            print()
            print("=" * 100)
            print(case_id)
            print("=" * 100)

            print("\nSOURCE CANDIDATE")
            print(json.dumps(
                record.get("source_candidate"),
                indent=2,
            ))

            print("\nMANUAL REVIEW MATERIAL")
            print(json.dumps(
                record.get("manual_review_material"),
                indent=2,
            ))

            print("\nRELEVANT FIELD PATHS")
            walk(record)


print(f"\nSaved:\n{output}")
