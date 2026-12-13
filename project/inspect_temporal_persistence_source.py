#!/usr/bin/env python3

import json
from collections import Counter
from pathlib import Path


PATH = Path(
    "driveanswer_world_truth_output/"
    "temporal_relation_changes.jsonl"
)

if not PATH.exists():
    raise FileNotFoundError(PATH)

rows = []
labels = Counter()
change_label_sets = Counter()
relation_pairs = Counter()
keys = Counter()

with PATH.open(encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        line = line.strip()

        if not line:
            continue

        row = json.loads(line)
        rows.append(row)

        for key in row:
            keys[key] += 1

        raw_labels = row.get("change_labels") or []

        if isinstance(raw_labels, str):
            raw_labels = [raw_labels]

        normalized = tuple(
            sorted(str(value).upper() for value in raw_labels)
        )

        change_label_sets[normalized] += 1

        for label in normalized:
            labels[label] += 1

        relation_pairs[
            (
                str(row.get("relation_t0")),
                str(row.get("relation_t1")),
            )
        ] += 1

print("=" * 100)
print("TEMPORAL SOURCE INSPECTION")
print("=" * 100)
print(f"Rows: {len(rows)}")

print("\nCHANGE LABELS")
for label, count in labels.most_common():
    print(f"{label}: {count}")

print("\nCHANGE-LABEL SETS")
for label_set, count in change_label_sets.most_common(30):
    print(f"{label_set}: {count}")

print("\nRELATION T0 -> T1")
for pair, count in relation_pairs.most_common(40):
    print(f"{pair[0]} -> {pair[1]}: {count}")

print("\nAVAILABLE KEYS")
for key, count in keys.most_common():
    print(f"{key}: {count}")

unchanged = [
    row
    for row in rows
    if row.get("relation_t0") is not None
    and row.get("relation_t0") == row.get("relation_t1")
]

print(f"\nRows with relation_t0 == relation_t1: {len(unchanged)}")

output = Path("temporal_persistence_examples.json")

output.write_text(
    json.dumps(unchanged[:20], indent=2),
    encoding="utf-8",
)

print(f"Saved examples: {output.resolve()}")
