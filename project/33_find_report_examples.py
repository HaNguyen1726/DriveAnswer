#!/usr/bin/env python3
import json
from pathlib import Path

CANDIDATES = [
    Path("driveanswer_missing_three_family_review_export.json"),
    Path("driveanswer_remaining_family_review_export.json"),
    Path("driveanswer_layer4_review_export.json"),
    Path("driveanswer_temporal_sequence_review.json"),
]

KEYWORDS = [
    "QF_TEMPORAL_RECOVERY",
    "QF_CROSS_VIEW_RECOVERY",
    "RECOVERABLE",
    "NOT_RECOVERABLE",
    "ABSTAIN",
]

def print_record(prefix, rid, record):
    print("=" * 100)
    print(prefix, rid)
    for k, v in record.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            print(f"{k}: {v}")

for path in CANDIDATES:
    if not path.exists():
        continue

    print("\n" + "#" * 100)
    print("FILE:", path)
    print("#" * 100)

    data = json.load(open(path))
    reviews = data.get("reviews", {})
    source_cases = data.get("source_cases", {})

    for rid, review in reviews.items():
        text_blob = json.dumps(review) + " " + rid
        if rid in source_cases:
            text_blob += " " + json.dumps(source_cases[rid])

        if any(keyword in text_blob for keyword in KEYWORDS):
            if rid in source_cases:
                print_record("SOURCE", rid, source_cases[rid])
            print_record("REVIEW", rid, review)

