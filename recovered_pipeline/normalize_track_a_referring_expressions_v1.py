#!/usr/bin/env python3

import copy
import json
import re
from pathlib import Path
from collections import Counter, defaultdict


ROOT = Path(
    "/home/b845s937/Desktop/DriveAnswer/full_trainval_l1_l3"
)

INPUT = (
    ROOT
    / "track_a_questions_v4_spatial"
    / "track_a_questions_v4_spatial.jsonl"
)

OUTDIR = (
    ROOT
    / "track_a_questions_v5_textclean"
)

OUTPUT = (
    OUTDIR
    / "track_a_questions_v5_textclean.jsonl"
)

AUDIT = (
    OUTDIR
    / "track_a_questions_v5_textclean_audit.json"
)


def normalize_space(text):
    return re.sub(
        r"\s+",
        " ",
        str(text or ""),
    ).strip()


def ensure_article(text):
    text = normalize_space(text)

    if not text:
        return text

    if text.lower().startswith(
        ("the ", "a ", "an ")
    ):
        return text

    return "the " + text


def dedup_descriptors(descriptors):
    out = []
    seen = set()

    for descriptor in descriptors or []:
        descriptor = normalize_space(
            descriptor
        )

        if not descriptor:
            continue

        key = descriptor.lower()

        if key in seen:
            continue

        seen.add(key)
        out.append(descriptor)

    return out


def rebuild_expression(target):
    appearance = normalize_space(
        target.get("appearance_description")
        or target.get("vlm_raw_description")
        or ""
    )

    descriptors = dedup_descriptors(
        target.get(
            "query_safe_graph_descriptors",
            []
        )
    )

    target[
        "query_safe_graph_descriptors"
    ] = descriptors

    pieces = []

    if appearance:
        pieces.append(appearance)

    pieces.extend(descriptors)

    expression = normalize_space(
        " ".join(pieces)
    )

    if not expression:
        expression = normalize_space(
            target.get(
                "referring_expression",
                ""
            )
        )

    return ensure_article(expression)


def replace_expression_in_question(
    question,
    old_expression,
    new_expression,
):
    question = str(question or "")

    if not old_expression:
        return question

    # Exact replacement first.
    question = question.replace(
        old_expression,
        new_expression,
    )

    # Normalize whitespace introduced by older generation.
    return normalize_space(question)


def main():
    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []

    with INPUT.open() as f:
        for line in f:
            line = line.strip()

            if line:
                records.append(
                    json.loads(line)
                )

    counts = Counter()
    family_counts = Counter()
    changed_by_family = Counter()

    ids = []
    duplicate_examples = defaultdict(list)

    output_records = []

    for source_record in records:
        record = copy.deepcopy(
            source_record
        )

        qi = record[
            "question_instance"
        ]

        tq = record.get(
            "track_a_question",
            {}
        )

        qid = qi.get("id")
        family = qi.get(
            "question_family"
        )

        ids.append(qid)
        family_counts[family] += 1

        question = tq.get(
            "question",
            ""
        )

        old_question = question

        new_ref_map = {}

        for target in tq.get(
            "targets",
            []
        ):
            old_expression = normalize_space(
                target.get(
                    "referring_expression",
                    ""
                )
            )

            old_descriptors = list(
                target.get(
                    "query_safe_graph_descriptors",
                    []
                )
                or []
            )

            new_expression = rebuild_expression(
                target
            )

            role = target.get("role")

            if role:
                new_ref_map[
                    role
                ] = new_expression

            if (
                normalize_space(old_expression)
                != normalize_space(new_expression)
            ):
                counts[
                    "EXPRESSIONS_CHANGED"
                ] += 1

                changed_by_family[
                    family
                ] += 1

            if (
                len(old_descriptors)
                != len(
                    target.get(
                        "query_safe_graph_descriptors",
                        []
                    )
                )
            ):
                counts[
                    "DUPLICATE_DESCRIPTORS_REMOVED"
                ] += (
                    len(old_descriptors)
                    - len(
                        target[
                            "query_safe_graph_descriptors"
                        ]
                    )
                )

            question = (
                replace_expression_in_question(
                    question,
                    old_expression,
                    new_expression,
                )
            )

        if new_ref_map:
            tq[
                "referring_expressions"
            ] = new_ref_map

        tq[
            "question"
        ] = normalize_space(
            question
        )

        tq[
            "text_normalization_version"
        ] = (
            "GLOBAL_REFERENT_DEDUP_V1"
        )

        if (
            normalize_space(old_question)
            != tq["question"]
        ):
            counts[
                "QUESTIONS_CHANGED"
            ] += 1

        output_records.append(
            record
        )

    # --------------------------------------------------------
    # ID audit
    # --------------------------------------------------------

    id_counts = Counter(ids)

    duplicates = {
        qid: count
        for qid, count
        in id_counts.items()
        if count > 1
    }

    counts[
        "TOTAL_RECORDS"
    ] = len(records)

    counts[
        "UNIQUE_QUESTION_IDS"
    ] = len(id_counts)

    counts[
        "DUPLICATE_ID_VALUES"
    ] = len(duplicates)

    counts[
        "EXCESS_RECORDS_FROM_DUPLICATE_IDS"
    ] = sum(
        count - 1
        for count in duplicates.values()
    )

    # --------------------------------------------------------
    # Residual exact duplicate-descriptor audit
    # --------------------------------------------------------

    residual_duplicate_targets = 0

    for record in output_records:
        tq = record.get(
            "track_a_question",
            {}
        )

        for target in tq.get(
            "targets",
            []
        ):
            descriptors = [
                normalize_space(x).lower()
                for x in target.get(
                    "query_safe_graph_descriptors",
                    []
                )
                if normalize_space(x)
            ]

            if (
                len(descriptors)
                != len(set(descriptors))
            ):
                residual_duplicate_targets += 1

    counts[
        "RESIDUAL_TARGETS_WITH_DUPLICATE_DESCRIPTORS"
    ] = residual_duplicate_targets

    # --------------------------------------------------------
    # Write
    # --------------------------------------------------------

    with OUTPUT.open("w") as f:
        for record in output_records:
            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )

    report = {
        "input":
            str(INPUT),

        "output":
            str(OUTPUT),

        "counts":
            dict(counts),

        "family_counts":
            dict(family_counts),

        "changed_expressions_by_family":
            dict(changed_by_family),

        "duplicate_question_ids_first_100":
            dict(
                list(
                    sorted(
                        duplicates.items(),
                        key=lambda x: (
                            -x[1],
                            x[0],
                        ),
                    )
                )[:100]
            ),

        "normalization_policy": {
            "deduplicate_exact_graph_descriptors":
                True,

            "preserve_existing_vlm_appearance":
                True,

            "preserve_nonduplicate_descriptors":
                True,

            "remove_shared_descriptors_across_A_B":
                False,

            "new_vlm_calls":
                False,

            "change_evidence_configurations":
                False,
        },
    }

    AUDIT.write_text(
        json.dumps(
            report,
            indent=2,
        )
    )

    print("=" * 80)
    print(
        "TRACK A GLOBAL REFERRING-EXPRESSION NORMALIZATION v1"
    )
    print("=" * 80)

    print(
        "records:",
        f"{len(records):,}",
    )

    print(
        "unique question IDs:",
        f"{len(id_counts):,}",
    )

    print(
        "duplicate ID values:",
        f"{len(duplicates):,}",
    )

    print(
        "excess duplicate-ID records:",
        f"{counts['EXCESS_RECORDS_FROM_DUPLICATE_IDS']:,}",
    )

    print(
        "\nTEXT CLEANUP"
    )

    print(
        "  expressions changed:",
        f"{counts['EXPRESSIONS_CHANGED']:,}",
    )

    print(
        "  questions changed:",
        f"{counts['QUESTIONS_CHANGED']:,}",
    )

    print(
        "  duplicate descriptors removed:",
        f"{counts['DUPLICATE_DESCRIPTORS_REMOVED']:,}",
    )

    print(
        "  residual duplicate-descriptor targets:",
        f"{counts['RESIDUAL_TARGETS_WITH_DUPLICATE_DESCRIPTORS']:,}",
    )

    print(
        "\nCHANGED EXPRESSIONS BY FAMILY"
    )

    for family, count in sorted(
        changed_by_family.items()
    ):
        print(
            f"  {family:38s} "
            f"{count:,}"
        )

    print(
        "\nOutput:"
    )
    print(OUTPUT)

    print(
        "\nAudit:"
    )
    print(AUDIT)


if __name__ == "__main__":
    main()
