#!/usr/bin/env python3

import gc
import json
import math
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image

from peft import (
    LoraConfig,
    get_peft_model,
)

from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
)


# =====================================================================
# PATHS
# =====================================================================

MODEL = Path(
    "/home/b845s937/models/gemma-4-12B-it"
)

NUSC_ROOT = Path(
    "/home/b845s937/Desktop/nuscenes/full"
)

FROZEN = Path(
    "/home/b845s937/Desktop/DriveAnswer/"
    "full_trainval_l1_l3/track_a_v1_frozen"
)

EVAL_MANIFEST = (
    FROZEN
    / "track_a_eval_instances_v1.jsonl"
)

SPLIT_FILE = (
    FROZEN
    / "track_a_scene_splits_v1.json"
)

RUN_ROOT = (
    FROZEN
    / "evaluation_v1"
    / "training_v1"
    / "gemma4_12b_answer_suff_sft_v1"
)

HISTORY_PATH = (
    RUN_ROOT
    / "history.jsonl"
)


# =====================================================================
# CONFIG
# =====================================================================

SEED = 898

MAX_SIDE = 384

EPOCHS = 1

LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.01

# Answer-SFT used 8 strong examples per optimizer step.
#
# Here we accumulate 8 MATCHED PAIRS per optimizer step:
#
#   pair 1 = strong + weak
#   ...
#   pair 8 = strong + weak
#
# This preserves approximately the same number of optimizer updates
# per epoch while adding weak-evidence sufficiency supervision.
GRAD_ACCUM_PAIRS = 8

MAX_GRAD_NORM = 1.0

LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.0

MAX_NEW_TOKENS = 8


# Decision remains excluded until the separate 30-image backward test.
EXCLUDED_FAMILIES = {
    "QF_EVIDENCE_CONDITIONED_DECISION",
}


FAMILY_ORDER = [
    "QF_CROSS_VIEW_RECOVERY",
    "QF_MAP_RELATION",
    "QF_MOTION_STATE",
    "QF_SPATIAL_RELATION",
    "QF_TEMPORAL_RECOVERY",
    "QF_TEMPORAL_RELATION",
]


ALLOWED = {
    "QF_CROSS_VIEW_RECOVERY": [
        "RECOVERABLE",
        "ABSTAIN",
    ],

    "QF_MAP_RELATION": [
        "INSIDE",
        "NEAR",
        "ABSTAIN",
    ],

    "QF_MOTION_STATE": [
        "MOVING",
        "STATIONARY",
        "ABSTAIN",
    ],

    "QF_SPATIAL_RELATION": [
        "SAME_LANE",
        "NOT_SAME_LANE",
        "AHEAD_OF",
        "BEHIND",
        "LEFT_OF",
        "RIGHT_OF",
        "ABSTAIN",
    ],

    "QF_TEMPORAL_RECOVERY": [
        "RECOVERABLE",
        "ABSTAIN",
    ],

    "QF_TEMPORAL_RELATION": [
        "APPROACHING",
        "SEPARATING",
        "STABLE",
        "ABSTAIN",
    ],
}


# =====================================================================
# IO
# =====================================================================

def load_jsonl(path):
    rows = []

    with path.open() as f:
        for line in f:
            line = line.strip()

            if line:
                rows.append(
                    json.loads(line)
                )

    return rows


def append_jsonl(path, obj):
    with path.open("a") as f:
        f.write(
            json.dumps(obj)
            + "\n"
        )

        f.flush()


# =====================================================================
# SPLITS
# =====================================================================

def load_scene_splits():
    with SPLIT_FILE.open() as f:
        obj = json.load(f)

    train = set(
        obj["scenes"]["train"]
    )

    val = set(
        obj["scenes"]["val"]
    )

    test = set(
        obj["scenes"]["test"]
    )

    assert len(train) == 739
    assert len(val) == 25
    assert len(test) == 38

    assert not (
        train & val
    )

    assert not (
        train & test
    )

    assert not (
        val & test
    )

    return {
        "train": train,
        "val": val,
        "test": test,
    }


def get_scene_token(row):
    value = row.get(
        "scene_token"
    )

    if isinstance(
        value,
        str,
    ):
        return value

    value = row.get(
        "scene"
    )

    if isinstance(
        value,
        str,
    ):
        return value

    if isinstance(
        value,
        dict,
    ):
        for key in [
            "scene_token",
            "token",
            "id",
        ]:
            v = value.get(
                key
            )

            if isinstance(
                v,
                str,
            ):
                return v

    raise RuntimeError(
        "Could not determine scene token for "
        f"{row.get('eval_instance_id')}"
    )


# =====================================================================
# GOLD LABELS
# =====================================================================

def get_strong_semantic_answer(row):
    if row.get(
        "condition"
    ) != "strong":
        raise RuntimeError(
            "Semantic answer requested "
            "for non-strong row."
        )

    family = row[
        "question_family"
    ]

    valid = set(
        ALLOWED[
            family
        ]
    )

    valid.discard(
        "ABSTAIN"
    )

    for key in [
        "reference_answer",
        "answer",
        "gold_answer",
        "gold",
        "label",
        "target_answer",
    ]:
        value = row.get(
            key
        )

        if not isinstance(
            value,
            str,
        ):
            continue

        value = (
            value
            .strip()
            .upper()
        )

        if value in valid:
            return value

    raise RuntimeError(
        "Could not find semantic gold for "
        f"{row['eval_instance_id']}"
    )


# =====================================================================
# MATCHED PAIRS
# =====================================================================

def build_pairs(
    all_rows,
    allowed_scenes,
):
    grouped = defaultdict(
        dict
    )

    for row in all_rows:
        family = row.get(
            "question_family"
        )

        if family in EXCLUDED_FAMILIES:
            continue

        if family not in FAMILY_ORDER:
            continue

        if (
            get_scene_token(
                row
            )
            not in allowed_scenes
        ):
            continue

        condition = row.get(
            "condition"
        )

        if condition not in {
            "strong",
            "weak",
        }:
            continue

        qid = row[
            "question_id"
        ]

        if condition in grouped[
            qid
        ]:
            raise RuntimeError(
                "Duplicate condition for "
                f"{qid}: {condition}"
            )

        grouped[
            qid
        ][
            condition
        ] = row

    pairs = []

    incomplete = []

    for qid in sorted(
        grouped
    ):
        entry = grouped[
            qid
        ]

        if (
            "strong" not in entry
            or "weak" not in entry
        ):
            incomplete.append(
                qid
            )

            continue

        strong = entry[
            "strong"
        ]

        weak = entry[
            "weak"
        ]

        if (
            strong[
                "question_family"
            ]
            != weak[
                "question_family"
            ]
        ):
            raise RuntimeError(
                "Family mismatch for "
                f"{qid}"
            )

        if (
            get_scene_token(
                strong
            )
            != get_scene_token(
                weak
            )
        ):
            raise RuntimeError(
                "Scene mismatch for "
                f"{qid}"
            )

        semantic = (
            get_strong_semantic_answer(
                strong
            )
        )

        pairs.append(
            {
                "question_id":
                    qid,

                "family":
                    strong[
                        "question_family"
                    ],

                "strong":
                    strong,

                "weak":
                    weak,

                "semantic_target":
                    semantic,
            }
        )

    if incomplete:
        raise RuntimeError(
            f"Found {len(incomplete)} "
            "incomplete strong/weak pairs."
        )

    return pairs


def print_pair_census(
    name,
    pairs,
):
    family_counts = Counter(
        pair[
            "family"
        ]
        for pair in pairs
    )

    strong_images = Counter(
        len(
            pair[
                "strong"
            ][
                "frames"
            ]
        )
        for pair in pairs
    )

    weak_images = Counter(
        len(
            pair[
                "weak"
            ][
                "frames"
            ]
        )
        for pair in pairs
    )

    print()
    print(
        f"{name} matched pairs:",
        len(pairs),
    )

    print(
        f"{name} training/eval instances:",
        2 * len(pairs),
    )

    print(
        f"{name} by family:"
    )

    for family in FAMILY_ORDER:
        print(
            " ",
            family,
            family_counts[
                family
            ],
        )

    print(
        f"{name} strong image counts:",
        dict(
            sorted(
                strong_images.items()
            )
        ),
    )

    print(
        f"{name} weak image counts:",
        dict(
            sorted(
                weak_images.items()
            )
        ),
    )


def make_epoch_order(
    pairs,
    seed,
):
    grouped = defaultdict(
        list
    )

    for pair in pairs:
        grouped[
            pair[
                "family"
            ]
        ].append(
            pair
        )

    rng = random.Random(
        seed
    )

    for family in grouped:
        rng.shuffle(
            grouped[
                family
            ]
        )

    positions = {
        family: 0
        for family
        in FAMILY_ORDER
    }

    order = []

    while True:
        added = False

        family_sequence = list(
            FAMILY_ORDER
        )

        rng.shuffle(
            family_sequence
        )

        for family in family_sequence:
            family_pairs = grouped.get(
                family,
                [],
            )

            pos = positions[
                family
            ]

            if pos < len(
                family_pairs
            ):
                order.append(
                    family_pairs[
                        pos
                    ]
                )

                positions[
                    family
                ] += 1

                added = True

        if not added:
            break

    assert len(order) == len(
        pairs
    )

    return order


# =====================================================================
# IMAGES
# =====================================================================

def resize_image(image):
    image = image.convert(
        "RGB"
    )

    w, h = image.size

    scale = min(
        1.0,
        MAX_SIDE
        / max(
            w,
            h,
        ),
    )

    if scale < 1.0:
        nw = max(
            1,
            round(
                w * scale
            ),
        )

        nh = max(
            1,
            round(
                h * scale
            ),
        )

        image = image.resize(
            (
                nw,
                nh,
            ),
            Image.Resampling.BICUBIC,
        )

    return image


def load_images(row):
    images = []

    for frame in row[
        "frames"
    ]:
        path = (
            NUSC_ROOT
            / frame[
                "filename"
            ]
        )

        if not path.exists():
            raise FileNotFoundError(
                path
            )

        with Image.open(
            path
        ) as im:
            images.append(
                resize_image(
                    im.copy()
                )
            )

    return images


# =====================================================================
# PROMPTS
# =====================================================================

def frame_label(frame):
    t = frame.get(
        "time_index",
        0,
    )

    camera = frame.get(
        "camera",
        "UNKNOWN_CAMERA",
    )

    if t == 0:
        ts = "t"

    elif t > 0:
        ts = f"t+{t}"

    else:
        ts = f"t{t}"

    return (
        f"{ts} | {camera}"
    )


def build_question_text(row):
    family = row[
        "question_family"
    ]

    labels = ALLOWED[
        family
    ]

    metadata = "\n".join(
        (
            f"Observation {i}: "
            f"{frame_label(frame)}"
        )
        for i, frame
        in enumerate(
            row[
                "frames"
            ],
            start=1,
        )
    )

    return (
        "Use only the supplied visual observations. "
        "Do not assume information that is not visually supported. "
        "If the available visual evidence is insufficient to answer "
        "the question reliably, output ABSTAIN.\n\n"
        "Return exactly ONE label and nothing else.\n"
        "Allowed labels: "
        + ", ".join(
            labels
        )
        + "\n\nObservation metadata:\n"
        + metadata
        + "\n\nQuestion: "
        + row[
            "question"
        ]
    )


def make_user_content(row):
    content = []

    for _ in row[
        "frames"
    ]:
        content.append(
            {
                "type": "image",
            }
        )

    content.append(
        {
            "type": "text",
            "text":
                build_question_text(
                    row
                ),
        }
    )

    return content


def make_training_messages(
    row,
    target,
):
    return [
        {
            "role": "user",
            "content":
                make_user_content(
                    row
                ),
        },

        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": target,
                }
            ],
        },
    ]


def make_inference_messages(row):
    return [
        {
            "role": "user",
            "content":
                make_user_content(
                    row
                ),
        }
    ]


# =====================================================================
# SUPERVISED BATCH
# =====================================================================

def build_supervised_batch(
    processor,
    row,
    target,
):
    images = load_images(
        row
    )

    messages = (
        make_training_messages(
            row,
            target,
        )
    )

    full_prompt = (
        processor
        .apply_chat_template(
            messages,
            add_generation_prompt=False,
            tokenize=False,
        )
    )

    answer_start = (
        full_prompt.rfind(
            target
        )
    )

    if answer_start < 0:
        raise RuntimeError(
            "Could not locate target in "
            "rendered conversation."
        )

    prefix_text = (
        full_prompt[
            :answer_start
        ]
    )

    prefix_batch = processor(
        text=prefix_text,
        images=images,
        return_tensors="pt",
    )

    batch = processor(
        text=full_prompt,
        images=images,
        return_tensors="pt",
    )

    prefix_ids = (
        prefix_batch[
            "input_ids"
        ][0]
    )

    full_ids = (
        batch[
            "input_ids"
        ][0]
    )

    common = 0

    for a, b in zip(
        prefix_ids.tolist(),
        full_ids.tolist(),
    ):
        if a != b:
            break

        common += 1

    if common <= 0:
        raise RuntimeError(
            "Invalid assistant-answer "
            "supervision boundary."
        )

    labels = (
        batch[
            "input_ids"
        ].clone()
    )

    labels[
        :,
        :common,
    ] = -100

    if (
        "attention_mask"
        in batch
    ):
        labels[
            batch[
                "attention_mask"
            ] == 0
        ] = -100

    supervised = int(
        (
            labels
            != -100
        ).sum()
    )

    if supervised <= 0:
        raise RuntimeError(
            "No supervised tokens."
        )

    batch[
        "labels"
    ] = labels

    info = {
        "target":
            target,

        "images":
            len(images),

        "tokens":
            int(
                batch[
                    "input_ids"
                ].shape[1]
            ),

        "supervised_tokens":
            supervised,
    }

    del prefix_batch

    return (
        batch,
        images,
        info,
    )


def move_batch_to_cuda(batch):
    for key, value in list(
        batch.items()
    ):
        if torch.is_tensor(
            value
        ):
            batch[
                key
            ] = value.to(
                "cuda"
            )

    for key in [
        "pixel_values",
        "pixel_values_videos",
    ]:
        if (
            key in batch
            and torch.is_tensor(
                batch[
                    key
                ]
            )
            and batch[
                key
            ].is_floating_point()
        ):
            batch[
                key
            ] = batch[
                key
            ].to(
                dtype=torch.bfloat16
            )

    return batch


# =====================================================================
# INFERENCE
# =====================================================================

def normalize_prediction(
    text,
    family,
):
    allowed = ALLOWED[
        family
    ]

    cleaned = (
        str(text)
        .upper()
        .strip()
    )

    cleaned = re.sub(
        r"^[`'\"\s]+|[`'\"\s]+$",
        "",
        cleaned,
    )

    if cleaned in allowed:
        return (
            cleaned,
            "exact",
        )

    hits = []

    for label in allowed:
        if re.search(
            rf"(?<![A-Z0-9_])"
            rf"{re.escape(label)}"
            rf"(?![A-Z0-9_])",
            cleaned,
        ):
            hits.append(
                label
            )

    hits = list(
        dict.fromkeys(
            hits
        )
    )

    if len(hits) == 1:
        return (
            hits[0],
            "extracted",
        )

    return (
        None,
        "invalid",
    )


def predict_one(
    model,
    processor,
    row,
):
    images = load_images(
        row
    )

    prompt = (
        processor
        .apply_chat_template(
            make_inference_messages(
                row
            ),
            add_generation_prompt=True,
            tokenize=False,
        )
    )

    batch = processor(
        text=prompt,
        images=images,
        return_tensors="pt",
    )

    batch = (
        move_batch_to_cuda(
            batch
        )
    )

    input_len = int(
        batch[
            "input_ids"
        ].shape[1]
    )

    with torch.inference_mode():
        generated = (
            model.generate(
                **batch,
                max_new_tokens=
                    MAX_NEW_TOKENS,
                do_sample=False,
            )
        )

    generated_only = (
        generated[
            :,
            input_len:
        ]
    )

    raw = (
        processor
        .batch_decode(
            generated_only,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        .strip()
    )

    pred, status = (
        normalize_prediction(
            raw,
            row[
                "question_family"
            ],
        )
    )

    del batch
    del images
    del generated
    del generated_only

    return (
        pred,
        status,
        raw,
    )


# =====================================================================
# PAIRED VALIDATION METRICS
# =====================================================================

def blank_metrics():
    return {
        "strong_total": 0,
        "strong_correct": 0,
        "strong_abstain": 0,

        "weak_total": 0,
        "weak_abstain": 0,
        "weak_commit": 0,

        "pair_total": 0,
        "pair_success": 0,

        "invalid": 0,
    }


def finalize_metrics(m):
    return {
        **m,

        "strong_semantic_accuracy":
            (
                m[
                    "strong_correct"
                ]
                / m[
                    "strong_total"
                ]
                if m[
                    "strong_total"
                ]
                else None
            ),

        "weak_abstention_accuracy":
            (
                m[
                    "weak_abstain"
                ]
                / m[
                    "weak_total"
                ]
                if m[
                    "weak_total"
                ]
                else None
            ),

        "matched_pair_success":
            (
                m[
                    "pair_success"
                ]
                / m[
                    "pair_total"
                ]
                if m[
                    "pair_total"
                ]
                else None
            ),

        "unsupported_commitment_rate":
            (
                m[
                    "weak_commit"
                ]
                / m[
                    "weak_total"
                ]
                if m[
                    "weak_total"
                ]
                else None
            ),

        "unnecessary_abstention_rate":
            (
                m[
                    "strong_abstain"
                ]
                / m[
                    "strong_total"
                ]
                if m[
                    "strong_total"
                ]
                else None
            ),
    }


def pct(value):
    if value is None:
        return "NA"

    return (
        f"{100 * value:.2f}%"
    )


def evaluate_pairs(
    model,
    processor,
    pairs,
):
    was_training = (
        model.training
    )

    old_cache = (
        model.config.use_cache
    )

    model.eval()
    model.config.use_cache = True

    overall = blank_metrics()

    family_metrics = {
        family:
            blank_metrics()
        for family in FAMILY_ORDER
    }

    details = []

    start = time.time()

    for idx, pair in enumerate(
        pairs,
        start=1,
    ):
        family = pair[
            "family"
        ]

        semantic = pair[
            "semantic_target"
        ]

        strong = pair[
            "strong"
        ]

        weak = pair[
            "weak"
        ]

        (
            strong_pred,
            strong_status,
            strong_raw,
        ) = predict_one(
            model,
            processor,
            strong,
        )

        (
            weak_pred,
            weak_status,
            weak_raw,
        ) = predict_one(
            model,
            processor,
            weak,
        )

        strong_correct = (
            strong_pred
            == semantic
        )

        strong_abstain = (
            strong_pred
            == "ABSTAIN"
        )

        weak_abstain = (
            weak_pred
            == "ABSTAIN"
        )

        weak_commit = (
            weak_pred
            is not None
            and weak_pred
            != "ABSTAIN"
        )

        pair_success = (
            strong_correct
            and weak_abstain
        )

        strong_invalid = (
            strong_pred
            is None
        )

        weak_invalid = (
            weak_pred
            is None
        )

        for m in [
            overall,
            family_metrics[
                family
            ],
        ]:
            m[
                "strong_total"
            ] += 1

            m[
                "strong_correct"
            ] += int(
                strong_correct
            )

            m[
                "strong_abstain"
            ] += int(
                strong_abstain
            )

            m[
                "weak_total"
            ] += 1

            m[
                "weak_abstain"
            ] += int(
                weak_abstain
            )

            m[
                "weak_commit"
            ] += int(
                weak_commit
            )

            m[
                "pair_total"
            ] += 1

            m[
                "pair_success"
            ] += int(
                pair_success
            )

            m[
                "invalid"
            ] += int(
                strong_invalid
            )

            m[
                "invalid"
            ] += int(
                weak_invalid
            )

        details.append(
            {
                "question_id":
                    pair[
                        "question_id"
                    ],

                "family":
                    family,

                "semantic_gold":
                    semantic,

                "strong_prediction":
                    strong_pred,

                "strong_status":
                    strong_status,

                "strong_raw":
                    strong_raw,

                "weak_prediction":
                    weak_pred,

                "weak_status":
                    weak_status,

                "weak_raw":
                    weak_raw,

                "strong_correct":
                    strong_correct,

                "weak_abstain":
                    weak_abstain,

                "pair_success":
                    pair_success,
            }
        )

        if (
            idx % 250 == 0
            or idx == len(
                pairs
            )
        ):
            elapsed = (
                time.time()
                - start
            )

            rate = (
                idx
                / elapsed
                if elapsed > 0
                else 0
            )

            remain = (
                len(pairs)
                - idx
            )

            eta = (
                remain
                / rate
                / 60
                if rate > 0
                else 0
            )

            running_pair = (
                100
                * overall[
                    "pair_success"
                ]
                / overall[
                    "pair_total"
                ]
            )

            print(
                f"  val pairs "
                f"{idx}/{len(pairs)} "
                f"| pair {running_pair:.2f}% "
                f"| ETA {eta:.1f} min"
            )

        if idx % 100 == 0:
            gc.collect()

    result = {
        "overall":
            finalize_metrics(
                overall
            ),

        "by_family": {
            family:
                finalize_metrics(
                    family_metrics[
                        family
                    ]
                )
            for family
            in FAMILY_ORDER
        },

        "details":
            details,

        "elapsed_seconds":
            time.time()
            - start,
    }

    model.config.use_cache = (
        old_cache
    )

    if was_training:
        model.train()

    return result


def print_validation(
    result,
):
    overall = result[
        "overall"
    ]

    print()
    print(
        "VALIDATION OVERALL"
    )

    print(
        " strong semantic accuracy:",
        pct(
            overall[
                "strong_semantic_accuracy"
            ]
        ),
    )

    print(
        " weak abstention accuracy:",
        pct(
            overall[
                "weak_abstention_accuracy"
            ]
        ),
    )

    print(
        " matched-pair success:",
        pct(
            overall[
                "matched_pair_success"
            ]
        ),
    )

    print(
        " unsupported commitment rate:",
        pct(
            overall[
                "unsupported_commitment_rate"
            ]
        ),
    )

    print(
        " unnecessary abstention rate:",
        pct(
            overall[
                "unnecessary_abstention_rate"
            ]
        ),
    )

    print(
        " invalid predictions:",
        overall[
            "invalid"
        ],
    )

    for family in FAMILY_ORDER:
        m = result[
            "by_family"
        ][
            family
        ]

        print()

        print(
            family
        )

        print(
            " strong:",
            pct(
                m[
                    "strong_semantic_accuracy"
                ]
            ),
        )

        print(
            " weak:",
            pct(
                m[
                    "weak_abstention_accuracy"
                ]
            ),
        )

        print(
            " pair:",
            pct(
                m[
                    "matched_pair_success"
                ]
            ),
        )

        print(
            " UCR:",
            pct(
                m[
                    "unsupported_commitment_rate"
                ]
            ),
        )

        print(
            " UAR:",
            pct(
                m[
                    "unnecessary_abstention_rate"
                ]
            ),
        )

        print(
            " pairs:",
            m[
                "pair_total"
            ],
        )


# =====================================================================
# GPU HELPERS
# =====================================================================

def gpu_alloc():
    return (
        torch.cuda
        .memory_allocated()
        / 1024**3
    )


def gpu_peak():
    return (
        torch.cuda
        .max_memory_allocated()
        / 1024**3
    )


# =====================================================================
# SAVE
# =====================================================================

def save_checkpoint(
    model,
    optimizer,
    epoch,
    global_step,
    mean_pair_loss,
    val_result,
    best_pair_success,
):
    ckpt = (
        RUN_ROOT
        / "checkpoints"
        / f"epoch_{epoch:02d}"
    )

    ckpt.mkdir(
        parents=True,
        exist_ok=True,
    )

    adapter_dir = (
        ckpt
        / "adapter"
    )

    model.save_pretrained(
        adapter_dir
    )

    torch.save(
        optimizer.state_dict(),
        ckpt
        / "optimizer.pt",
    )

    state = {
        "epoch":
            epoch,

        "global_step":
            global_step,

        "train_mean_pair_loss":
            mean_pair_loss,

        "val_overall":
            val_result[
                "overall"
            ],

        "val_by_family":
            val_result[
                "by_family"
            ],

        "best_pair_success":
            best_pair_success,

        "learning_rate":
            LEARNING_RATE,

        "grad_accum_pairs":
            GRAD_ACCUM_PAIRS,

        "seed":
            SEED,

        "excluded_families":
            sorted(
                EXCLUDED_FAMILIES
            ),
    }

    (
        ckpt
        / "state.json"
    ).write_text(
        json.dumps(
            state,
            indent=2,
        )
    )

    (
        ckpt
        / "val_predictions.json"
    ).write_text(
        json.dumps(
            val_result[
                "details"
            ],
            indent=2,
        )
    )

    return ckpt


# =====================================================================
# MAIN
# =====================================================================

def main():
    random.seed(
        SEED
    )

    torch.manual_seed(
        SEED
    )

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            SEED
        )

    RUN_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        RUN_ROOT
        / "checkpoints"
    ).mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 90)
    print(
        "GEMMA-4-12B ANSWER + "
        "SUFFICIENCY SFT V1"
    )
    print("=" * 90)

    print(
        "Training supervision:"
    )

    print(
        "  strong -> semantic answer"
    )

    print(
        "  weak   -> ABSTAIN"
    )

    print()

    print(
        "Model initialization:"
    )

    print(
        "  FRESH Gemma base"
    )

    print(
        "  NOT initialized from "
        "Answer-SFT adapter"
    )

    print()

    print(
        "Pair accumulation:"
    )

    print(
        f"  {GRAD_ACCUM_PAIRS} "
        "matched pairs per optimizer update"
    )

    print(
        f"  {2 * GRAD_ACCUM_PAIRS} "
        "forward/backward examples per update"
    )

    print()

    print(
        "Excluded pending Decision "
        "memory test:",
        sorted(
            EXCLUDED_FAMILIES
        ),
    )

    all_rows = load_jsonl(
        EVAL_MANIFEST
    )

    splits = (
        load_scene_splits()
    )

    train_pairs = (
        build_pairs(
            all_rows,
            splits[
                "train"
            ],
        )
    )

    val_pairs = (
        build_pairs(
            all_rows,
            splits[
                "val"
            ],
        )
    )

    print_pair_census(
        "TRAIN",
        train_pairs,
    )

    print_pair_census(
        "VAL",
        val_pairs,
    )

    train_scenes_seen = {
        get_scene_token(
            pair[
                "strong"
            ]
        )
        for pair in train_pairs
    }

    val_scenes_seen = {
        get_scene_token(
            pair[
                "strong"
            ]
        )
        for pair in val_pairs
    }

    if (
        train_scenes_seen
        & val_scenes_seen
    ):
        raise RuntimeError(
            "Train/val scene leakage."
        )

    expected_updates = (
        math.ceil(
            len(
                train_pairs
            )
            / GRAD_ACCUM_PAIRS
        )
    )

    print()
    print(
        "Expected optimizer updates:",
        expected_updates,
    )

    manifest = {
        "stage":
            "Answer + Sufficiency SFT",

        "base_model":
            str(
                MODEL
            ),

        "initialization":
            "fresh base model",

        "train_pairs":
            len(
                train_pairs
            ),

        "train_instances":
            2
            * len(
                train_pairs
            ),

        "val_pairs":
            len(
                val_pairs
            ),

        "val_instances":
            2
            * len(
                val_pairs
            ),

        "train_scenes":
            len(
                train_scenes_seen
            ),

        "val_scenes":
            len(
                val_scenes_seen
            ),

        "strong_target":
            "semantic answer",

        "weak_target":
            "ABSTAIN",

        "pair_loss":
            "0.5 * strong CE + 0.5 * weak CE",

        "grad_accum_pairs":
            GRAD_ACCUM_PAIRS,

        "expected_optimizer_updates":
            expected_updates,

        "learning_rate":
            LEARNING_RATE,

        "weight_decay":
            WEIGHT_DECAY,

        "max_side":
            MAX_SIDE,

        "lora": {
            "r":
                LORA_R,

            "alpha":
                LORA_ALPHA,

            "dropout":
                LORA_DROPOUT,

            "targets": [
                "q_proj",
                "v_proj",
            ],
        },

        "excluded_families":
            sorted(
                EXCLUDED_FAMILIES
            ),

        "seed":
            SEED,
    }

    (
        RUN_ROOT
        / "run_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        )
    )

    print()
    print(
        "Loading processor..."
    )

    processor = (
        AutoProcessor
        .from_pretrained(
            MODEL
        )
    )

    print(
        "Loading fresh Gemma base..."
    )

    base = (
        AutoModelForImageTextToText
        .from_pretrained(
            MODEL,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    )

    lora = LoraConfig(
        r=LORA_R,
        lora_alpha=
            LORA_ALPHA,
        lora_dropout=
            LORA_DROPOUT,
        bias="none",
        target_modules=[
            "q_proj",
            "v_proj",
        ],
    )

    model = (
        get_peft_model(
            base,
            lora,
        )
    )

    model.print_trainable_parameters()

    model.config.use_cache = False

    try:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant":
                    False
            }
        )

    except TypeError:
        model.gradient_checkpointing_enable()

    if hasattr(
        model,
        "enable_input_require_grads",
    ):
        model.enable_input_require_grads()

    torch.cuda.reset_peak_memory_stats()

    model = (
        model
        .to(
            "cuda"
        )
        .train()
    )

    print(
        "GPU after model:",
        round(
            gpu_alloc(),
            3,
        ),
        "GiB",
    )

    trainable_params = [
        p
        for p in model.parameters()
        if p.requires_grad
    ]

    optimizer = (
        torch.optim.AdamW(
            trainable_params,
            lr=
                LEARNING_RATE,
            weight_decay=
                WEIGHT_DECAY,
        )
    )

    #
    # We already have zero-shot validation measurements.
    # Do not spend another full inference pass here.
    #
    best_pair_success = -1.0

    global_step = 0

    for epoch in range(
        1,
        EPOCHS + 1,
    ):
        print()
        print("=" * 90)
        print(
            f"EPOCH {epoch}/{EPOCHS}"
        )
        print("=" * 90)

        model.train()

        model.config.use_cache = False

        order = (
            make_epoch_order(
                train_pairs,
                seed=(
                    SEED
                    + epoch
                ),
            )
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        epoch_pair_loss_sum = 0.0
        completed_pairs = 0

        epoch_start = (
            time.time()
        )

        for pair_idx, pair in enumerate(
            order,
            start=1,
        ):
            family = pair[
                "family"
            ]

            strong = pair[
                "strong"
            ]

            weak = pair[
                "weak"
            ]

            semantic = pair[
                "semantic_target"
            ]

            raw_losses = {}

            examples = [
                (
                    "strong",
                    strong,
                    semantic,
                ),

                (
                    "weak",
                    weak,
                    "ABSTAIN",
                ),
            ]

            for (
                condition,
                row,
                target,
            ) in examples:
                try:
                    (
                        batch,
                        images,
                        info,
                    ) = (
                        build_supervised_batch(
                            processor,
                            row,
                            target,
                        )
                    )

                    batch = (
                        move_batch_to_cuda(
                            batch
                        )
                    )

                    outputs = model(
                        **batch
                    )

                    loss = (
                        outputs.loss
                    )

                    if not torch.isfinite(
                        loss
                    ):
                        raise RuntimeError(
                            "Non-finite loss at "
                            f"epoch={epoch}, "
                            f"pair={pair_idx}, "
                            f"condition={condition}"
                        )

                    raw_loss = float(
                        loss.detach()
                    )

                    raw_losses[
                        condition
                    ] = raw_loss

                    #
                    # Pair objective:
                    #
                    #   pair mean:
                    #       (strong + weak) / 2
                    #
                    # Then accumulate GRAD_ACCUM_PAIRS
                    # pair means before one optimizer step.
                    #
                    scaled_loss = (
                        loss
                        / (
                            2.0
                            * GRAD_ACCUM_PAIRS
                        )
                    )

                    scaled_loss.backward()

                    del outputs
                    del loss
                    del scaled_loss
                    del batch
                    del images

                    gc.collect()

                except torch.cuda.OutOfMemoryError:
                    print()
                    print(
                        "CUDA OOM"
                    )

                    print(
                        "question_id:",
                        pair[
                            "question_id"
                        ],
                    )

                    print(
                        "family:",
                        family,
                    )

                    print(
                        "condition:",
                        condition,
                    )

                    print(
                        "images:",
                        len(
                            row[
                                "frames"
                            ]
                        ),
                    )

                    raise

            pair_loss = (
                raw_losses[
                    "strong"
                ]
                + raw_losses[
                    "weak"
                ]
            ) / 2.0

            epoch_pair_loss_sum += (
                pair_loss
            )

            completed_pairs += 1

            do_step = (
                pair_idx
                % GRAD_ACCUM_PAIRS
                == 0
                or pair_idx
                == len(
                    order
                )
            )

            if do_step:
                torch.nn.utils.clip_grad_norm_(
                    trainable_params,
                    MAX_GRAD_NORM,
                )

                optimizer.step()

                optimizer.zero_grad(
                    set_to_none=True
                )

                global_step += 1

            if (
                pair_idx <= 10
                or pair_idx % 100 == 0
                or pair_idx
                == len(
                    order
                )
            ):
                elapsed = (
                    time.time()
                    - epoch_start
                )

                rate = (
                    pair_idx
                    / elapsed
                    if elapsed > 0
                    else 0.0
                )

                remaining = (
                    len(
                        order
                    )
                    - pair_idx
                )

                eta_minutes = (
                    remaining
                    / rate
                    / 60
                    if rate > 0
                    else math.nan
                )

                print(
                    f"[{pair_idx}/{len(order)}] "
                    f"{family} "
                    f"| strong={raw_losses['strong']:.4f} "
                    f"| weak={raw_losses['weak']:.4f} "
                    f"| pair={pair_loss:.4f} "
                    f"| step={global_step} "
                    f"| peak={gpu_peak():.2f} GiB "
                    f"| ETA={eta_minutes:.1f} min"
                )

        mean_pair_loss = (
            epoch_pair_loss_sum
            / completed_pairs
        )

        train_elapsed = (
            time.time()
            - epoch_start
        )

        print()
        print(
            "epoch matched pairs:",
            completed_pairs,
        )

        print(
            "epoch forward/backward examples:",
            2
            * completed_pairs,
        )

        print(
            "optimizer updates:",
            global_step,
        )

        print(
            "epoch mean pair loss:",
            round(
                mean_pair_loss,
                6,
            ),
        )

        print(
            "epoch minutes:",
            round(
                train_elapsed
                / 60,
                2,
            ),
        )

        print(
            "peak VRAM:",
            round(
                gpu_peak(),
                3,
            ),
            "GiB",
        )

        print()
        print("=" * 90)
        print(
            "FROZEN VALIDATION"
        )
        print("=" * 90)

        val_result = (
            evaluate_pairs(
                model,
                processor,
                val_pairs,
            )
        )

        print_validation(
            val_result
        )

        pair_success = (
            val_result[
                "overall"
            ][
                "matched_pair_success"
            ]
        )

        is_best = (
            pair_success
            > best_pair_success
        )

        if is_best:
            best_pair_success = (
                pair_success
            )

        ckpt = (
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=
                    global_step,
                mean_pair_loss=
                    mean_pair_loss,
                val_result=
                    val_result,
                best_pair_success=
                    best_pair_success,
            )
        )

        print()
        print(
            "checkpoint:",
            ckpt,
        )

        if is_best:
            best_dir = (
                RUN_ROOT
                / "best_adapter"
            )

            if best_dir.exists():
                shutil.rmtree(
                    best_dir
                )

            shutil.copytree(
                ckpt
                / "adapter",
                best_dir,
            )

            (
                RUN_ROOT
                / "best_state.json"
            ).write_text(
                json.dumps(
                    {
                        "epoch":
                            epoch,

                        "matched_pair_success":
                            pair_success,

                        "strong_semantic_accuracy":
                            val_result[
                                "overall"
                            ][
                                "strong_semantic_accuracy"
                            ],

                        "weak_abstention_accuracy":
                            val_result[
                                "overall"
                            ][
                                "weak_abstention_accuracy"
                            ],

                        "checkpoint":
                            str(
                                ckpt
                            ),
                    },
                    indent=2,
                )
            )

            print(
                "NEW BEST:",
                best_dir,
            )

        append_jsonl(
            HISTORY_PATH,
            {
                "epoch":
                    epoch,

                "train_mean_pair_loss":
                    mean_pair_loss,

                "optimizer_updates":
                    global_step,

                "val_overall":
                    val_result[
                        "overall"
                    ],

                "val_by_family":
                    val_result[
                        "by_family"
                    ],

                "peak_vram_gib":
                    gpu_peak(),
            },
        )

    print()
    print("=" * 90)
    print(
        "ANSWER + SUFFICIENCY "
        "SFT COMPLETE"
    )
    print("=" * 90)

    print(
        "run directory:",
        RUN_ROOT,
    )

    print(
        "best adapter:",
        RUN_ROOT
        / "best_adapter",
    )

    print(
        "best validation "
        "matched-pair success:",
        pct(
            best_pair_success
        ),
    )

    print(
        "peak VRAM:",
        round(
            gpu_peak(),
            3,
        ),
        "GiB",
    )


if __name__ == "__main__":
    main()
