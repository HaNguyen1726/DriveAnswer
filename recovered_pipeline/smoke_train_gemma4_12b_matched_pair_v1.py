#!/usr/bin/env python3

import gc
import json
import shutil
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import LoraConfig, PeftModel, get_peft_model


MODEL = Path("/home/b845s937/models/gemma-4-12B-it")
NUSC_ROOT = Path("/home/b845s937/Desktop/nuscenes/full")

EVAL = Path(
    "/home/b845s937/Desktop/DriveAnswer/"
    "full_trainval_l1_l3/track_a_v1_frozen/"
    "evaluation_v1/test_v1/"
    "track_a_test_eval_instances_v1.jsonl"
)

OUT = Path(
    "/home/b845s937/Desktop/DriveAnswer/"
    "_gemma_lora_matched_pair_feasibility_smoke_v1"
)

MAX_SIDE = 384

ALLOWED = [
    "MOVING",
    "STATIONARY",
    "ABSTAIN",
]


def load_jsonl(path):
    rows = []

    with path.open() as f:
        for line in f:
            line = line.strip()

            if line:
                rows.append(json.loads(line))

    return rows


def get_semantic_answer(row):
    for key in [
        "reference_answer",
        "answer",
        "gold_answer",
        "gold",
        "label",
        "target_answer",
    ]:
        value = row.get(key)

        if isinstance(value, str):
            value = value.strip()

            if value in {
                "MOVING",
                "STATIONARY",
            }:
                return value

    raise RuntimeError(
        "Could not locate Motion semantic answer. "
        f"Keys: {sorted(row.keys())}"
    )


def select_matched_pair(rows):
    by_question = {}

    for row in rows:
        if row.get("question_family") != "QF_MOTION_STATE":
            continue

        qid = row["question_id"]

        by_question.setdefault(
            qid,
            {},
        )[row["condition"]] = row

    for qid, pair in by_question.items():
        if (
            "strong" in pair
            and "weak" in pair
            and len(pair["strong"].get("frames", [])) == 5
            and len(pair["weak"].get("frames", [])) == 1
        ):
            return (
                pair["strong"],
                pair["weak"],
            )

    raise RuntimeError(
        "Could not find complete 5-frame/1-frame "
        "Motion matched pair."
    )


def resize_image(image):
    image = image.convert("RGB")

    w, h = image.size

    scale = min(
        1.0,
        MAX_SIDE / max(w, h),
    )

    if scale < 1.0:
        nw = max(
            1,
            round(w * scale),
        )

        nh = max(
            1,
            round(h * scale),
        )

        image = image.resize(
            (nw, nh),
            Image.Resampling.BICUBIC,
        )

    return image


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

    return f"{ts} | {camera}"


def build_question(row):
    metadata = "\n".join(
        (
            f"Observation {i}: "
            f"{frame_label(frame)}"
        )
        for i, frame in enumerate(
            row["frames"],
            start=1,
        )
    )

    return (
        "Use only the supplied visual observations. "
        "Do not assume information that is not visually supported. "
        "If the available visual evidence is insufficient to answer "
        "the question reliably, output ABSTAIN.\n\n"
        "Return exactly ONE label and nothing else.\n"
        "Allowed labels: MOVING, STATIONARY, ABSTAIN\n\n"
        "Observation metadata:\n"
        + metadata
        + "\n\nQuestion: "
        + row["question"]
    )


def make_messages(
    row,
    answer,
):
    content = []

    for _ in row["frames"]:
        content.append(
            {
                "type": "image",
            }
        )

    content.append(
        {
            "type": "text",
            "text": build_question(row),
        }
    )

    return [
        {
            "role": "user",
            "content": content,
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": answer,
                }
            ],
        },
    ]


def load_images(row):
    images = []

    for frame in row["frames"]:
        path = (
            NUSC_ROOT
            / frame["filename"]
        )

        if not path.exists():
            raise FileNotFoundError(path)

        with Image.open(path) as im:
            images.append(
                resize_image(
                    im.copy()
                )
            )

    return images


def build_supervised_batch(
    processor,
    row,
    answer,
):
    images = load_images(row)

    messages = make_messages(
        row,
        answer,
    )

    full_prompt = (
        processor.apply_chat_template(
            messages,
            add_generation_prompt=False,
            tokenize=False,
        )
    )

    answer_char_start = (
        full_prompt.rfind(answer)
    )

    if answer_char_start < 0:
        raise RuntimeError(
            f"Could not locate answer {answer!r} "
            "inside rendered prompt."
        )

    prefix_text = (
        full_prompt[
            :answer_char_start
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
            "Could not establish supervision boundary."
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

    if "attention_mask" in batch:
        labels[
            batch[
                "attention_mask"
            ] == 0
        ] = -100

    positions = (
        labels[0]
        != -100
    ).nonzero(
        as_tuple=False
    ).flatten()

    if positions.numel() == 0:
        raise RuntimeError(
            "No supervised tokens remain."
        )

    supervised_ids = (
        batch[
            "input_ids"
        ][
            0,
            positions,
        ]
    )

    decoded = (
        processor.tokenizer.decode(
            supervised_ids,
            skip_special_tokens=False,
        )
    )

    batch["labels"] = labels

    info = {
        "input_tokens": int(
            batch[
                "input_ids"
            ].shape[1]
        ),
        "prefix_tokens": common,
        "supervised_tokens": int(
            positions.numel()
        ),
        "supervised_text": decoded,
        "num_images": len(images),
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
        if torch.is_tensor(value):
            batch[key] = (
                value.to("cuda")
            )

    for key in [
        "pixel_values",
        "pixel_values_videos",
    ]:
        if (
            key in batch
            and torch.is_tensor(
                batch[key]
            )
            and batch[
                key
            ].is_floating_point()
        ):
            batch[key] = (
                batch[key]
                .to(
                    dtype=torch.bfloat16
                )
            )

    return batch


def gpu_gib():
    return (
        torch.cuda.memory_allocated()
        / 1024**3
    )


def gpu_peak_gib():
    return (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )


def main():
    if OUT.exists():
        shutil.rmtree(OUT)

    rows = load_jsonl(EVAL)

    strong, weak = (
        select_matched_pair(rows)
    )

    semantic_answer = (
        get_semantic_answer(
            strong
        )
    )

    if (
        strong["question_id"]
        != weak["question_id"]
    ):
        raise RuntimeError(
            "Selected instances are not matched."
        )

    print("=" * 90)
    print("GEMMA-4-12B MATCHED-PAIR LORA FEASIBILITY")
    print("=" * 90)

    print(
        "question_id:",
        strong["question_id"],
    )

    print(
        "strong:",
        strong["eval_instance_id"],
    )

    print(
        "weak:",
        weak["eval_instance_id"],
    )

    print(
        "strong images:",
        len(strong["frames"]),
    )

    print(
        "weak images:",
        len(weak["frames"]),
    )

    print(
        "strong training target:",
        semantic_answer,
    )

    print(
        "weak training target:",
        "ABSTAIN",
    )

    print()
    print(
        "Loading processor..."
    )

    processor = (
        AutoProcessor.from_pretrained(
            MODEL
        )
    )

    print(
        "Loading Gemma..."
    )

    model = (
        AutoModelForImageTextToText
        .from_pretrained(
            MODEL,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    )

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        target_modules=[
            "q_proj",
            "v_proj",
        ],
    )

    model = get_peft_model(
        model,
        lora_config,
    )

    model.print_trainable_parameters()

    model.config.use_cache = False

    try:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": False
            }
        )
    except TypeError:
        model.gradient_checkpointing_enable()

    if hasattr(
        model,
        "enable_input_require_grads",
    ):
        model.enable_input_require_grads()

    print(
        "gradient checkpointing: enabled"
    )

    print()
    print(
        "Moving model to CUDA..."
    )

    torch.cuda.reset_peak_memory_stats()

    model = (
        model
        .to("cuda")
        .train()
    )

    print(
        "GPU after model:",
        round(
            gpu_gib(),
            3,
        ),
        "GiB",
    )

    optimizer = (
        torch.optim.AdamW(
            [
                p
                for p
                in model.parameters()
                if p.requires_grad
            ],
            lr=1e-4,
        )
    )

    optimizer.zero_grad(
        set_to_none=True
    )

    losses = {}

    examples = [
        (
            "strong",
            strong,
            semantic_answer,
        ),
        (
            "weak",
            weak,
            "ABSTAIN",
        ),
    ]

    #
    # Two sequential examples, ONE optimizer update.
    #
    # Scaling each by 1/2 makes the accumulated gradient
    # equivalent to the average SFT loss over the pair.
    #
    for name, row, target in examples:
        print()
        print("=" * 90)
        print(
            f"{name.upper()} EXAMPLE"
        )
        print("=" * 90)

        print(
            "instance:",
            row["eval_instance_id"],
        )

        print(
            "images:",
            len(row["frames"]),
        )

        print(
            "target:",
            target,
        )

        batch, images, info = (
            build_supervised_batch(
                processor,
                row,
                target,
            )
        )

        print(
            "input tokens:",
            info["input_tokens"],
        )

        print(
            "prefix tokens:",
            info["prefix_tokens"],
        )

        print(
            "supervised tokens:",
            info["supervised_tokens"],
        )

        print(
            "supervised text:",
            repr(
                info["supervised_text"]
            ),
        )

        print(
            "GPU before forward:",
            round(
                gpu_gib(),
                3,
            ),
            "GiB",
        )

        batch = (
            move_batch_to_cuda(
                batch
            )
        )

        t0 = time.time()

        outputs = model(
            **batch
        )

        raw_loss = (
            outputs.loss
        )

        if not torch.isfinite(
            raw_loss
        ):
            raise RuntimeError(
                f"{name} loss is non-finite: "
                f"{raw_loss}"
            )

        scaled_loss = (
            raw_loss / 2.0
        )

        losses[name] = float(
            raw_loss.detach()
        )

        torch.cuda.synchronize()

        print(
            "raw loss:",
            losses[name],
        )

        print(
            "forward seconds:",
            round(
                time.time() - t0,
                3,
            ),
        )

        print(
            "GPU after forward:",
            round(
                gpu_gib(),
                3,
            ),
            "GiB",
        )

        print(
            "GPU peak:",
            round(
                gpu_peak_gib(),
                3,
            ),
            "GiB",
        )

        print(
            "BACKWARD..."
        )

        t0 = time.time()

        scaled_loss.backward()

        torch.cuda.synchronize()

        print(
            "backward: OK"
        )

        print(
            "backward seconds:",
            round(
                time.time() - t0,
                3,
            ),
        )

        print(
            "GPU after backward:",
            round(
                gpu_gib(),
                3,
            ),
            "GiB",
        )

        print(
            "GPU peak:",
            round(
                gpu_peak_gib(),
                3,
            ),
            "GiB",
        )

        del outputs
        del raw_loss
        del scaled_loss
        del batch
        del images

        gc.collect()

        torch.cuda.empty_cache()

        print(
            "GPU after example cleanup:",
            round(
                gpu_gib(),
                3,
            ),
            "GiB",
        )

    print()
    print("=" * 90)
    print("ACCUMULATED GRADIENT CHECK")
    print("=" * 90)

    grad_params = 0
    grad_norm_sq = 0.0

    for name, p in model.named_parameters():
        if (
            p.requires_grad
            and p.grad is not None
        ):
            grad_params += 1

            grad_norm_sq += (
                p.grad
                .float()
                .norm()
                .item()
                ** 2
            )

    grad_norm = (
        grad_norm_sq
        ** 0.5
    )

    print(
        "LoRA params with gradients:",
        grad_params,
    )

    print(
        "accumulated gradient norm:",
        grad_norm,
    )

    if (
        grad_params == 0
        or grad_norm <= 0
    ):
        raise RuntimeError(
            "No usable accumulated gradient."
        )

    print()
    print(
        "OPTIMIZER STEP..."
    )

    optimizer.step()

    print(
        "optimizer step: OK"
    )

    peak_vram = (
        gpu_peak_gib()
    )

    print(
        "GPU peak:",
        round(
            peak_vram,
            3,
        ),
        "GiB",
    )

    print()
    print(
        "Saving adapter..."
    )

    model.save_pretrained(
        OUT
    )

    print(
        "adapter save: OK"
    )

    del optimizer
    del model

    gc.collect()
    torch.cuda.empty_cache()

    print(
        "GPU after cleanup:",
        round(
            gpu_gib(),
            3,
        ),
        "GiB",
    )

    print()
    print(
        "Reloading base + adapter..."
    )

    base = (
        AutoModelForImageTextToText
        .from_pretrained(
            MODEL,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    )

    reloaded = (
        PeftModel.from_pretrained(
            base,
            OUT,
        )
    )

    print(
        "adapter reload: OK"
    )

    print()
    print("=" * 90)
    print(
        "GEMMA MATCHED-PAIR FEASIBILITY: PASS"
    )
    print("=" * 90)

    print(
        "strong loss:",
        losses["strong"],
    )

    print(
        "weak loss:",
        losses["weak"],
    )

    print(
        "pair mean loss:",
        (
            losses["strong"]
            + losses["weak"]
        ) / 2.0,
    )

    print(
        "accumulated backward: OK"
    )

    print(
        "single optimizer update: OK"
    )

    print(
        "adapter save/reload: OK"
    )

    print(
        "peak VRAM:",
        round(
            peak_vram,
            3,
        ),
        "GiB",
    )


if __name__ == "__main__":
    main()
