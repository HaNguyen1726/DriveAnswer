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

# Disposable engineering-only adapter.
# Never use this for reported benchmark evaluation.
OUT = Path(
    "/home/b845s937/Desktop/DriveAnswer/"
    "_gemma_lora_5frame_feasibility_smoke_v1"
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


def get_gold(row):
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

            if value:
                return value

    raise RuntimeError(
        "Could not find gold-answer field. "
        f"Available keys: {sorted(row.keys())}"
    )


def select_example(rows):
    for row in rows:
        if (
            row.get("question_family") == "QF_MOTION_STATE"
            and row.get("condition") == "strong"
            and len(row.get("frames", [])) == 5
        ):
            return row

    raise RuntimeError(
        "Could not find a five-frame strong Motion-State example."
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


def make_full_messages(
    question,
    answer,
    num_images,
):
    content = []

    for _ in range(num_images):
        content.append(
            {
                "type": "image",
            }
        )

    content.append(
        {
            "type": "text",
            "text": question,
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
    row = select_example(rows)

    answer = get_gold(row)

    if answer not in ALLOWED:
        raise RuntimeError(
            f"Unexpected Motion-State gold answer: {answer}"
        )

    print("=" * 90)
    print("GEMMA-4-12B FIVE-FRAME LORA FEASIBILITY SMOKE")
    print("=" * 90)

    print(
        "instance:",
        row["eval_instance_id"],
    )

    print(
        "family:",
        row["question_family"],
    )

    print(
        "condition:",
        row["condition"],
    )

    print(
        "images:",
        len(row["frames"]),
    )

    print(
        "gold:",
        answer,
    )

    images = []

    print()
    print("IMAGE SEQUENCE:")

    for i, frame in enumerate(
        row["frames"],
        start=1,
    ):
        path = (
            NUSC_ROOT
            / frame["filename"]
        )

        if not path.exists():
            raise FileNotFoundError(path)

        with Image.open(path) as im:
            image = resize_image(
                im.copy()
            )

        images.append(image)

        print(
            i,
            "|",
            frame_label(frame),
            "|",
            path,
            "|",
            image.size,
        )

    question = build_question(row)

    print()
    print("Loading processor...")

    processor = (
        AutoProcessor
        .from_pretrained(
            MODEL
        )
    )

    print("Loading Gemma...")

    t0 = time.time()

    model = (
        AutoModelForImageTextToText
        .from_pretrained(
            MODEL,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        )
    )

    print(
        "CPU load seconds:",
        round(
            time.time() - t0,
            2,
        ),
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

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        "trainable params:",
        trainable,
    )

    print(
        "total params:",
        total,
    )

    print(
        "trainable %:",
        round(
            100.0 * trainable / total,
            6,
        ),
    )

    model.config.use_cache = False

    try:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": False
            }
        )

    except TypeError:
        model.gradient_checkpointing_enable()

    print(
        "gradient checkpointing: enabled"
    )

    if hasattr(
        model,
        "enable_input_require_grads",
    ):
        model.enable_input_require_grads()

        print(
            "input require grads: enabled"
        )

    print()
    print("Moving model to CUDA...")

    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()

    model = (
        model
        .to("cuda")
        .train()
    )

    print(
        "CUDA move seconds:",
        round(
            time.time() - t0,
            2,
        ),
    )

    print(
        "GPU after model:",
        round(
            gpu_gib(),
            3,
        ),
        "GiB",
    )

    full_messages = (
        make_full_messages(
            question,
            answer,
            len(images),
        )
    )

    full_prompt = (
        processor
        .apply_chat_template(
            full_messages,
            add_generation_prompt=False,
            tokenize=False,
        )
    )

    answer_char_start = (
        full_prompt.rfind(answer)
    )

    if answer_char_start < 0:
        raise RuntimeError(
            "Could not locate assistant answer "
            "inside rendered conversation."
        )

    prefix_text = (
        full_prompt[
            :answer_char_start
        ]
    )

    print()
    print(
        "Rendered answer character index:",
        answer_char_start,
    )

    print(
        "Rendered prompt tail:",
        repr(
            full_prompt[-200:]
        ),
    )

    print()
    print(
        "Processing five-image prefix..."
    )

    prefix_batch = processor(
        text=prefix_text,
        images=images,
        return_tensors="pt",
    )

    print(
        "Processing five-image full conversation..."
    )

    full_batch = processor(
        text=full_prompt,
        images=images,
        return_tensors="pt",
    )

    prefix_len = int(
        prefix_batch[
            "input_ids"
        ].shape[1]
    )

    full_len = int(
        full_batch[
            "input_ids"
        ].shape[1]
    )

    print()
    print(
        "prefix token length:",
        prefix_len,
    )

    print(
        "full token length:",
        full_len,
    )

    if prefix_len >= full_len:
        raise RuntimeError(
            "Prefix length is not smaller "
            "than full sequence length."
        )

    prefix_ids = (
        prefix_batch[
            "input_ids"
        ][0]
    )

    full_ids = (
        full_batch[
            "input_ids"
        ][0]
    )

    compare_len = min(
        prefix_len,
        full_len,
    )

    mismatch_positions = (
        prefix_ids[:compare_len]
        != full_ids[:compare_len]
    ).nonzero(
        as_tuple=False
    )

    if len(
        mismatch_positions
    ) > 0:
        first_mismatch = int(
            mismatch_positions[0]
        )

        print(
            "WARNING: first prefix/full "
            "token mismatch at:",
            first_mismatch,
        )

        common = 0

        for a, b in zip(
            prefix_ids.tolist(),
            full_ids.tolist(),
        ):
            if a != b:
                break

            common += 1

        print(
            "longest exact token prefix:",
            common,
        )

        prefix_len = common

    else:
        print(
            "prefix/full token alignment: exact"
        )

    if prefix_len <= 0:
        raise RuntimeError(
            "Invalid supervision boundary."
        )

    del prefix_batch

    batch = full_batch

    labels = (
        batch[
            "input_ids"
        ].clone()
    )

    labels[
        :,
        :prefix_len,
    ] = -100

    if "attention_mask" in batch:
        labels[
            batch[
                "attention_mask"
            ] == 0
        ] = -100

    supervised_positions = (
        labels[0]
        != -100
    ).nonzero(
        as_tuple=False
    ).flatten()

    supervised_tokens = int(
        supervised_positions.numel()
    )

    print(
        "supervised tokens:",
        supervised_tokens,
    )

    if supervised_tokens <= 0:
        raise RuntimeError(
            "No supervised answer tokens remain."
        )

    supervised_ids = (
        batch[
            "input_ids"
        ][
            0,
            supervised_positions,
        ]
    )

    print(
        "supervised token ids:",
        supervised_ids.tolist(),
    )

    print(
        "supervised decoded text:",
        repr(
            processor.tokenizer.decode(
                supervised_ids,
                skip_special_tokens=False,
            )
        ),
    )

    batch[
        "labels"
    ] = labels

    print()
    print("BATCH TENSOR SHAPES:")

    for key, value in batch.items():
        if torch.is_tensor(value):
            print(
                key,
                tuple(value.shape),
                value.dtype,
            )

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

    print()
    print(
        "GPU before forward:",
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

    print()
    print("FORWARD...")

    t0 = time.time()

    outputs = model(
        **batch
    )

    loss = outputs.loss

    print(
        "loss:",
        float(
            loss.detach()
        ),
    )

    if not torch.isfinite(loss):
        raise RuntimeError(
            f"Non-finite loss: {loss}"
        )

    torch.cuda.synchronize()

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
        "GPU peak after forward:",
        round(
            gpu_peak_gib(),
            3,
        ),
        "GiB",
    )

    print()
    print("BACKWARD...")

    t0 = time.time()

    loss.backward()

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
        "gradient norm:",
        grad_norm,
    )

    if (
        grad_params == 0
        or grad_norm <= 0
    ):
        raise RuntimeError(
            "No usable LoRA gradients."
        )

    print()
    print("OPTIMIZER STEP...")

    optimizer.step()

    print(
        "optimizer step: OK"
    )

    print(
        "GPU allocated:",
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

    peak_vram = (
        gpu_peak_gib()
    )

    print()
    print("Saving adapter...")

    model.save_pretrained(
        OUT
    )

    print(
        "adapter save: OK"
    )

    print(
        "saved to:",
        OUT,
    )

    del outputs
    del loss
    del optimizer
    del batch
    del model
    del images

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
        "Reloading base + adapter on CPU..."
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
        PeftModel
        .from_pretrained(
            base,
            OUT,
        )
    )

    print(
        "adapter reload: OK"
    )

    print(
        "reloaded class:",
        type(
            reloaded
        ).__name__,
    )

    print()
    print("=" * 90)
    print(
        "GEMMA FIVE-FRAME LORA FEASIBILITY: PASS"
    )
    print("=" * 90)

    print(
        "images: 5"
    )

    print(
        "loss: finite"
    )

    print(
        "backward: OK"
    )

    print(
        "optimizer step: OK"
    )

    print(
        "adapter save: OK"
    )

    print(
        "adapter reload: OK"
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
