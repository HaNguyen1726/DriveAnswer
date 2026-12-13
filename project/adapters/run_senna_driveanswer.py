#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from PIL import Image

from llava.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
    IMAGE_PLACEHOLDER,
)
from llava.conversation import conv_templates
from llava.mm_utils import process_images, tokenizer_image_token, get_model_name_from_path
from llava.model.builder import load_senna_pretrained_model
from llava.utils import disable_torch_init


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_prompt(question: str, choices: list[str]) -> str:
    return (
        "You are the driver being evaluated on DriveAnswer.\n"
        "Use only the supplied driving observations.\n\n"
        f"BENCHMARK QUESTION:\n{question}\n\n"
        "ALLOWED ANSWER CHOICES:\n"
        + ", ".join(choices)
        + "\n\nChoose exactly one allowed answer. "
          "Return exactly:\nANSWER: <one allowed choice>\nREASON: <brief visual justification>"
    )


def infer_multi_image(tokenizer, model, image_processor, model_path, query, image_files, device, max_new_tokens):
    disable_torch_init()
    model_name = get_model_name_from_path(model_path)

    qs = query
    image_token_se = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN

    if IMAGE_PLACEHOLDER in qs:
        if model.config.mm_use_im_start_end:
            qs = re.sub(IMAGE_PLACEHOLDER, image_token_se, qs)
        else:
            qs = re.sub(IMAGE_PLACEHOLDER, DEFAULT_IMAGE_TOKEN, qs)
    elif model.config.mm_use_im_start_end:
        qs = image_token_se + "\n" + qs

    if "llama-2" in model_name.lower():
        conv_mode = "llava_llama_2"
    elif "mistral" in model_name.lower():
        conv_mode = "mistral_instruct"
    elif "v1.6-34b" in model_name.lower():
        conv_mode = "chatml_direct"
    elif "v1" in model_name.lower():
        conv_mode = "llava_v1"
    elif "mpt" in model_name.lower():
        conv_mode = "mpt"
    else:
        conv_mode = "llava_v1"

    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    images = [Image.open(p).convert("RGB") for p in image_files]
    image_sizes = [im.size for im in images]

    dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32

    images_tensor = process_images(images, image_processor, model.config)
    images_tensor = images_tensor.to(device=device, dtype=dtype).unsqueeze(0)

    input_ids = (
        tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        .unsqueeze(0)
        .to(device)
    )

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=images_tensor,
            image_sizes=image_sizes,
            do_sample=False,
            temperature=0.0,
            top_p=None,
            num_beams=1,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )

    return tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()


def parse_answer(raw: str, choices: list[str]):
    allowed = {c.upper() for c in choices}

    m = re.search(r"ANSWER\s*:\s*([A-Za-z_]+)", raw, flags=re.I)
    answer = m.group(1).upper() if m else ""

    r = re.search(r"REASON\s*:\s*(.*)", raw, flags=re.I | re.S)
    reason = r.group(1).strip() if r else raw.strip()

    if answer not in allowed:
        hits = [c for c in allowed if re.search(rf"\b{re.escape(c)}\b", raw.upper())]
        if len(hits) == 1:
            answer = hits[0]

    return answer, reason, answer in allowed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--max-new-tokens", type=int, default=160)
    args = ap.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    model_path = str(Path(args.model_path).expanduser().resolve())
    image_files = [str(Path(p).expanduser().resolve()) for p in payload["images"]]
    device = pick_device(args.device)

    print("Senna device:", device)
    print("Checkpoint:", model_path)
    print("Images:", len(image_files))
    print("Question:", payload["benchmark_question"])
    print("Choices:", payload["answer_choices"])

    tokenizer, model, image_processor, _ = load_senna_pretrained_model(
        model_path,
        None,
        model_name="llava",
        device=device,
        device_map="auto",
    )

    if device in {"mps", "cpu"}:
        model = model.to(device)
    model.eval()

    raw = infer_multi_image(
        tokenizer,
        model,
        image_processor,
        model_path,
        build_prompt(payload["benchmark_question"], payload["answer_choices"]),
        image_files,
        device,
        args.max_new_tokens,
    )

    answer, reason, valid = parse_answer(raw, payload["answer_choices"])
    result = {
        "answer": answer,
        "reason": reason,
        "raw_output": raw,
        "device": device,
        "valid_choice": valid,
        "model": "Senna-VLM",
        "case_id": payload.get("case_id"),
        "family": payload.get("family"),
    }

    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\nRAW SENNA RESPONSE:")
    print(raw)
    print("\n" + json.dumps(result, indent=2))

    if not valid:
        sys.exit(2)


if __name__ == "__main__":
    main()
