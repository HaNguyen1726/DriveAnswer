import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import PeftModel

import train_tracked_gemma_smoke_v12 as common
import train_qwen_seven_grounded_v12 as trainer

ROOT = Path("v11_evaluation/decision_v12")
TEST = Path("v11_evaluation/test_eval_instances_v11.jsonl")
MODEL = Path.home() / "models/Qwen3-VL-8B-Instruct"
ADAPTER = ROOT / "grounded_supervision/qwen_tracked_full_v12/final_adapter"
OUT = ROOT / "decision_ablation_qwen_v12.jsonl"

FAMILY = "QF_EVIDENCE_CONDITIONED_DECISION"

FREEFORM = """Analyze the camera observations as a temporal sequence.

First identify the road user involved in the interaction.
Describe what can actually be observed about the ego vehicle's
movement over time.

Distinguish observed vehicle behavior from a recommended action.
Do not infer ego braking simply because a pedestrian or vehicle
is present. Do not confuse a stationary target with a stopped ego.

Use changes across frames when deciding whether ego continued,
slowed down, or stopped.

If ego behavior cannot be determined, state what evidence is
missing. Uncertain actor localization alone does not require
abstention when ego behavior is independently observable.

Return compact JSON with these fields:
observed_ego_response, behavior_label, sufficient_evidence,
evidence, missing_evidence.

behavior_label must be PROCEED, SLOW, STOP, or ABSTAIN.
observed_ego_response should be a short natural-language explanation.
evidence should be a short array citing relevant observation numbers.

Do not invent measurements or observations.
"""

def read_jsonl(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]

def select_pairs(n):
    pairs = defaultdict(dict)
    for r in read_jsonl(TEST):
        if r["question_family"] == FAMILY:
            pairs[r["question_id"]][r["condition"]] = r

    groups = defaultdict(list)
    for qid, p in pairs.items():
        if set(p) != {"strong", "weak"}:
            continue
        groups[p["strong"]["reference_answer"]].append(qid)

    rng = random.Random(898)
    for values in groups.values():
        rng.shuffle(values)

    chosen = []
    for label, count in [("STOP", 1), ("SLOW", 5), ("PROCEED", 6)]:
        chosen.extend(groups[label][:count])

    if n > len(chosen):
        extra = [
            qid for label in groups for qid in groups[label]
            if qid not in chosen
        ]
        rng.shuffle(extra)
        chosen.extend(extra[:n-len(chosen)])

    return [(qid, pairs[qid]) for qid in chosen[:n]]

def messages(row, mode):
    if mode == "A":
        return trainer.messages(row)

    metadata = "\n".join(
        f"Observation {i}: step={f.get('step', '?')} | "
        f"{f.get('camera', '?')}"
        for i, f in enumerate(row["frames"], 1)
    )

    prompt = (
        FREEFORM
        + "\nCamera metadata:\n"
        + metadata
        + "\n\nAnalyze the supplied observations."
    )

    return [{
        "role": "user",
        "content": (
            [{"type": "image"} for _ in row["frames"]]
            + [{"type": "text", "text": prompt}]
        )
    }]

def infer(model, processor, row, mode, max_tokens):
    side = 448 if mode == "C" else 224

    images = common.load_images(row, side)
    text = processor.apply_chat_template(
        messages(row, mode),
        tokenize=False,
        add_generation_prompt=True
    )

    batch = processor(
        text=[text],
        images=images,
        return_tensors="pt"
    )
    batch = {
        k: v.to("cuda") if torch.is_tensor(v) else v
        for k, v in batch.items()
    }

    with torch.inference_mode():
        output = model.generate(
            **batch,
            max_new_tokens=max_tokens,
            do_sample=False
        )

    generated = output[:, batch["input_ids"].shape[1]:]
    raw = processor.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0].strip()

    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        parsed = None

    del images, batch, output, generated
    return raw, parsed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=12)
    ap.add_argument("--modes", nargs="+", choices=["A","B","C"],
                    default=["A","B","C"])
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    selected = select_pairs(args.pairs)

    completed = set()
    if OUT.exists():
        for r in read_jsonl(OUT):
            completed.add((r["question_id"], r["condition"], r["mode"]))

    pending = [
        (mode, qid, cond, p[cond])
        for mode in args.modes
        for qid, p in selected
        for cond in ("strong", "weak")
        if (qid, cond, mode) not in completed
    ]

    print("PAIRS:", len(selected), flush=True)
    print("PENDING GENERATIONS:", len(pending), flush=True)

    if not pending:
        return

    processor = AutoProcessor.from_pretrained(
        MODEL, local_files_only=True
    )
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True
    )
    model = PeftModel.from_pretrained(
        model, ADAPTER, is_trainable=False
    ).to("cuda").eval()
    model.config.use_cache = True

    OUT.parent.mkdir(parents=True, exist_ok=True)

    with OUT.open("a", buffering=1) as f:
        for i, (mode, qid, cond, row) in enumerate(pending, 1):
            raw = ""
            parsed = None
            error = None

            try:
                raw, parsed = infer(
                    model, processor, row,
                    mode, args.max_new_tokens
                )
            except Exception as ex:
                error = repr(ex)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            result = {
                "question_id": qid,
                "condition": cond,
                "mode": mode,
                "resolution": 448 if mode == "C" else 224,
                "reference_answer": row["reference_answer"],
                "raw_output": raw,
                "parsed_output": parsed,
                "error": error
            }

            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(
                f"[{i}/{len(pending)}] {mode} "
                f"{qid} {cond} "
                f"parsed={parsed is not None} error={error}",
                flush=True
            )

    print("RESULTS:", OUT, flush=True)

if __name__ == "__main__":
    main()
