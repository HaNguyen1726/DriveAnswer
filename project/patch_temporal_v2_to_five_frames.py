#!/usr/bin/env python3

from pathlib import Path


TARGET = Path("14_build_layer4_temporal_v2.py")

if not TARGET.exists():
    raise FileNotFoundError(TARGET)

text = TARGET.read_text(encoding="utf-8")
original = text

replacements = {
    "MIN_TIMESTEPS = 6": "MIN_TIMESTEPS = 5",
    "minimum_required_timesteps\": 6":
        "minimum_required_timesteps\": 5",
    "\"minimum_required_timesteps\": 6":
        "\"minimum_required_timesteps\": 5",
    "at least 6 consecutive timesteps":
        "at least 5 consecutive timesteps",
    "at least six consecutive timesteps":
        "at least five consecutive timesteps",
    "minimum 6 timesteps":
        "minimum 5 timesteps",
    "minimum of 6 timesteps":
        "minimum of 5 timesteps",
    "more than 5 consecutive timesteps":
        "at least 5 consecutive timesteps",
}

applied = []

for old, new in replacements.items():
    count = text.count(old)

    if count:
        text = text.replace(old, new)
        applied.append(
            {
                "old": old,
                "new": new,
                "count": count,
            }
        )

if text == original:
    raise RuntimeError(
        "No expected six-frame settings were found. "
        "Inspect the script before patching."
    )

backup = TARGET.with_suffix(".py.before_five_frame_patch")
backup.write_text(original, encoding="utf-8")
TARGET.write_text(text, encoding="utf-8")

print(f"Backup created: {backup}")
print(f"Patched: {TARGET}")
print()

for item in applied:
    print(
        f"{item['count']}x: "
        f"{item['old']} -> {item['new']}"
    )
