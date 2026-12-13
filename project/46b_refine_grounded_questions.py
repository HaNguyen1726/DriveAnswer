#!/usr/bin/env python3
"""
46b_refine_grounded_questions.py

Patch over 46_refine_grounded_questions.py.

Correction:
- Referential reliability, not semantic class, determines target eligibility.
- Static entities such as bicycle racks, buildings, poles, cones, barriers,
  entrances, pillars, vegetation, etc. are valid if sufficiently visible and
  uniquely referable.
- Family preservation means preserving the same target entity/entities and the
  same family-level task, not preserving legacy wording like "road user".
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "46_refine_grounded_questions.py"

if not BASE.exists():
    raise SystemExit(
        f"Missing {BASE}\n"
        "Put 46b_refine_grounded_questions.py beside 46_refine_grounded_questions.py."
    )

spec = importlib.util.spec_from_file_location("driveanswer46", BASE)
m = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(m)


def generator_messages(rec, targets, root, nuscenes_root):
    family = rec["question_family"]
    original = rec["question"]

    target_text = []
    content = []

    for t in targets:
        target_text.append(
            f"{t['role']}: category={t['category'] or 'unknown'}, "
            f"camera={t['camera'] or 'unknown'}, "
            f"coarse_position={t['coarse_position'] or 'unknown'}"
        )

        p = m.resolve_image(t["filename"], root, nuscenes_root)
        if p is not None:
            content.append({
                "type": "text",
                "text": f"Context image for {t['role']} ({t['camera']})",
            })
            content.append({
                "type": "image_url",
                "image_url": {"url": m.image_data_url(p)},
            })

            if t.get("bbox"):
                content.append({
                    "type": "text",
                    "text": f"ROI crop for {t['role']}",
                })
                content.append({
                    "type": "image_url",
                    "image_url": {"url": m.image_data_url(p, t["bbox"])},
                })

    prompt = f"""
You are the DriveAnswer QUESTION-GENERATOR expert.

Question family: {family}

Legacy question:
{original}

Queried ROI metadata:
{chr(10).join(target_text)}

Rewrite the legacy question so a vision-language model can identify the exact
queried entity/entities from the raw image(s), WITHOUT being shown an overlay.

CRITICAL TARGET POLICY:
- Do NOT assume the queried entity must be a road user.
- Static scene entities are valid targets if they are visibly distinctive and
  uniquely referable.
- Valid examples include bicycle racks, buildings, entrances, pillars, traffic
  cones, barriers, poles, signs, parked objects, vegetation, and other scene
  structures.
- Eligibility depends on REFERENTIAL RELIABILITY, not semantic class.
- If an object is partly visible, refer to the visible portion if that is enough
  to identify it uniquely.
- A static target is NOT a reason for rejection.

Requirements:
1. Preserve the exact target entity/entities and original family-level task.
2. Replace vague phrases such as "referenced road user", "highlighted object",
   or "target road user" with a concise visual referring expression.
3. Use only visually evident attributes: class, clothing, color/type,
   distinctive shape/structure, visible building features, coarse image
   position, camera/view, or temporal context.
4. Prefer natural phrases such as "near the center" or "on the far right".
   Avoid awkward phrases like "middle center of the image".
5. DO NOT reveal or imply the answer relation, distance trend, motion state,
   recovery result, support state, or sufficiency label.
6. Do not mention hidden IDs, graph nodes, ROI, or bounding boxes.
7. If two entities are queried, give each a distinct referring expression.
8. If the entity cannot be uniquely referred to from the supplied visual
   evidence, return NEEDS_HUMAN_REVIEW.

Return JSON only:
{{
  "status": "ACCEPT|NEEDS_HUMAN_REVIEW",
  "refined_question": "...",
  "referents": [
    {{"role": "TARGET|ENDPOINT_A|ENDPOINT_B", "description": "..."}}
  ],
  "reason": "..."
}}
""".strip()

    return [
        {
            "role": "system",
            "content": (
                "You generate precise, answer-neutral referring expressions "
                "for a visual-driving benchmark. Referential reliability matters "
                "more than semantic class."
            ),
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt}] + content,
        },
    ]


def verifier_messages(rec, targets, generated, root, nuscenes_root):
    content = []

    for t in targets:
        p = m.resolve_image(t["filename"], root, nuscenes_root)
        if p is None:
            continue

        content.append({
            "type": "text",
            "text": f"Context for {t['role']} ({t['camera']})",
        })
        content.append({
            "type": "image_url",
            "image_url": {"url": m.image_data_url(p)},
        })

        if t.get("bbox"):
            content.append({
                "type": "text",
                "text": f"Gold construction ROI crop for {t['role']}",
            })
            content.append({
                "type": "image_url",
                "image_url": {"url": m.image_data_url(p, t["bbox"])},
            })

    prompt = f"""
You are the DriveAnswer QUESTION VERIFIER.

Family:
{rec['question_family']}

Original question:
{rec['question']}

Proposed refined question:
{generated.get('refined_question','')}

Proposed referents:
{json.dumps(generated.get('referents', []), ensure_ascii=False)}

CRITICAL VERIFICATION POLICY:
- Do NOT require the target to be a road user.
- Static entities are valid when sufficiently visible and uniquely referable.
- Bicycle racks, buildings, entrances, pillars, cones, barriers, poles, signs,
  parked objects, vegetation, and other scene structures may all be valid.
- A target being static is NEVER by itself grounds for REVISE or REJECT.
- If the legacy question says "road user" but the recovered ROI is clearly a
  static entity, treat "road user" as legacy generic wording.
- FAMILY_PRESERVING means the same intended ROI target and the same requested
  relation/motion/evidence task are preserved.
- For QF_RELATIVE_MOTION, distance to a static entity is valid because ego motion
  can change the relative distance.

Verify:
1. UNIQUE: can a viewer reliably determine which entity is meant?
2. VISUAL: are all distinguishing attributes actually visible?
3. NON_LEAKING: does wording avoid revealing the answer?
4. FAMILY_PRESERVING: same target(s), same task?
5. CLEAR: natural and understandable?

Examples:
- ACCEPT: "the only blue bicycle rack near the right curb" if uniquely visible.
- ACCEPT: "the building entrance with two white pillars on the right" even if
  the entire building is not visible.
- REJECT: "the silver car on the left" if several similar cars are present.
- REJECT: a facade description that could refer to multiple indistinguishable
  parts of the scene.
- DO NOT REJECT merely because the target is static.

Return JSON only:
{{
  "decision": "ACCEPT|REVISE|REJECT",
  "unique": true,
  "visual": true,
  "non_leaking": true,
  "family_preserving": true,
  "clear": true,
  "suggested_question": "...",
  "reason": "..."
}}
""".strip()

    return [
        {
            "role": "system",
            "content": (
                "You verify grounded benchmark questions conservatively. "
                "Judge referential reliability, not whether an entity is a road user."
            ),
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt}] + content,
        },
    ]


m.generator_messages = generator_messages
m.verifier_messages = verifier_messages

if __name__ == "__main__":
    m.main()
