#!/usr/bin/env python3

import json
import html
import hashlib
import re
from pathlib import Path
from collections import Counter, defaultdict

from PIL import Image, ImageDraw
import torch
from transformers import (
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(
    "/home/b845s937/Desktop/DriveAnswer/full_trainval_l1_l3"
)

NUSCENES_ROOT = Path(
    "/home/b845s937/Desktop/nuscenes/full"
)

INPUT = (
    ROOT
    / "layer4_final_v1"
    / "l4_final_v1.jsonl"
)

GRAPHS = (
    ROOT
    / "graphs_visibility_v1"
)

MODEL_PATH = Path(
    "/home/b845s937/models/Qwen3-VL-8B-Instruct"
)

OUTDIR = (
    ROOT
    / "track_a_questions_v1"
)

CONSTRUCTION_IMAGE_DIR = (
    OUTDIR
    / "construction_images"
)

OUTPUT = (
    OUTDIR
    / "track_a_questions_v1.jsonl"
)

REJECTED = (
    OUTDIR
    / "track_a_questions_rejected_v1.jsonl"
)

CACHE = (
    OUTDIR
    / "vlm_description_cache_v1.jsonl"
)

QA_HTML = (
    OUTDIR
    / "track_a_question_qa_v1.html"
)

AUDIT = (
    OUTDIR
    / "track_a_questions_v1_audit.json"
)


# ============================================================
# POLICY
# ============================================================

MAP_LAYERS_ALLOWED = {
    "ped_crossing",
    "walkway",
    "lane",
}

MAP_LAYERS_REJECTED = {
    "lane_connector",
    "road_segment",
}


OBJECT_FAMILIES = {
    "QF_SPATIAL_RELATION",
    "QF_MAP_RELATION",
    "QF_MOTION_STATE",
    "QF_TEMPORAL_RELATION",
    "QF_TEMPORAL_RECOVERY",
    "QF_CROSS_VIEW_RECOVERY",
}

DECISION_FAMILY = (
    "QF_EVIDENCE_CONDITIONED_DECISION"
)

HIGH_DUPLICATE_RISK_PREFIXES = (
    "movable_object.trafficcone",
    "movable_object.barrier",
    "movable_object.pushable_pullable",
    "movable_object.debris",
)

QA_SAMPLE_SIZE = 160


# ============================================================
# HELPERS
# ============================================================

def attrs(obj):

    out = {}

    for key in (
        "attributes",
        "properties",
        "metadata",
        "data",
    ):

        value = obj.get(key)

        if isinstance(value, dict):
            out.update(value)

    for key, value in obj.items():

        if key not in {
            "attributes",
            "properties",
            "metadata",
            "data",
        }:

            out.setdefault(
                key,
                value,
            )

    return out


def node_id(node):

    return (
        node.get("id")
        or node.get("node_id")
        or attrs(node).get("id")
    )


def node_type(node):

    a = attrs(node)

    return (
        node.get("node_type")
        or node.get("type")
        or a.get("node_type")
        or a.get("type")
    )


def edge_type(edge):

    a = attrs(edge)

    return (
        edge.get("relation")
        or edge.get("type")
        or edge.get("edge_type")
        or a.get("relation")
        or a.get("type")
    )


def edge_source(edge):

    a = attrs(edge)

    return (
        edge.get("source")
        or edge.get("source_id")
        or edge.get("source_node_id")
        or a.get("source")
    )


def edge_target(edge):

    a = attrs(edge)

    return (
        edge.get("target")
        or edge.get("target_id")
        or edge.get("target_node_id")
        or a.get("target")
    )


def nodes_of(graph):

    x = graph.get(
        "nodes",
        [],
    )

    if isinstance(x, dict):
        return list(x.values())

    return x


def edges_of(graph):

    x = graph.get(
        "edges",
        [],
    )

    if isinstance(x, dict):
        return list(x.values())

    return x


def stable_hash(text):

    return int(
        hashlib.sha256(
            str(text).encode("utf-8")
        ).hexdigest()[:16],
        16,
    )


def safe_filename(text):

    return re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        str(text),
    )


# ============================================================
# CATEGORIES
# ============================================================

def coarse_category(category):

    c = str(
        category
        or ""
    ).lower()

    if c.startswith(
        "human.pedestrian"
    ):
        return "pedestrian"

    if c.startswith(
        "vehicle.car"
    ):
        return "car"

    if c.startswith(
        "vehicle.truck"
    ):
        return "truck"

    if c.startswith(
        "vehicle.bus"
    ):
        return "bus"

    if c.startswith(
        "vehicle.motorcycle"
    ):
        return "motorcycle"

    if c.startswith(
        "vehicle.bicycle"
    ):
        return "bicycle"

    if c.startswith(
        "vehicle.trailer"
    ):
        return "trailer"

    if c.startswith(
        "vehicle.construction"
    ):
        return "construction vehicle"

    if c.startswith(
        "movable_object.trafficcone"
    ):
        return "traffic cone"

    if c.startswith(
        "movable_object.barrier"
    ):
        return "barrier"

    if c.startswith(
        "movable_object.pushable_pullable"
    ):
        return "pushable object"

    return "road user"


def high_duplicate_risk(category):

    c = str(
        category
        or ""
    ).lower()

    return any(
        c.startswith(prefix)
        for prefix
        in HIGH_DUPLICATE_RISK_PREFIXES
    )


def is_pedestrian(category):

    return str(
        category
        or ""
    ).lower().startswith(
        "human.pedestrian"
    )


def is_vehicle(category):

    return str(
        category
        or ""
    ).lower().startswith(
        "vehicle."
    )


# ============================================================
# GRAPH INDEX
# ============================================================

def build_graph_index(graph):

    nodes = nodes_of(graph)
    edges = edges_of(graph)

    by_id = {
        node_id(n): n
        for n in nodes
        if node_id(n)
    }

    states = {
        node_id(n): n
        for n in nodes
        if node_type(n)
        == "AgentState"
    }

    frames = {
        node_id(n): n
        for n in nodes
        if node_type(n)
        == "CameraFrame"
    }

    observations = defaultdict(
        dict
    )

    state_relations = defaultdict(
        list
    )

    state_map_relations = defaultdict(
        list
    )

    for edge in edges:

        rel = edge_type(edge)
        src = edge_source(edge)
        dst = edge_target(edge)

        if (
            rel
            in {
                "observed_in",
                "partially_observed_in",
            }
            and src in states
            and dst in frames
        ):

            observations[
                src
            ][dst] = edge

        if (
            src in states
            and dst in by_id
        ):

            dst_type = node_type(
                by_id[dst]
            )

            if (
                dst_type
                in {
                    "AgentState",
                    "EgoState",
                }
                and rel
                in {
                    "ahead_of",
                    "behind",
                    "left_of",
                    "right_of",
                    "same_lane_as",
                    "near",
                }
            ):

                state_relations[
                    src
                ].append({
                    "relation":
                        rel,

                    "target_id":
                        dst,

                    "target_type":
                        dst_type,
                })

            if (
                dst_type
                == "MapRegion"
                and rel
                in {
                    "inside",
                    "near_map_element",
                }
            ):

                region = attrs(
                    by_id[
                        dst
                    ]
                )

                state_map_relations[
                    src
                ].append({
                    "relation":
                        rel,

                    "map_layer":
                        region.get(
                            "map_layer"
                        ),

                    "map_region_id":
                        dst,
                })

    return {
        "by_id":
            by_id,

        "states":
            states,

        "frames":
            frames,

        "observations":
            observations,

        "state_relations":
            state_relations,

        "state_map_relations":
            state_map_relations,
    }


# ============================================================
# BBOX
# ============================================================

def parse_bbox_value(value):

    if isinstance(value, dict):

        candidates = [
            (
                value.get("x1"),
                value.get("y1"),
                value.get("x2"),
                value.get("y2"),
            ),
            (
                value.get("left"),
                value.get("top"),
                value.get("right"),
                value.get("bottom"),
            ),
        ]

        for item in candidates:

            if all(
                isinstance(
                    x,
                    (int, float),
                )
                for x in item
            ):

                return list(
                    map(
                        float,
                        item,
                    )
                )

    if (
        isinstance(value, list)
        and len(value) >= 4
        and all(
            isinstance(
                x,
                (int, float),
            )
            for x in value[:4]
        )
    ):

        x1, y1, x2, y2 = map(
            float,
            value[:4],
        )

        if (
            x2 > x1
            and y2 > y1
        ):

            return [
                x1,
                y1,
                x2,
                y2,
            ]

    return None


def extract_bbox(edge):

    a = attrs(edge)

    preferred = [
        "bbox_xyxy",
        "bbox_2d_xyxy",
        "bbox_2d",
        "bbox",
        "box_2d",
        "projected_bbox",
        "projected_bbox_xyxy",
        "image_bbox",
    ]

    for key in preferred:

        if key not in a:
            continue

        bbox = parse_bbox_value(
            a[key]
        )

        if bbox:
            return bbox

    for key, value in a.items():

        low = str(key).lower()

        if (
            "bbox" not in low
            and "box2d" not in low
            and "box_2d" not in low
        ):
            continue

        bbox = parse_bbox_value(
            value
        )

        if bbox:
            return bbox

    return None


# ============================================================
# OBSERVATION QUALITY
# ============================================================

def observation_quality(edge):

    if edge is None:
        return -1.0

    a = attrs(edge)

    score = 0.0

    if (
        edge_type(edge)
        == "observed_in"
    ):
        score += 1000.0

    if extract_bbox(edge):
        score += 500.0

    ph = a.get(
        "pixel_height"
    )

    if isinstance(
        ph,
        (int, float),
    ):
        score += min(
            float(ph),
            500.0,
        )

    vf = a.get(
        "visible_fraction_estimate"
    )

    if isinstance(
        vf,
        (int, float),
    ):
        score += (
            100.0
            * float(vf)
        )

    if a.get(
        "boundary_clipped"
    ):
        score -= 200.0

    return score


def candidate_description_states(
    record,
    state_id,
):

    family = (
        record[
            "question_instance"
        ][
            "question_family"
        ]
    )

    output = [
        state_id
    ]

    qi = record[
        "question_instance"
    ]

    if family == "QF_MOTION_STATE":

        for sid in qi.get(
            "temporal_state_ids",
            [],
        ):

            if sid not in output:
                output.append(
                    sid
                )

    elif (
        family
        == "QF_TEMPORAL_RECOVERY"
    ):

        for sid in qi.get(
            "supporting_state_ids",
            [],
        ):

            if sid not in output:
                output.append(
                    sid
                )

    return output


def best_construction_observation(
    record,
    state_id,
    index,
):

    best = None

    for sid in (
        candidate_description_states(
            record,
            state_id,
        )
    ):

        for fid, edge in (
            index[
                "observations"
            ]
            .get(
                sid,
                {},
            )
            .items()
        ):

            bbox = extract_bbox(
                edge
            )

            if not bbox:
                continue

            frame = index[
                "frames"
            ].get(
                fid
            )

            if not frame:
                continue

            q = observation_quality(
                edge
            )

            item = (
                q,
                sid,
                fid,
                edge,
                frame,
                bbox,
            )

            if (
                best is None
                or q > best[0]
            ):

                best = item

    return best


# ============================================================
# TARGETS
# ============================================================

def targets_for_record(record):

    qi = record[
        "question_instance"
    ]

    family = qi[
        "question_family"
    ]

    result = []

    if family == "QF_SPATIAL_RELATION":

        a = qi.get(
            "subject_state_id"
        )

        if a:

            result.append(
                (
                    "A",
                    a,
                )
            )

        if (
            qi.get(
                "object_type"
            )
            == "AgentState"
        ):

            b = qi.get(
                "object_id"
            )

            if b:

                result.append(
                    (
                        "B",
                        b,
                    )
                )

    elif family == "QF_MAP_RELATION":

        target = qi.get(
            "subject_state_id"
        )

        if target:

            result.append(
                (
                    "TARGET",
                    target,
                )
            )

    elif family == "QF_MOTION_STATE":

        target = qi.get(
            "target_state_id"
        )

        if target:

            result.append(
                (
                    "TARGET",
                    target,
                )
            )

    elif family == "QF_TEMPORAL_RELATION":

        a = qi.get(
            "anchor_state_a"
        )

        b = qi.get(
            "anchor_state_b"
        )

        if a:

            result.append(
                (
                    "A",
                    a,
                )
            )

        if b:

            result.append(
                (
                    "B",
                    b,
                )
            )

    elif family in {
        "QF_TEMPORAL_RECOVERY",
        "QF_CROSS_VIEW_RECOVERY",
    }:

        target = qi.get(
            "target_state_id"
        )

        if target:

            result.append(
                (
                    "TARGET",
                    target,
                )
            )

    return result


# ============================================================
# SAME-TYPE COUNT
# ============================================================

def same_type_count(
    state_id,
    frame_id,
    index,
):

    state = index[
        "states"
    ].get(
        state_id
    )

    if not state:
        return 0

    category = attrs(
        state
    ).get(
        "category"
    )

    target_type = (
        coarse_category(
            category
        )
    )

    total = 0

    for sid, other_state in (
        index[
            "states"
        ].items()
    ):

        if (
            frame_id
            not in index[
                "observations"
            ].get(
                sid,
                {},
            )
        ):
            continue

        other_category = attrs(
            other_state
        ).get(
            "category"
        )

        if (
            coarse_category(
                other_category
            )
            == target_type
        ):

            total += 1

    return total


# ============================================================
# QUERY-AWARE GRAPH DESCRIPTORS
# ============================================================

def all_graph_descriptors(
    state_id,
    index,
):

    output = []

    for item in (
        index[
            "state_relations"
        ]
        .get(
            state_id,
            [],
        )
    ):

        if (
            item[
                "target_type"
            ]
            != "EgoState"
        ):
            continue

        rel = item[
            "relation"
        ]

        text = {
            "ahead_of":
                "ahead of the ego vehicle",

            "behind":
                "behind the ego vehicle",

            "left_of":
                "to the left of the ego vehicle",

            "right_of":
                "to the right of the ego vehicle",

            "same_lane_as":
                "in the same lane as the ego vehicle",

            "near":
                "near the ego vehicle",
        }.get(
            rel
        )

        if text:

            output.append({
                "kind":
                    "ego_relation",

                "relation":
                    rel,

                "text":
                    text,
            })

    for item in (
        index[
            "state_map_relations"
        ]
        .get(
            state_id,
            [],
        )
    ):

        rel = item[
            "relation"
        ]

        layer = item[
            "map_layer"
        ]

        text = None

        if layer == "ped_crossing":

            if rel == "inside":

                text = (
                    "in a pedestrian crossing"
                )

            elif (
                rel
                == "near_map_element"
            ):

                text = (
                    "near a pedestrian crossing"
                )

        elif layer == "walkway":

            if rel == "inside":

                text = (
                    "on a walkway"
                )

            elif (
                rel
                == "near_map_element"
            ):

                text = (
                    "near a walkway"
                )

        if text:

            output.append({
                "kind":
                    "map_relation",

                "relation":
                    rel,

                "map_layer":
                    layer,

                "text":
                    text,
            })

    return output


def query_safe_descriptors(
    record,
    role,
    state_id,
    index,
):

    qi = record[
        "question_instance"
    ]

    family = qi[
        "question_family"
    ]

    descriptors = (
        all_graph_descriptors(
            state_id,
            index,
        )
    )

    safe = []

    for item in descriptors:

        # ----------------------------------------------------
        # Spatial relation to ego:
        # NEVER put queried relation into the referring phrase.
        # ----------------------------------------------------

        if (
            family
            == "QF_SPATIAL_RELATION"
            and qi.get(
                "object_type"
            )
            == "EgoState"
            and role == "A"
        ):

            queried_relation = (
                qi.get(
                    "relation"
                )
            )

            if (
                item.get(
                    "kind"
                )
                == "ego_relation"
                and item.get(
                    "relation"
                )
                == queried_relation
            ):

                continue

        # ----------------------------------------------------
        # Map question:
        # never mention the same queried map layer/relation.
        # ----------------------------------------------------

        if (
            family
            == "QF_MAP_RELATION"
        ):

            queried_layer = (
                qi.get(
                    "map_layer"
                )
            )

            queried_relation = (
                qi.get(
                    "relation"
                )
            )

            if (
                item.get(
                    "kind"
                )
                == "map_relation"
                and item.get(
                    "map_layer"
                )
                == queried_layer
            ):

                continue

            # For lane questions, "same lane as ego"
            # is too close to answering an INSIDE-lane query.
            if (
                queried_layer
                == "lane"
                and item.get(
                    "kind"
                )
                == "ego_relation"
                and item.get(
                    "relation"
                )
                == "same_lane_as"
            ):

                continue

        safe.append(
            item
        )

    # Prefer discriminative descriptors rather than "near ego".
    priority = {
        "same_lane_as": 0,
        "ahead_of": 1,
        "behind": 1,
        "left_of": 2,
        "right_of": 2,
        "inside": 3,
        "near_map_element": 4,
        "near": 5,
    }

    safe.sort(
        key=lambda x:
            priority.get(
                x.get(
                    "relation"
                ),
                10,
            )
    )

    return safe[:2]


# ============================================================
# TEMPORARY BOX
# ============================================================

def draw_box(
    source_path,
    bbox,
    output_path,
):

    image = Image.open(
        source_path
    ).convert(
        "RGB"
    )

    draw = ImageDraw.Draw(
        image
    )

    x1, y1, x2, y2 = bbox

    width = max(
        3,
        int(
            min(
                image.size
            )
            / 300
        ),
    )

    draw.rectangle(
        [
            x1,
            y1,
            x2,
            y2,
        ],
        outline="red",
        width=width,
    )

    image.save(
        output_path,
        quality=92,
    )


# ============================================================
# DESCRIPTION PROMPTS
# ============================================================

PEDESTRIAN_PROMPT = """
A red rectangle marks exactly one pedestrian.

Create a short referring phrase that would allow a human to identify
THAT pedestrian after the rectangle is removed.

Use only visually clear appearance information.

Prefer, when visible:
- action/posture: walking, standing, sitting, crossing, bending
- shirt/jacket/top color
- pants/shorts/skirt color
- backpack, tote bag, umbrella, bicycle, stroller, or another salient item

Good examples:
walking person in a red shirt
standing person in a white shirt and dark pants
sitting person in dark clothing with a tote bag
person in a black shirt, tan shorts, and green backpack

Do not infer gender, age, ethnicity, identity, or intent.
Do not mention image coordinates, ego position, roads, lanes,
crosswalks, buildings, or the red rectangle.

If the person is too small, blurry, occluded, or their appearance
cannot be described confidently, output exactly:

AMBIGUOUS

Output one short phrase only.
"""


VEHICLE_PROMPT = """
A red rectangle marks exactly one vehicle.

Create a short referring phrase that would allow a human to identify
THAT vehicle after the rectangle is removed.

Use only visually clear appearance information.

Prefer:
- clearly visible color
- clearly visible body type

Examples:
white SUV
silver sedan
black van
white double-decker bus
red pickup truck
blue motorcycle

Do not guess color or body type under darkness, blur, glare,
occlusion, or extreme distance.

Do not mention image coordinates, ego position, roads, lanes,
other objects, or the red rectangle.

If a useful appearance description cannot be given confidently,
output exactly:

AMBIGUOUS

Output one short phrase only.
"""


OTHER_PROMPT = """
A red rectangle marks exactly one roadside or movable object.

Create a short phrase that uniquely identifies that object by
its visible appearance alone after the rectangle is removed.

If multiple visually interchangeable objects of the same type
are present, such as several cones, barriers, bins, or similar
objects, output exactly:

AMBIGUOUS

Do not mention image coordinates, nearby roads, ego position,
map features, or the red rectangle.

Output one short phrase only, or AMBIGUOUS.
"""


def prompt_for_category(category):

    if is_pedestrian(
        category
    ):
        return PEDESTRIAN_PROMPT

    if is_vehicle(
        category
    ):
        return VEHICLE_PROMPT

    return OTHER_PROMPT


# ============================================================
# UNIQUENESS VALIDATOR
# ============================================================

UNIQUENESS_PROMPT = """
Look at the unannotated image.

Candidate referring expression:

"{expression}"

Question:
Does this phrase identify exactly ONE visible object in the image?

Respond with exactly one of:

UNIQUE
AMBIGUOUS
NOT_FOUND

Use AMBIGUOUS if two or more objects could reasonably match.
Use NOT_FOUND if the description does not accurately match a visible object.
"""


# ============================================================
# QWEN
# ============================================================

def qwen_call(
    image_path,
    prompt,
    model,
    processor,
    max_new_tokens=32,
):

    messages = [
        {
            "role":
                "user",

            "content": [
                {
                    "type":
                        "image",

                    "image":
                        str(
                            image_path
                        ),
                },
                {
                    "type":
                        "text",

                    "text":
                        prompt,
                },
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )

    inputs = {
        key: (
            value.to(
                model.device
            )
            if hasattr(
                value,
                "to",
            )
            else value
        )
        for key, value
        in inputs.items()
    }

    with torch.inference_mode():

        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    input_len = (
        inputs[
            "input_ids"
        ].shape[1]
    )

    output = (
        processor
        .batch_decode(
            generated[
                :,
                input_len:
            ],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        .strip()
    )

    return output


def clean_description(text):

    text = str(
        text
        or ""
    ).strip()

    first = (
        text
        .split("\n")[0]
        .strip()
        .strip(
            "\"'` ."
        )
    )

    if (
        "AMBIGUOUS"
        in first.upper()
    ):

        return "AMBIGUOUS"

    prefixes = [
        "description:",
        "target:",
        "the target is",
        "the object is",
        "the boxed object is",
    ]

    low = first.lower()

    for prefix in prefixes:

        if low.startswith(prefix):

            first = first[
                len(prefix):
            ].strip(
                " :"
            )

            break

    first = re.sub(
        r"\b(boxed|highlighted|marked)\b",
        "",
        first,
        flags=re.I,
    )

    first = re.sub(
        r"\s+",
        " ",
        first,
    ).strip()

    words = first.split()

    if len(words) > 14:

        first = " ".join(
            words[:14]
        )

    if not first:

        return "AMBIGUOUS"

    return first.lower()


# ============================================================
# CACHE
# ============================================================

def load_cache():

    result = {}

    if not CACHE.exists():
        return result

    with CACHE.open() as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            item = json.loads(
                line
            )

            result[
                item[
                    "cache_key"
                ]
            ] = item

    return result


def append_cache(item):

    with CACHE.open(
        "a"
    ) as f:

        f.write(
            json.dumps(
                item
            )
            + "\n"
        )


# ============================================================
# DESCRIPTION GENERATION
# ============================================================

def get_description(
    category,
    source_path,
    boxed_path,
    state_id,
    frame_id,
    model,
    processor,
    cache,
):

    key = (
        "description|"
        + state_id
        + "|"
        + frame_id
    )

    if key in cache:

        item = cache[
            key
        ]

        return (
            item[
                "description"
            ],
            item.get(
                "raw"
            ),
        )

    prompt = prompt_for_category(
        category
    )

    raw = qwen_call(
        boxed_path,
        prompt,
        model,
        processor,
    )

    description = (
        clean_description(
            raw
        )
    )

    item = {
        "cache_key":
            key,

        "state_id":
            state_id,

        "frame_id":
            frame_id,

        "description":
            description,

        "raw":
            raw,
    }

    append_cache(
        item
    )

    cache[
        key
    ] = item

    return (
        description,
        raw,
    )


def validate_uniqueness(
    expression,
    source_path,
    state_id,
    frame_id,
    model,
    processor,
    cache,
):

    key = (
        "unique|"
        + state_id
        + "|"
        + frame_id
        + "|"
        + expression
    )

    if key in cache:

        return cache[
            key
        ][
            "result"
        ]

    prompt = (
        UNIQUENESS_PROMPT
        .format(
            expression=expression
        )
    )

    raw = qwen_call(
        source_path,
        prompt,
        model,
        processor,
        max_new_tokens=8,
    )

    upper = raw.upper()

    if "NOT_FOUND" in upper:

        result = "NOT_FOUND"

    elif "AMBIGUOUS" in upper:

        result = "AMBIGUOUS"

    elif "UNIQUE" in upper:

        result = "UNIQUE"

    else:

        result = "AMBIGUOUS"

    item = {
        "cache_key":
            key,

        "state_id":
            state_id,

        "frame_id":
            frame_id,

        "expression":
            expression,

        "result":
            result,

        "raw":
            raw,
    }

    append_cache(
        item
    )

    cache[
        key
    ] = item

    return result


# ============================================================
# REFERRING EXPRESSION
# ============================================================

def make_expression(
    appearance,
    descriptors,
):

    phrase = appearance

    descriptor_texts = [
        x[
            "text"
        ]
        for x in descriptors
    ]

    if descriptor_texts:

        phrase += (
            " "
            + " ".join(
                descriptor_texts
            )
        )

    phrase = re.sub(
        r"\s+",
        " ",
        phrase,
    ).strip()

    return (
        "the "
        + phrase
    )


# ============================================================
# QUESTION RENDERING
# ============================================================

def render_question(
    record,
    expressions,
):

    qi = record[
        "question_instance"
    ]

    family = qi[
        "question_family"
    ]

    if family == "QF_SPATIAL_RELATION":

        a = expressions.get(
            "A"
        )

        b = expressions.get(
            "B"
        )

        if (
            a
            and b
        ):

            return (
                f"What is the spatial relation of {a} "
                f"to {b}?"
            )

        if a:

            return (
                f"What is the spatial relation of {a} "
                "to the ego vehicle?"
            )

    elif family == "QF_MAP_RELATION":

        target = expressions[
            "TARGET"
        ]

        layer = qi.get(
            "map_layer"
        )

        name = {
            "ped_crossing":
                "pedestrian crossing",

            "walkway":
                "walkway",

            "lane":
                "lane",
        }[
            layer
        ]

        return (
            f"What is the relation between {target} "
            f"and the {name}?"
        )

    elif family == "QF_MOTION_STATE":

        target = expressions[
            "TARGET"
        ]

        return (
            f"Over the shown sequence, is {target} "
            "moving or stationary?"
        )

    elif family == "QF_TEMPORAL_RELATION":

        return (
            "Over the shown sequence, how does the "
            f"distance between {expressions['A']} "
            f"and {expressions['B']} change?"
        )

    elif family == "QF_TEMPORAL_RECOVERY":

        target = expressions[
            "TARGET"
        ]

        return (
            f"Can {target} be reliably recovered as "
            "the same physical object across the "
            "additional temporal frames?"
        )

    elif family == "QF_CROSS_VIEW_RECOVERY":

        target = expressions[
            "TARGET"
        ]

        return (
            f"Can {target} be reliably recovered as "
            "the same physical object across the "
            "additional camera views?"
        )

    elif family == DECISION_FAMILY:

        return (
            "Given the observed scene evolution, "
            "what should the ego vehicle do?"
        )

    return None


def semantic_answer(record):

    family = (
        record[
            "question_instance"
        ][
            "question_family"
        ]
    )

    if family in {
        "QF_TEMPORAL_RECOVERY",
        "QF_CROSS_VIEW_RECOVERY",
    }:

        return "RECOVERABLE"

    return (
        record
        .get(
            "reference_answer",
            {},
        )
        .get(
            "answer"
        )
    )


# ============================================================
# MAP FILTER
# ============================================================

def valid_map_question(record):

    qi = record[
        "question_instance"
    ]

    layer = qi.get(
        "map_layer"
    )

    if layer not in (
        MAP_LAYERS_ALLOWED
    ):

        return (
            False,
            "MAP_LAYER_NOT_MODEL_FACING",
        )

    return (
        True,
        "PASS",
    )


# ============================================================
# QA HTML
# ============================================================

def make_qa_sample(records):

    buckets = defaultdict(
        list
    )

    for record in records:

        family = record[
            "question_instance"
        ][
            "question_family"
        ]

        location = record[
            "question_instance"
        ].get(
            "location",
            "UNKNOWN",
        )

        buckets[
            (
                family,
                location,
            )
        ].append(
            record
        )

    for key in buckets:

        buckets[key].sort(
            key=lambda x:
                stable_hash(
                    x[
                        "question_instance"
                    ][
                        "id"
                    ]
                )
        )

    keys = sorted(
        buckets
    )

    cursor = {
        key: 0
        for key in keys
    }

    sample = []

    while (
        len(sample)
        < QA_SAMPLE_SIZE
    ):

        moved = False

        for key in keys:

            i = cursor[key]

            if (
                i
                >= len(
                    buckets[key]
                )
            ):
                continue

            sample.append(
                buckets[key][i]
            )

            cursor[key] += 1

            moved = True

            if (
                len(sample)
                >= QA_SAMPLE_SIZE
            ):
                break

        if not moved:
            break

    return sample


def write_qa_html(
    records,
):

    cards = []

    for i, record in enumerate(
        records,
        start=1,
    ):

        qi = record[
            "question_instance"
        ]

        qmeta = record[
            "track_a_question"
        ]

        target_html = []

        for target in (
            qmeta.get(
                "targets",
                []
            )
        ):

            original = (
                target[
                    "construction_original_copy"
                ]
            )

            boxed = (
                target[
                    "construction_boxed_copy"
                ]
            )

            descriptors = ", ".join(
                target.get(
                    "query_safe_graph_descriptors",
                    [],
                )
            )

            target_html.append(
                f"""
                <div class="target">
                  <h3>Target {html.escape(target["role"])}</h3>

                  <div class="images">
                    <div>
                      <b>Original benchmark image</b>
                      <img src="{html.escape(original)}">
                    </div>

                    <div>
                      <b>Construction-only box</b>
                      <img src="{html.escape(boxed)}">
                    </div>
                  </div>

                  <table>
                    <tr>
                      <th>Graph category</th>
                      <td>{html.escape(str(target["graph_category"]))}</td>
                    </tr>
                    <tr>
                      <th>Same-type count</th>
                      <td>{target["same_type_count"]}</td>
                    </tr>
                    <tr>
                      <th>VLM appearance</th>
                      <td><b>{html.escape(target["appearance_description"])}</b></td>
                    </tr>
                    <tr>
                      <th>Safe graph descriptors</th>
                      <td>{html.escape(descriptors)}</td>
                    </tr>
                    <tr>
                      <th>Final expression</th>
                      <td><b>{html.escape(target["referring_expression"])}</b></td>
                    </tr>
                    <tr>
                      <th>Uniqueness validator</th>
                      <td>{html.escape(target["uniqueness_validation"])}</td>
                    </tr>
                  </table>
                </div>
                """
            )

        cards.append(
            f"""
            <section class="card" data-qid="{html.escape(qi["id"])}">

              <h2>
                #{i} — {html.escape(qi["question_family"])}
              </h2>

              <p>
                <b>{html.escape(qi["id"])}</b>
                &nbsp;&nbsp;
                {html.escape(str(qi.get("location", "")))}
              </p>

              {''.join(target_html)}

              <div class="question">
                <b>FINAL QUESTION</b><br>
                {html.escape(qmeta["question"])}
              </div>

              <div class="answer">
                <b>SEMANTIC REFERENCE</b><br>
                {html.escape(str(qmeta["semantic_reference_answer"]))}
              </div>

              <div class="review">

                <label>
                  <input type="checkbox" value="GOOD">
                  GOOD
                </label>

                <label>
                  <input type="checkbox" value="AMBIGUOUS_REFERENT">
                  AMBIGUOUS_REFERENT
                </label>

                <label>
                  <input type="checkbox" value="WRONG_APPEARANCE">
                  WRONG_APPEARANCE
                </label>

                <label>
                  <input type="checkbox" value="ANSWER_LEAK">
                  ANSWER_LEAK
                </label>

                <label>
                  <input type="checkbox" value="BAD_QUESTION">
                  BAD_QUESTION
                </label>

                <label>
                  <input type="checkbox" value="OTHER">
                  OTHER
                </label>

                <br><br>

                <textarea rows="2"
                  placeholder="Optional note"></textarea>

              </div>

            </section>
            """
        )

    page = f"""
<!DOCTYPE html>
<html>

<head>

<meta charset="utf-8">

<title>
DriveAnswer Track A Question QA v1
</title>

<style>

body {{
  font-family: Arial, sans-serif;
  max-width: 1500px;
  margin: 20px auto;
  padding: 0 18px;
  background: #f5f5f5;
}}

.toolbar {{
  position: sticky;
  top: 0;
  z-index: 100;
  background: white;
  border: 1px solid #aaa;
  padding: 12px;
}}

.card {{
  background: white;
  padding: 20px;
  margin: 24px 0;
  border: 1px solid #ccc;
  border-radius: 8px;
}}

.target {{
  margin-top: 16px;
  border-top: 1px solid #ddd;
  padding-top: 14px;
}}

.images {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 14px;
}}

img {{
  width: 100%;
  max-height: 460px;
  object-fit: contain;
  background: #111;
}}

table {{
  width: 100%;
  border-collapse: collapse;
  margin-top: 10px;
}}

th, td {{
  border: 1px solid #ddd;
  padding: 8px;
  text-align: left;
}}

th {{
  width: 250px;
  background: #eee;
}}

.question,
.answer {{
  margin-top: 16px;
  padding: 14px;
  background: #f2f2f2;
  font-size: 18px;
}}

.review {{
  margin-top: 16px;
  padding: 12px;
  border: 2px dashed #888;
}}

.review label {{
  margin-right: 12px;
}}

textarea {{
  width: 98%;
}}

button {{
  padding: 8px 14px;
  margin-right: 10px;
}}

</style>


<script>

function collectReviews() {{

  const out = [];

  document.querySelectorAll(
    '.card'
  ).forEach(card => {{

    const labels = [];

    card.querySelectorAll(
      'input[type="checkbox"]:checked'
    ).forEach(cb => {{
      labels.push(cb.value);
    }});

    out.push({{
      question_id:
        card.dataset.qid,

      labels:
        labels,

      notes:
        card.querySelector(
          'textarea'
        ).value
    }});

  }});

  return out;
}}


function saveReviews() {{

  localStorage.setItem(
    'driveanswer_track_a_question_qa_v1',
    JSON.stringify(
      collectReviews()
    )
  );

  alert(
    'Reviews saved in browser.'
  );
}}


function loadReviews() {{

  const raw =
    localStorage.getItem(
      'driveanswer_track_a_question_qa_v1'
    );

  if (!raw) return;

  const records =
    JSON.parse(raw);

  const lookup = {{}};

  records.forEach(r => {{
    lookup[
      r.question_id
    ] = r;
  }});

  document.querySelectorAll(
    '.card'
  ).forEach(card => {{

    const r =
      lookup[
        card.dataset.qid
      ];

    if (!r) return;

    card.querySelectorAll(
      'input[type="checkbox"]'
    ).forEach(cb => {{

      cb.checked =
        r.labels.includes(
          cb.value
        );

    }});

    card.querySelector(
      'textarea'
    ).value =
      r.notes || '';

  }});
}}


function exportReviews() {{

  const blob =
    new Blob(
      [
        JSON.stringify(
          collectReviews(),
          null,
          2
        )
      ],
      {{
        type:
          'application/json'
      }}
    );

  const url =
    URL.createObjectURL(
      blob
    );

  const a =
    document.createElement(
      'a'
    );

  a.href = url;

  a.download =
    'driveanswer_track_a_question_qa_v1_reviews.json';

  a.click();

  URL.revokeObjectURL(
    url
  );
}}


window.onload =
  loadReviews;

</script>

</head>

<body>

<div class="toolbar">

  <b>
    DriveAnswer Track A — post-construction QA
  </b>

  &nbsp;&nbsp;

  <button onclick="saveReviews()">
    Save Reviews
  </button>

  <button onclick="exportReviews()">
    Export Reviews
  </button>

</div>

<h1>
DriveAnswer Track A Question QA v1
</h1>

<p>
Boxes are construction-only. The benchmark uses the
original unboxed nuScenes images.
</p>

{''.join(cards)}

</body>

</html>
"""

    QA_HTML.write_text(
        page
    )


# ============================================================
# MAIN
# ============================================================

def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    CONSTRUCTION_IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache = load_cache()

    print(
        "cached VLM operations:",
        f"{len(cache):,}",
        flush=True,
    )

    print(
        "Loading Qwen3-VL...",
        flush=True,
    )

    processor = (
        AutoProcessor
        .from_pretrained(
            MODEL_PATH,
            trust_remote_code=True,
        )
    )

    model = (
        Qwen3VLForConditionalGeneration
        .from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    )

    model.eval()

    print(
        "Model loaded.",
        flush=True,
    )

    graph_cache = {}

    counters = Counter()
    accepted_by_family = Counter()
    rejected_by_family = Counter()
    accepted_by_answer = defaultdict(
        Counter
    )

    accepted_records = []

    with (
        INPUT.open() as fin,
        OUTPUT.open("w") as fout,
        REJECTED.open("w") as freject,
    ):

        for row_idx, line in enumerate(
            fin,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            record = json.loads(
                line
            )

            qi = record[
                "question_instance"
            ]

            qid = qi[
                "id"
            ]

            family = qi[
                "question_family"
            ]

            graph_file = qi[
                "graph_file"
            ]

            counters[
                "INPUT"
            ] += 1

            # =================================================
            # DECISION
            # No object referring expression required.
            # =================================================

            if family == DECISION_FAMILY:

                question = (
                    render_question(
                        record,
                        {},
                    )
                )

                record[
                    "track_a_question"
                ] = {
                    "version":
                        "TRACK_A_QUESTION_V1",

                    "question":
                        question,

                    "template_id":
                        "DECISION_V1",

                    "semantic_reference_answer":
                        semantic_answer(
                            record
                        ),

                    "referential_validity":
                        "SCENE_LEVEL_NO_EXPLICIT_REFERENT",

                    "targets":
                        [],

                    "benchmark_images_have_boxes":
                        False,
                }

                fout.write(
                    json.dumps(
                        record
                    )
                    + "\n"
                )

                accepted_records.append(
                    record
                )

                accepted_by_family[
                    family
                ] += 1

                accepted_by_answer[
                    family
                ][
                    str(
                        semantic_answer(
                            record
                        )
                    )
                ] += 1

                counters[
                    "ACCEPT"
                ] += 1

                continue

            # =================================================
            # MAP POLICY
            # =================================================

            if (
                family
                == "QF_MAP_RELATION"
            ):

                ok, reason = (
                    valid_map_question(
                        record
                    )
                )

                if not ok:

                    rejected_by_family[
                        family
                    ] += 1

                    counters[
                        reason
                    ] += 1

                    freject.write(
                        json.dumps({
                            "question_id":
                                qid,

                            "family":
                                family,

                            "reason":
                                reason,

                            "map_layer":
                                qi.get(
                                    "map_layer"
                                ),
                        })
                        + "\n"
                    )

                    continue

            # =================================================
            # GRAPH
            # =================================================

            if (
                graph_file
                not in graph_cache
            ):

                graph_path = (
                    GRAPHS
                    / graph_file
                )

                if not graph_path.exists():

                    counters[
                        "MISSING_GRAPH"
                    ] += 1

                    rejected_by_family[
                        family
                    ] += 1

                    continue

                graph_cache[
                    graph_file
                ] = (
                    build_graph_index(
                        json.loads(
                            graph_path
                            .read_text()
                        )
                    )
                )

            index = graph_cache[
                graph_file
            ]

            targets = targets_for_record(
                record
            )

            if not targets:

                counters[
                    "NO_TARGET"
                ] += 1

                rejected_by_family[
                    family
                ] += 1

                continue

            expressions = {}
            target_metadata = []

            reject_reason = None

            # =================================================
            # TARGET DESCRIPTION
            # =================================================

            for role, state_id in targets:

                state = index[
                    "states"
                ].get(
                    state_id
                )

                if not state:

                    reject_reason = (
                        "MISSING_TARGET_STATE"
                    )

                    break

                state_attrs = attrs(
                    state
                )

                category = (
                    state_attrs.get(
                        "category"
                    )
                )

                best = (
                    best_construction_observation(
                        record,
                        state_id,
                        index,
                    )
                )

                if best is None:

                    reject_reason = (
                        "NO_USABLE_CONSTRUCTION_VIEW"
                    )

                    break

                (
                    obs_score,
                    source_state_id,
                    frame_id,
                    edge,
                    frame,
                    bbox,
                ) = best

                frame_attrs = attrs(
                    frame
                )

                filename = (
                    frame_attrs.get(
                        "filename"
                    )
                )

                if not filename:

                    reject_reason = (
                        "MISSING_FRAME_FILENAME"
                    )

                    break

                source_path = (
                    NUSCENES_ROOT
                    / filename
                )

                if not source_path.exists():

                    reject_reason = (
                        "MISSING_IMAGE"
                    )

                    break

                duplicate_count = (
                    same_type_count(
                        source_state_id,
                        frame_id,
                        index,
                    )
                )

                # Repeated cones/bins/barriers:
                # do not waste inference.
                if (
                    high_duplicate_risk(
                        category
                    )
                    and duplicate_count > 1
                ):

                    reject_reason = (
                        "REPEATED_INTERCHANGEABLE_OBJECT"
                    )

                    break

                stem = (
                    safe_filename(
                        source_state_id
                    )
                    + "_"
                    + safe_filename(
                        frame_id
                    )
                )

                original_copy = (
                    CONSTRUCTION_IMAGE_DIR
                    / (
                        stem
                        + "_original.jpg"
                    )
                )

                boxed_copy = (
                    CONSTRUCTION_IMAGE_DIR
                    / (
                        stem
                        + "_boxed.jpg"
                    )
                )

                if (
                    not original_copy.exists()
                ):

                    Image.open(
                        source_path
                    ).convert(
                        "RGB"
                    ).save(
                        original_copy,
                        quality=92,
                    )

                if (
                    not boxed_copy.exists()
                ):

                    draw_box(
                        source_path,
                        bbox,
                        boxed_copy,
                    )

                (
                    appearance,
                    raw_description,
                ) = get_description(
                    category,
                    source_path,
                    boxed_copy,
                    source_state_id,
                    frame_id,
                    model,
                    processor,
                    cache,
                )

                if (
                    appearance
                    == "AMBIGUOUS"
                ):

                    reject_reason = (
                        "VLM_APPEARANCE_AMBIGUOUS"
                    )

                    break

                # Generic pedestrian descriptions are not
                # acceptable when several pedestrians exist.
                if (
                    is_pedestrian(
                        category
                    )
                    and duplicate_count > 1
                    and appearance
                    in {
                        "person",
                        "pedestrian",
                        "person in light clothing",
                        "person in dark clothing",
                    }
                ):

                    reject_reason = (
                        "PEDESTRIAN_DESCRIPTION_TOO_GENERIC"
                    )

                    break

                safe_descriptors = (
                    query_safe_descriptors(
                        record,
                        role,
                        state_id,
                        index,
                    )
                )

                expression = (
                    make_expression(
                        appearance,
                        safe_descriptors,
                    )
                )

                # ------------------------------------------------
                # Crowded cases need an explicit independent
                # uniqueness check on the UNBOXED image.
                # ------------------------------------------------

                should_validate = (
                    duplicate_count > 1
                    or is_pedestrian(
                        category
                    )
                )

                if should_validate:

                    uniqueness = (
                        validate_uniqueness(
                            expression,
                            source_path,
                            source_state_id,
                            frame_id,
                            model,
                            processor,
                            cache,
                        )
                    )

                else:

                    uniqueness = (
                        "UNIQUE_BY_SINGLE_TYPE_INSTANCE"
                    )

                if uniqueness in {
                    "AMBIGUOUS",
                    "NOT_FOUND",
                }:

                    reject_reason = (
                        "REFERENT_"
                        + uniqueness
                    )

                    break

                expressions[
                    role
                ] = expression

                target_metadata.append({
                    "role":
                        role,

                    "target_state_id":
                        state_id,

                    "description_source_state_id":
                        source_state_id,

                    "construction_frame_id":
                        frame_id,

                    "construction_filename":
                        filename,

                    "bbox_xyxy":
                        bbox,

                    "graph_category":
                        category,

                    "coarse_category":
                        coarse_category(
                            category
                        ),

                    "same_type_count":
                        duplicate_count,

                    "appearance_description":
                        appearance,

                    "vlm_raw_description":
                        raw_description,

                    "query_safe_graph_descriptors": [
                        item[
                            "text"
                        ]
                        for item
                        in safe_descriptors
                    ],

                    "referring_expression":
                        expression,

                    "uniqueness_validation":
                        uniqueness,

                    "construction_original_copy":
                        str(
                            original_copy
                            .relative_to(
                                OUTDIR
                            )
                        ),

                    "construction_boxed_copy":
                        str(
                            boxed_copy
                            .relative_to(
                                OUTDIR
                            )
                        ),
                })

            # =================================================
            # REJECT
            # =================================================

            if reject_reason:

                counters[
                    reject_reason
                ] += 1

                rejected_by_family[
                    family
                ] += 1

                freject.write(
                    json.dumps({
                        "question_id":
                            qid,

                        "family":
                            family,

                        "location":
                            qi.get(
                                "location"
                            ),

                        "reason":
                            reject_reason,

                        "targets":
                            target_metadata,
                    })
                    + "\n"
                )

                continue

            # =================================================
            # FINAL QUESTION
            # =================================================

            question = render_question(
                record,
                expressions,
            )

            if not question:

                counters[
                    "QUESTION_RENDER_FAILED"
                ] += 1

                rejected_by_family[
                    family
                ] += 1

                continue

            answer = semantic_answer(
                record
            )

            record[
                "track_a_question"
            ] = {
                "version":
                    "TRACK_A_QUESTION_V1",

                "question":
                    question,

                "semantic_reference_answer":
                    answer,

                "referring_expressions":
                    expressions,

                "targets":
                    target_metadata,

                "referential_validity":
                    "PASS_AUTO_CONSTRUCTION",

                "benchmark_images_have_boxes":
                    False,

                "construction_boxes_hidden_from_models":
                    True,

                "answer_leak_filter":
                    "QUERY_AWARE_GRAPH_DESCRIPTOR_FILTER_V1",
            }

            fout.write(
                json.dumps(
                    record
                )
                + "\n"
            )

            accepted_records.append(
                record
            )

            counters[
                "ACCEPT"
            ] += 1

            accepted_by_family[
                family
            ] += 1

            accepted_by_answer[
                family
            ][
                str(answer)
            ] += 1

            if (
                row_idx % 250
                == 0
            ):

                print(
                    f"[{row_idx:6d}] "
                    f"accepted="
                    f"{counters['ACCEPT']:,} "
                    f"rejected="
                    f"{row_idx - counters['ACCEPT']:,} "
                    f"cache="
                    f"{len(cache):,}",
                    flush=True,
                )

    # ============================================================
    # QA SAMPLE
    # ============================================================

    qa_sample = (
        make_qa_sample(
            accepted_records
        )
    )

    write_qa_html(
        qa_sample
    )

    # ============================================================
    # AUDIT
    # ============================================================

    result = {
        "version":
            "DriveAnswer-Track-A-Questions-v1",

        "input_l4_records":
            counters[
                "INPUT"
            ],

        "accepted_questions":
            counters[
                "ACCEPT"
            ],

        "rejected_questions":
            (
                counters[
                    "INPUT"
                ]
                - counters[
                    "ACCEPT"
                ]
            ),

        "accepted_by_family":
            dict(
                accepted_by_family
            ),

        "rejected_by_family":
            dict(
                rejected_by_family
            ),

        "accepted_by_semantic_answer": {
            family:
                dict(counter)

            for family, counter
            in accepted_by_answer.items()
        },

        "status_counts":
            dict(
                counters
            ),

        "qa_sample_size":
            len(
                qa_sample
            ),

        "policy": {
            "benchmark_images_have_boxes":
                False,

            "construction_boxes_only":
                True,

            "initial_visual_grounding_given_to_model":
                False,

            "pedestrian_description":
                "APPEARANCE_PLUS_ACTION_WHEN_VISIBLE",

            "crowded_referents":
                "VLM_UNIQUENESS_VALIDATION",

            "repeated_interchangeable_objects":
                "DROP",

            "ambiguous_or_blurry_descriptions":
                "DROP",

            "two_target_question_with_bad_target":
                "DROP_WHOLE_QUESTION",

            "answer_leaking_graph_descriptor":
                "REMOVE",

            "model_facing_map_layers": [
                "ped_crossing",
                "walkway",
                "lane",
            ],

            "excluded_map_layers": [
                "lane_connector",
                "road_segment",
            ],

            "recovery_semantic_answer":
                "RECOVERABLE",

            "weak_configuration_behavior":
                "ABSTAIN",

            "description_model":
                str(
                    MODEL_PATH
                ),

            "description_cache":
                str(
                    CACHE
                ),
        },
    }

    AUDIT.write_text(
        json.dumps(
            result,
            indent=2,
        )
    )

    print(
        "\n"
        + "=" * 80
    )

    print(
        "DRIVEANSWER TRACK A QUESTION CONSTRUCTION"
    )

    print(
        "=" * 80
    )

    print(
        "input:",
        f"{counters['INPUT']:,}",
    )

    print(
        "accepted:",
        f"{counters['ACCEPT']:,}",
    )

    print(
        "rejected:",
        f"{counters['INPUT'] - counters['ACCEPT']:,}",
    )

    print(
        "\nACCEPTED BY FAMILY"
    )

    for family, n in (
        accepted_by_family
        .most_common()
    ):

        print(
            f"  {family:36s} "
            f"{n:,}"
        )

    print(
        "\nREJECTED BY FAMILY"
    )

    for family, n in (
        rejected_by_family
        .most_common()
    ):

        print(
            f"  {family:36s} "
            f"{n:,}"
        )

    print(
        "\nTOP REJECTION REASONS"
    )

    skip = {
        "INPUT",
        "ACCEPT",
    }

    reasons = [
        (
            key,
            value,
        )
        for key, value
        in counters.items()
        if key not in skip
    ]

    reasons.sort(
        key=lambda x:
            x[1],
        reverse=True,
    )

    for key, value in reasons:

        print(
            f"  {key:45s} "
            f"{value:,}"
        )

    print(
        "\nQuestions:"
    )

    print(
        OUTPUT
    )

    print(
        "\nRejected:"
    )

    print(
        REJECTED
    )

    print(
        "\nQA review:"
    )

    print(
        QA_HTML
    )

    print(
        "\nAudit:"
    )

    print(
        AUDIT
    )


if __name__ == "__main__":
    main()
