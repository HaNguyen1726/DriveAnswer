#!/usr/bin/env python3
"""
44b_benchmark_qwen_full_mini_cleanup.py

Cleanup runner for DriveAnswer mini.

This WRAPS the existing 44_benchmark_qwen_full_mini.py and fixes the issues
found in the first full run:

1. Reconstructs missing static spatial/map images from Stage-1 graphs.
2. Adds non-answer-leaking referent hints (entity category / ego / map layer)
   so "referenced road user" questions are actually groundable.
3. Adds point grounding in addition to box grounding:
      - correct view/frame
      - point-in-gold-box accuracy
      - box IoU / IoU@0.5
4. Reports metric COVERAGE explicitly.
5. Does NOT fabricate fact-level gold support states. If V4 does not serialize
   them, support-state macro-F1 remains N/A with coverage=0.
6. Does NOT silently promote PROVISIONALLY_SUFFICIENT to final gold.
   Provisional sufficiency is reported separately as secondary coverage.
7. Excludes truly non-groundable static cases from model scoring with a clear
   INPUT_NOT_GROUNDABLE error instead of silently scoring an undefined query.

Requirement:
  44_benchmark_qwen_full_mini.py must be in the same project directory.

Run smoke test:
  python 44b_benchmark_qwen_full_mini_cleanup.py \
    --endpoint http://127.0.0.1:8000/v1 \
    --model Qwen/Qwen3-VL-4B-Instruct \
    --limit 8

Full:
  python 44b_benchmark_qwen_full_mini_cleanup.py \
    --endpoint http://127.0.0.1:8000/v1 \
    --model Qwen/Qwen3-VL-4B-Instruct
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
BASE_PATH = HERE / "44_benchmark_qwen_full_mini.py"

if not BASE_PATH.exists():
    raise SystemExit(
        f"Missing {BASE_PATH}\n"
        "Put 44b in the same directory as 44_benchmark_qwen_full_mini.py."
    )

spec = importlib.util.spec_from_file_location("driveanswer44", BASE_PATH)
m = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(m)


GRAPH_DIR = (
    Path.home()
    / "Desktop/nuscenes/driveanswer_stage1_v2_world_truth_temporal/graphs"
)


# ----------------------------------------------------------------------
# Graph helpers
# ----------------------------------------------------------------------

def _candidate(rec: dict) -> dict:
    return m.source_candidate(rec)


def _raw(c: dict) -> dict:
    return c.get("raw_record") if isinstance(c.get("raw_record"), dict) else {}


def _graph_path(rec: dict) -> Path | None:
    c = _candidate(rec)
    raw = _raw(c)

    for obj in (c, raw):
        for key in ("graph_path", "graph_source_path"):
            value = obj.get(key)
            if isinstance(value, str):
                p = Path(value).expanduser()
                if p.exists():
                    return p

    gid = raw.get("graph_id") or c.get("graph_id")
    if isinstance(gid, str) and gid.startswith("graph:"):
        token = gid.split(":", 1)[1]
        p = GRAPH_DIR / f"{token}.json"
        if p.exists():
            return p

    # Candidate key often contains ego/sample token, but use graph_id only
    # rather than guessing if not available.
    return None


def _load_graph(rec: dict) -> dict | None:
    p = _graph_path(rec)
    if p is None:
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _nodes(graph):
    x = graph.get("nodes", [])
    if isinstance(x, dict):
        return list(x.values())
    return x if isinstance(x, list) else []


def _edges(graph):
    x = graph.get("edges", [])
    if isinstance(x, dict):
        return list(x.values())
    return x if isinstance(x, list) else []


def _node_map(graph):
    return {
        str(n.get("id") or n.get("node_id")): n
        for n in _nodes(graph)
        if n.get("id") or n.get("node_id")
    }


def _candidate_endpoints(rec: dict):
    c = _candidate(rec)
    raw = _raw(c)
    ids = raw.get("candidate_ids")
    if not isinstance(ids, dict):
        ids = {}

    fam = rec.get("question_family")

    if fam == "QF_SPATIAL_RELATION":
        a = ids.get("source_node_id") or ids.get("entity_a")
        b = ids.get("target_node_id") or ids.get("entity_b")
        return [x for x in [a, b] if isinstance(x, str)]

    if fam == "QF_MAP_RELATION":
        entity = ids.get("entity_node_id") or ids.get("source_node_id")
        map_id = ids.get("map_node_id") or ids.get("target_node_id")
        return [x for x in [entity, map_id] if isinstance(x, str)]

    return []


def _frame_nodes(graph):
    return {
        str(n.get("id")): n
        for n in _nodes(graph)
        if n.get("node_type") == "CameraFrame"
    }


def _observations_for(graph, entity_id: str):
    frames = _frame_nodes(graph)
    out = []

    for e in _edges(graph):
        if e.get("source") != entity_id:
            continue
        if e.get("relation") not in {"observed_in", "partially_observed_in"}:
            continue

        fr = frames.get(str(e.get("target")))
        if not fr:
            continue

        bbox = e.get("bbox_2d")
        ph = e.get("pixel_height")
        rel = e.get("relation")

        out.append({
            "entity_id": entity_id,
            "frame_id": e.get("target"),
            "camera": fr.get("camera") or e.get("camera"),
            "filename": fr.get("filename"),
            "frame_width": fr.get("width", 1600),
            "frame_height": fr.get("height", 900),
            "bbox_2d": bbox,
            "pixel_height": float(ph) if isinstance(ph, (int, float)) else 0.0,
            "clean": rel == "observed_in",
        })

    return out


def _static_graph_image_records(rec: dict):
    graph = _load_graph(rec)
    if not graph:
        return []

    endpoints = _candidate_endpoints(rec)
    fam = rec.get("question_family")

    # Map regions do not have camera projection boxes.
    visual_entities = [
        x for x in endpoints
        if not x.startswith("map:")
        and not x.startswith("ego:")
    ]

    frame_nodes = _frame_nodes(graph)

    # If the query is ego-to-map, there is no independently groundable road-user
    # object. Return front image for answer inspection, but mark it non-groundable
    # later rather than pretending there is a gold target box.
    if not visual_entities:
        front = [
            fr for fr in frame_nodes.values()
            if fr.get("camera") == "CAM_FRONT"
        ]
        if not front:
            front = list(frame_nodes.values())
        if not front:
            return []
        fr = front[0]
        return [{
            "filename": fr.get("filename"),
            "camera": fr.get("camera"),
            "role_hint": "SINGLE_VIEW",
            "order": 0,
            "frame_index": 1,
        }]

    obs_by_entity = {
        ent: _observations_for(graph, ent)
        for ent in visual_entities
    }

    # Two non-ego endpoints: require a common camera frame so the relation is
    # actually visible in one observation.
    if len(visual_entities) >= 2:
        per_frame = defaultdict(dict)
        for ent, obs in obs_by_entity.items():
            for o in obs:
                per_frame[o["frame_id"]][ent] = o

        common = []
        for fid, d in per_frame.items():
            if all(ent in d for ent in visual_entities):
                score = sum(
                    (10000 if d[ent]["clean"] else 0) + d[ent]["pixel_height"]
                    for ent in visual_entities
                )
                common.append((score, fid, d))

        if common:
            common.sort(reverse=True, key=lambda x: x[0])
            _, fid, d = common[0]
            any_o = next(iter(d.values()))
            return [{
                "filename": any_o["filename"],
                "camera": any_o["camera"],
                "role_hint": "COMMON_ENDPOINT_VIEW",
                "order": 0,
                "frame_index": 1,
            }]

    # One visual entity (agent-vs-ego, or agent-vs-map): choose best observation.
    choices = []
    for ent, obs in obs_by_entity.items():
        for o in obs:
            score = (10000 if o["clean"] else 0) + o["pixel_height"]
            choices.append((score, o))

    if choices:
        choices.sort(reverse=True, key=lambda x: x[0])
        o = choices[0][1]
        return [{
            "filename": o["filename"],
            "camera": o["camera"],
            "role_hint": "TARGET_VIEW",
            "order": 0,
            "frame_index": 1,
        }]

    return []


# ----------------------------------------------------------------------
# Image extraction override
# ----------------------------------------------------------------------

_base_candidate_image_records = m.candidate_image_records


def candidate_image_records(rec: dict):
    out = _base_candidate_image_records(rec)

    # Static V4 cases had frames=[] in the first run. Reconstruct from graph.
    if not out and rec.get("question_family") in {
        "QF_SPATIAL_RELATION",
        "QF_MAP_RELATION",
    }:
        out = _static_graph_image_records(rec)

    return out


m.candidate_image_records = candidate_image_records


# ----------------------------------------------------------------------
# Non-answer-leaking referent hints
# ----------------------------------------------------------------------

def _entity_descriptor(graph: dict, node_id: str):
    if node_id.startswith("ego:"):
        return "EGO_VEHICLE"

    nodes = _node_map(graph)
    n = nodes.get(node_id, {})

    category = (
        n.get("category")
        or n.get("category_name")
        or n.get("entity_category")
        or n.get("node_type")
        or "ROAD_USER"
    )

    return str(category).replace("human.pedestrian.", "pedestrian.").replace(
        "vehicle.", ""
    )


def _referent_hint(rec: dict):
    fam = rec.get("question_family")
    if fam not in {"QF_SPATIAL_RELATION", "QF_MAP_RELATION"}:
        return ""

    graph = _load_graph(rec)
    if not graph:
        return ""

    endpoints = _candidate_endpoints(rec)
    if not endpoints:
        return ""

    if fam == "QF_SPATIAL_RELATION":
        vals = []
        for i, endpoint in enumerate(endpoints[:2]):
            role = "ENDPOINT_A" if i == 0 else "ENDPOINT_B"
            vals.append(f"{role}: {_entity_descriptor(graph, endpoint)}")
        return (
            "Query referents (type only; no location or answer is provided): "
            + "; ".join(vals)
        )

    # map relation
    entity = next((x for x in endpoints if not x.startswith("map:")), "")
    map_id = next((x for x in endpoints if x.startswith("map:")), "")
    map_layer = map_id.split(":", 2)[1] if map_id.startswith("map:") else "map element"

    entity_desc = _entity_descriptor(graph, entity) if entity else "ROAD_USER"
    return (
        "Query referents (type only; no location or answer is provided): "
        f"TARGET: {entity_desc}; MAP_ELEMENT_TYPE: {map_layer}"
    )


_base_user_text = m.user_text


def user_text(rec, choices, units, image_records):
    text = _base_user_text(rec, choices, units, image_records)
    hint = _referent_hint(rec)

    grounding_addendum = """
Additional grounding requirement:
- Also return point_norm=[x,y] for each grounded object, normalized to [0,1].
- point_norm should be the most visually confident point inside the queried object.
- bbox_norm is still required when you can justify a box.
""".strip()

    # Add point_norm to the JSON schema without changing answer choices.
    text = text.replace(
        '"bbox_norm": [0.0, 0.0, 1.0, 1.0]',
        '"point_norm": [0.5, 0.5],\n      "bbox_norm": [0.0, 0.0, 1.0, 1.0]',
    )

    if hint:
        text = text.replace(
            "Question:\n",
            hint + "\n\nQuestion:\n",
            1,
        )

    return text + "\n\n" + grounding_addendum


m.user_text = user_text


# ----------------------------------------------------------------------
# Ground-truth grounding override for graph-reconstructed static cases
# ----------------------------------------------------------------------

_base_grounding_gold = m.grounding_gold


def grounding_gold(rec: dict, image_records: list[dict]):
    gold = _base_grounding_gold(rec, image_records)
    if gold:
        return gold

    if rec.get("question_family") not in {
        "QF_SPATIAL_RELATION",
        "QF_MAP_RELATION",
    }:
        return gold

    graph = _load_graph(rec)
    if not graph or not image_records:
        return []

    filename = image_records[0]["filename"]
    frame_index = image_records[0]["frame_index"]
    camera = image_records[0].get("camera", "")

    endpoints = _candidate_endpoints(rec)
    visual_entities = [
        x for x in endpoints
        if not x.startswith("map:")
        and not x.startswith("ego:")
    ]

    out = []
    for i, ent in enumerate(visual_entities):
        role = (
            "ENDPOINT_A"
            if rec.get("question_family") == "QF_SPATIAL_RELATION" and i == 0
            else "ENDPOINT_B"
            if rec.get("question_family") == "QF_SPATIAL_RELATION" and i == 1
            else "TARGET"
        )

        matching = [
            o for o in _observations_for(graph, ent)
            if o["filename"] == filename
        ]

        for o in matching[:1]:
            out.append({
                "role": role,
                "frame_index": frame_index,
                "camera": camera or o["camera"],
                "bbox_norm": m.bbox_norm(
                    o["bbox_2d"],
                    o["frame_width"],
                    o["frame_height"],
                ),
            })

    return out


m.grounding_gold = grounding_gold


# ----------------------------------------------------------------------
# Point grounding
# ----------------------------------------------------------------------

_base_normalize_pred_grounding = m.normalize_pred_grounding


def normalize_pred_grounding(pred):
    vals = pred.get("grounding")
    if not isinstance(vals, list):
        return []

    out = []
    for g in vals:
        if not isinstance(g, dict):
            continue

        try:
            fi = int(g.get("frame_index"))
        except Exception:
            fi = None

        box = g.get("bbox_norm")
        if isinstance(box, list) and len(box) == 4:
            try:
                box = [max(0.0, min(1.0, float(x))) for x in box]
            except Exception:
                box = None
        else:
            box = None

        point = g.get("point_norm")
        if isinstance(point, list) and len(point) == 2:
            try:
                point = [max(0.0, min(1.0, float(x))) for x in point]
            except Exception:
                point = None
        else:
            point = None

        # If model supplied a box but no point, use box center.
        if point is None and box is not None:
            point = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]

        out.append({
            "role": m.upper(g.get("role")) or "TARGET",
            "frame_index": fi,
            "camera": m.norm(g.get("camera")),
            "bbox_norm": box,
            "point_norm": point,
        })

    return out


m.normalize_pred_grounding = normalize_pred_grounding


def _point_in_box(point, box):
    if not point or not box:
        return None
    x, y = point
    x1, y1, x2, y2 = box
    return int(x1 <= x <= x2 and y1 <= y <= y2)


def score_grounding(pred_ground, gold_ground):
    if not gold_ground:
        return {
            "grounding_evaluable": False,
            "view_frame_accuracy": None,
            "point_in_box_accuracy": None,
            "mean_best_iou": None,
            "iou50_accuracy": None,
        }

    if not pred_ground:
        return {
            "grounding_evaluable": True,
            "view_frame_accuracy": 0.0,
            "point_in_box_accuracy": 0.0,
            "mean_best_iou": 0.0,
            "iou50_accuracy": 0.0,
        }

    view_hits = []
    point_hits = []
    best_ious = []

    for gg in gold_ground:
        role_matches = [
            pg for pg in pred_ground
            if pg["role"] == gg["role"]
        ]
        candidates = role_matches or pred_ground

        best_view = 0
        best_point = 0
        best_iou = 0.0

        for pg in candidates:
            same_frame = pg["frame_index"] == gg["frame_index"]
            same_cam = (
                not gg.get("camera")
                or not pg.get("camera")
                or m.upper(pg["camera"]) == m.upper(gg["camera"])
            )

            if same_frame and same_cam:
                best_view = 1

                hit = _point_in_box(
                    pg.get("point_norm"),
                    gg.get("bbox_norm"),
                )
                if hit is not None:
                    best_point = max(best_point, hit)

            if gg.get("bbox_norm") and pg.get("bbox_norm"):
                val = m.iou(pg["bbox_norm"], gg["bbox_norm"])
                if val is not None:
                    best_iou = max(best_iou, val)

        view_hits.append(best_view)

        if gg.get("bbox_norm") is not None:
            point_hits.append(best_point)
            best_ious.append(best_iou)

    return {
        "grounding_evaluable": True,
        "view_frame_accuracy": (
            sum(view_hits) / len(view_hits) if view_hits else None
        ),
        "point_in_box_accuracy": (
            sum(point_hits) / len(point_hits) if point_hits else None
        ),
        "mean_best_iou": (
            sum(best_ious) / len(best_ious) if best_ious else None
        ),
        "iou50_accuracy": (
            sum(x >= 0.5 for x in best_ious) / len(best_ious)
            if best_ious else None
        ),
    }


m.score_grounding = score_grounding


# ----------------------------------------------------------------------
# Sufficiency / support coverage
# ----------------------------------------------------------------------

_base_canonical_gold_sufficiency = m.canonical_gold_sufficiency


def _provisional_sufficiency(rec: dict):
    c = _candidate(rec)
    labels = c.get("automatic_labels")
    if not isinstance(labels, dict):
        return ""

    s = m.upper(
        labels.get("automatic_sufficiency")
        or labels.get("sufficiency")
    )

    mapping = {
        "PROVISIONALLY_SUFFICIENT": "SUFFICIENT",
        "PROVISIONALLY_INSUFFICIENT": "INSUFFICIENT",
        "PROVISIONALLY_AMBIGUOUS": "AMBIGUOUS",
        "PROVISIONALLY_UNAVAILABLE": "UNAVAILABLE",
    }
    return mapping.get(s, "")


def canonical_gold_sufficiency(rec: dict):
    # PRIMARY metrics use final labels only.
    return _base_canonical_gold_sufficiency(rec)


m.canonical_gold_sufficiency = canonical_gold_sufficiency


# ----------------------------------------------------------------------
# Score override to include point grounding
# ----------------------------------------------------------------------

_base_score_one = m.score_one


def score_one(rec, pred):
    out = _base_score_one(rec, pred)

    pg = normalize_pred_grounding(pred)
    ims = candidate_image_records(rec)
    gg = grounding_gold(rec, ims)
    g = score_grounding(pg, gg)

    out.update(g)
    out["provisional_gold_sufficiency"] = _provisional_sufficiency(rec)
    return out


m.score_one = score_one


# ----------------------------------------------------------------------
# Aggregate metrics with explicit coverage
# ----------------------------------------------------------------------

_base_aggregate_metrics = m.aggregate_metrics


def aggregate_metrics(rows):
    out = _base_aggregate_metrics(rows)

    n = len(rows)
    final_suff = [
        r for r in rows
        if r["score"].get("gold_sufficiency") in m.SUFFICIENCY_STATES
    ]
    provisional = [
        r for r in rows
        if r["score"].get("provisional_gold_sufficiency")
    ]

    prov_true = []
    prov_pred = []
    for r in provisional:
        gt = r["score"]["provisional_gold_sufficiency"]
        gp = r["score"].get("prediction_sufficiency")
        if gp in m.SUFFICIENCY_STATES:
            prov_true.append(gt)
            prov_pred.append(gp)

    out["coverage"] = {
        "total_scored_cases": n,
        "final_sufficiency_gold_cases": len(final_suff),
        "final_sufficiency_gold_fraction": (
            len(final_suff) / n if n else None
        ),
        "provisional_sufficiency_cases_not_used_as_primary_gold": len(provisional),
        "support_state_evaluable_units": out.get(
            "support_state_evaluable_units", 0
        ),
        "grounding_evaluable_cases": out.get(
            "grounding_evaluable_cases", 0
        ),
    }

    out["provisional_sufficiency_accuracy_secondary"] = (
        sum(a == b for a, b in zip(prov_true, prov_pred)) / len(prov_true)
        if prov_true else None
    )

    out["grounding_point_in_box_accuracy"] = m.mean_defined([
        r["score"].get("point_in_box_accuracy")
        for r in rows
    ])

    return out


m.aggregate_metrics = aggregate_metrics


# macro_by_family in base calls the module-global aggregate_metrics, so the
# override above propagates automatically.


# ----------------------------------------------------------------------
# Input validity: do not score undefined grounding references
# ----------------------------------------------------------------------

_base_build_messages = m.build_messages


def _is_groundable_static(rec, image_records):
    fam = rec.get("question_family")
    if fam not in {"QF_SPATIAL_RELATION", "QF_MAP_RELATION"}:
        return True

    gg = grounding_gold(rec, image_records)

    if fam == "QF_SPATIAL_RELATION":
        # At least one visual road-user endpoint must have gold localization.
        return bool(gg)

    if fam == "QF_MAP_RELATION":
        # Agent-vs-map is groundable for the road-user part. Ego-vs-map has no
        # independently localizable queried object in the camera image.
        endpoints = _candidate_endpoints(rec)
        has_visual_agent = any(
            not x.startswith("map:") and not x.startswith("ego:")
            for x in endpoints
        )
        return has_visual_agent and bool(gg)

    return True


def build_messages(rec, choices, root, nuscenes_root, fewshot_examples=None):
    messages, ims, sizes, missing = _base_build_messages(
        rec, choices, root, nuscenes_root, fewshot_examples
    )

    if not missing and ims and not _is_groundable_static(rec, ims):
        missing = ["INPUT_NOT_GROUNDABLE_WITH_CURRENT_QUERY_REFERENCE"]

    return messages, ims, sizes, missing


m.build_messages = build_messages


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

if __name__ == "__main__":
    # Use a separate output folder by temporarily wrapping Path behavior in the
    # easiest reproducible way: base script still writes qwen_full_mini_benchmark.
    # Rename/move the previous folder first if you want to preserve it.
    m.main()
