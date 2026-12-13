#!/usr/bin/env python3
"""
46j_refine_spatial_balanced_uniqueness.py

Refine legacy DriveAnswer READY questions into precise, visually grounded questions.

Pipeline:
  READY benchmark record
    -> extract queried ROI(s) + family + original question
    -> build non-answer-leaking referent description
    -> question-generator expert
    -> verifier expert
    -> accept / send to human review

IMPORTANT:
- Only the target ROI(s), object category/appearance, camera/frame context,
  and question family are exposed to the generator.
- The generator NEVER receives the gold relation/answer.
- The verifier checks uniqueness, non-leakage, grammatical clarity, and whether
  the question still asks the same family-level task.
- Generic legacy phrases such as "referenced road user", "highlighted object",
  and "grounded road user" are targeted first.
- To avoid evaluation-style affinity, this script writes the generator/verifier
  model names into provenance. Do not benchmark the same model as the final
  benchmark model without reporting that construction choice.

Run:
  cd ~/Desktop/nuscenes/driveanswer_world_truth_completion

  python 46j_refine_spatial_balanced_uniqueness.py \
    --endpoint http://127.0.0.1:8000/v1 \
    --generator-model Qwen/Qwen3-VL-4B-Instruct \
    --verifier-model Qwen/Qwen3-VL-4B-Instruct \
    --limit 10

Then full:
  python 46j_refine_spatial_balanced_uniqueness.py \
    --endpoint http://127.0.0.1:8000/v1 \
    --generator-model Qwen/Qwen3-VL-4B-Instruct \
    --verifier-model Qwen/Qwen3-VL-4B-Instruct

Outputs:
  driveanswer_question_refinement/
    refined_questions.jsonl
    accepted_refined_questions.jsonl
    needs_human_question_review.jsonl
    refinement_summary.json
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image


GENERIC_PATTERNS = [
    r"\breferenced road user\b",
    r"\breferenced road users\b",
    r"\bgrounded road user\b",
    r"\bhighlighted road user\b",
    r"\bhighlighted pedestrian\b",
    r"\bhighlighted vehicle\b",
    r"\bhighlighted object\b",
    r"\breferenced object\b",
    r"\breferenced entity\b",
    r"\btarget road user\b",
]


def needs_refinement(question: str) -> bool:
    q = norm(question).lower()
    return any(re.search(p, q, flags=re.IGNORECASE) for p in GENERIC_PATTERNS)

MAX_SIDE = 448


def norm(v: Any) -> str:
    return "" if v is None else str(v).strip()


def upper(v: Any) -> str:
    return norm(v).upper().replace(" ", "_").replace("-", "_")


def position_phrase(bbox, width=1600, height=900):
    """Convert a pixel bbox into a coarse image-position phrase."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return ""
    x1, y1, x2, y2 = map(float, bbox)
    cx = (x1 + x2) / 2.0 / float(width)
    cy = (y1 + y2) / 2.0 / float(height)

    h = "left" if cx < 0.33 else "right" if cx > 0.67 else "center"
    v = "upper" if cy < 0.40 else "lower" if cy > 0.68 else "middle"
    return f"{v} {h}"


def resolve_image(filename: str, project_root: Path, nuscenes_root: Path | None = None):
    """
    Resolve a nuScenes image filename robustly from:
      - absolute path
      - project-root-relative path
      - nuScenes-root-relative path
      - common samples/sweeps subpaths

    This is construction-time only; it does not alter benchmark records.
    """
    if not filename:
        return None

    p = Path(str(filename)).expanduser()
    if p.is_absolute() and p.exists():
        return p

    candidates = [project_root / p]

    if nuscenes_root is None:
        # Infer the nuScenes root from the known project layout.
        # .../Desktop/nuscenes/driveanswer_world_truth_completion
        nuscenes_root = project_root.parent

    candidates.extend([
        nuscenes_root / p,
        nuscenes_root / "v1.0-mini" / p,
    ])

    # If only a basename was serialized, search the standard nuScenes image dirs.
    if len(p.parts) == 1:
        for sub in ("samples", "sweeps"):
            base = nuscenes_root / sub
            if base.exists():
                for cam_dir in base.glob("CAM_*"):
                    candidates.append(cam_dir / p.name)

    for c in candidates:
        if c.exists():
            return c

    return None


def image_data_url(path: Path, crop=None, max_side: int = 448):
    """
    Encode a full image or construction-only ROI crop as a JPEG data URL for
    the local OpenAI-compatible VLM endpoint.
    """
    with Image.open(path) as im:
        im = im.convert("RGB")

        if crop is not None:
            if isinstance(crop, (list, tuple)) and len(crop) == 4:
                x1, y1, x2, y2 = map(float, crop)
                w, h = im.size
                padx = max(16, int(max(1.0, x2 - x1) * 0.30))
                pady = max(16, int(max(1.0, y2 - y1) * 0.30))
                box = (
                    max(0, int(x1 - padx)),
                    max(0, int(y1 - pady)),
                    min(w, int(x2 + padx)),
                    min(h, int(y2 + pady)),
                )
                im = im.crop(box)

        w, h = im.size
        scale = min(1.0, float(max_side) / max(w, h))
        if scale < 1.0:
            im = im.resize(
                (max(1, int(w * scale)), max(1, int(h * scale)))
            )

        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)

    return "data:image/jpeg;base64," + base64.b64encode(
        buf.getvalue()
    ).decode("ascii")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def source_candidate(rec: dict) -> dict:
    src = rec.get("source_record")
    if isinstance(src, dict):
        if isinstance(src.get("candidate"), dict):
            return src["candidate"]
        return src
    return rec


GRAPH_DIR = (
    Path.home()
    / "Desktop/nuscenes/driveanswer_stage1_v2_world_truth_temporal/graphs"
)


_GRAPH_ENDPOINT_INDEX = None

def _build_graph_endpoint_index():
    """
    Mini-scale deterministic fallback index:
      (endpoint_a, endpoint_b, relation) -> graph path
    and
      endpoint -> set(graph paths)

    This is used only when V4 candidate metadata does not serialize graph_path /
    graph_id / sample_token. It avoids guessing from edge_index alone.
    """
    global _GRAPH_ENDPOINT_INDEX
    if _GRAPH_ENDPOINT_INDEX is not None:
        return _GRAPH_ENDPOINT_INDEX

    endpoint_to_graphs = {}
    relation_triples = {}

    if not GRAPH_DIR.exists():
        _GRAPH_ENDPOINT_INDEX = (endpoint_to_graphs, relation_triples)
        return _GRAPH_ENDPOINT_INDEX

    for p in GRAPH_DIR.glob("*.json"):
        try:
            g = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue

        node_ids = {
            str(n.get("id") or n.get("node_id"))
            for n in _graph_nodes(g)
            if n.get("id") or n.get("node_id")
        }
        for nid in node_ids:
            endpoint_to_graphs.setdefault(nid, set()).add(p)

        for e in _graph_edges(g):
            s = str(e.get("source") or "")
            t = str(e.get("target") or "")
            rel = str(e.get("relation") or "")
            if s and t and rel:
                relation_triples.setdefault((s, t, rel), set()).add(p)

    _GRAPH_ENDPOINT_INDEX = (endpoint_to_graphs, relation_triples)
    return _GRAPH_ENDPOINT_INDEX


def _relation_from_case_id(rec: dict):
    cid = norm(rec.get("case_id"))
    if "__" not in cid:
        return ""
    suffix = cid.split("__", 1)[1]
    return suffix.split(":", 1)[0] if ":" in suffix else ""


def _graph_path_by_endpoint_scan(rec: dict):
    endpoints = _spatial_candidate_endpoints(rec)
    if len(endpoints) < 2:
        return None

    a, b = endpoints[:2]
    rel = _relation_from_case_id(rec)
    endpoint_to_graphs, relation_triples = _build_graph_endpoint_index()

    # Best case: exact directed relation edge in one graph.
    exact = relation_triples.get((a, b, rel), set())
    if len(exact) == 1:
        return next(iter(exact))
    if len(exact) > 1:
        # Stable deterministic choice; the endpoint IDs are state-specific in
        # Stage-1, so multiple matches should be rare.
        return sorted(exact)[0]

    # Fallback: both endpoint IDs occur in same graph.
    ga = endpoint_to_graphs.get(a, set())
    gb = endpoint_to_graphs.get(b, set())
    common = ga & gb
    if len(common) == 1:
        return next(iter(common))
    if len(common) > 1:
        return sorted(common)[0]

    return None

def _raw_record(c: dict) -> dict:
    return c.get("raw_record") if isinstance(c.get("raw_record"), dict) else {}

def _graph_path(rec: dict) -> Path | None:
    c = source_candidate(rec)
    raw = _raw_record(c)

    for obj in (rec, c, raw):
        for key in ("graph_path", "graph_source_path"):
            v = obj.get(key)
            if isinstance(v, str):
                p = Path(v).expanduser()
                if p.exists():
                    return p

    gid = raw.get("graph_id") or c.get("graph_id") or rec.get("graph_id")
    if isinstance(gid, str) and gid.startswith("graph:"):
        tok = gid.split(":", 1)[1]
        p = GRAPH_DIR / f"{tok}.json"
        if p.exists():
            return p

    # Some V4 spatial candidates lost graph metadata during reconciliation.
    # Recover deterministically by matching the exact endpoint pair/relation
    # against Stage-1 graph files.
    return _graph_path_by_endpoint_scan(rec)

def _load_graph(rec: dict):
    p = _graph_path(rec)
    if p is None:
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None

def _graph_nodes(graph):
    x = graph.get("nodes", [])
    if isinstance(x, dict):
        return list(x.values())
    return x if isinstance(x, list) else []

def _graph_edges(graph):
    x = graph.get("edges", [])
    if isinstance(x, dict):
        return list(x.values())
    return x if isinstance(x, list) else []

def _graph_node_map(graph):
    return {
        str(n.get("id") or n.get("node_id")): n
        for n in _graph_nodes(graph)
        if n.get("id") or n.get("node_id")
    }

def _spatial_candidate_endpoints(rec: dict):
    c = source_candidate(rec)
    raw = _raw_record(c)

    id_sources = []
    for obj in (raw, c, rec):
        ids = obj.get("candidate_ids")
        if isinstance(ids, dict):
            id_sources.append(ids)

    a = b = None
    for ids in id_sources:
        a = a or ids.get("source_node_id") or ids.get("entity_a") or ids.get("endpoint_a")
        b = b or ids.get("target_node_id") or ids.get("entity_b") or ids.get("endpoint_b")

    # Fallback from case id:
    # QF_SPATIAL_RELATION__ahead_of:agent:<tok>:agent:<tok>
    cid = norm(rec.get("case_id"))
    if (not a or not b) and "__" in cid:
        suffix = cid.split("__", 1)[1]
        parts = suffix.split(":")
        if len(parts) >= 5:
            a = a or f"{parts[1]}:{parts[2]}"
            b = b or f"{parts[3]}:{parts[4]}"

    return [x for x in (a, b) if isinstance(x, str) and x]

def _frame_nodes(graph):
    return {
        str(n.get("id")): n
        for n in _graph_nodes(graph)
        if n.get("node_type") == "CameraFrame"
    }

def _candidate_state_nodes(graph, node_id: str):
    """
    Resolve a query-level entity endpoint to state-like nodes that may carry
    observed_in edges.

    Supported patterns include:
      entity/agent -> AgentState via has_agent_state
      AgentState -> entity/agent via state_of
      generic provenance/instance links in either direction

    The original node is always included because some graph versions attach
    observed_in directly to the entity.
    """
    edges = _graph_edges(graph)
    nodes = _graph_node_map(graph)

    candidates = {node_id}
    forward_rels = {
        "has_agent_state",
        "has_state",
        "contains_state",
        "instance_of",
    }
    reverse_rels = {
        "state_of",
        "agent_state_of",
        "belongs_to",
        "instance_of",
    }

    for e in edges:
        s = str(e.get("source"))
        t = str(e.get("target"))
        rel = str(e.get("relation") or "")

        if s == node_id and rel in forward_rels:
            candidates.add(t)
        if t == node_id and rel in reverse_rels:
            candidates.add(s)

    # Fallback: if IDs are tokenized differently, match nodes carrying the same
    # underlying token/instance token as the query endpoint.
    raw_token = node_id.split(":", 1)[1] if ":" in node_id else node_id
    for nid, n in nodes.items():
        vals = {
            str(n.get("token") or ""),
            str(n.get("instance_token") or ""),
            str(n.get("agent_token") or ""),
            str(n.get("track_token") or ""),
            str(n.get("id") or ""),
        }
        if raw_token and any(raw_token == v or v.endswith(raw_token) for v in vals if v):
            candidates.add(nid)

    return list(candidates)


def _observations_for_node(graph, node_id: str):
    """
    Recover all image observations for a query endpoint, whether observations
    are attached directly to the entity or to a corresponding AgentState.
    """
    frames = _frame_nodes(graph)
    edges = _graph_edges(graph)
    out = []

    for resolved_id in _candidate_state_nodes(graph, node_id):
        for e in edges:
            if str(e.get("source")) != str(resolved_id):
                continue
            if e.get("relation") not in {"observed_in", "partially_observed_in"}:
                continue

            fr = frames.get(str(e.get("target")))
            if not fr:
                continue

            bbox = e.get("bbox_2d")
            if not (isinstance(bbox, list) and len(bbox) == 4):
                continue

            ph = e.get("pixel_height")
            out.append({
                "query_node_id": node_id,
                "resolved_observation_node_id": resolved_id,
                "filename": fr.get("filename"),
                "camera": fr.get("camera"),
                "bbox": bbox,
                "frame_width": fr.get("width", 1600),
                "frame_height": fr.get("height", 900),
                "pixel_height": float(ph) if isinstance(ph, (int, float)) else 0.0,
                "clean": e.get("relation") == "observed_in",
            })

    # De-duplicate identical frame/bbox observations.
    uniq = {}
    for o in out:
        k = (
            o.get("filename"),
            o.get("camera"),
            tuple(o.get("bbox") or []),
        )
        prev = uniq.get(k)
        if prev is None or o.get("pixel_height", 0) > prev.get("pixel_height", 0):
            uniq[k] = o

    return list(uniq.values())

def _node_category(graph, node_id: str):
    if node_id.startswith("ego:"):
        return "ego vehicle"
    node = _graph_node_map(graph).get(node_id, {})
    return (
        node.get("category_name")
        or node.get("category")
        or node.get("entity_category")
        or node.get("node_type")
        or "road user"
    )


def _det_same_category_count(rec: dict, targets: list[dict]) -> int:
    graph = _load_graph(rec)
    if not graph:
        return 1
    visual = [t for t in targets if t.get("bbox") is not None]
    if not visual:
        return 1
    filename = visual[0].get("filename")
    category = norm(visual[0].get("category")).lower()
    if not filename or not category:
        return 1

    frame_ids = {
        fid for fid, fr in _frame_nodes(graph).items()
        if fr.get("filename") == filename
    }
    node_map = _graph_node_map(graph)
    seen = set()

    for e in _graph_edges(graph):
        if e.get("relation") not in {"observed_in", "partially_observed_in"}:
            continue
        if str(e.get("target")) not in frame_ids:
            continue
        src = str(e.get("source"))
        n = node_map.get(src, {})
        cat = norm(n.get("category") or n.get("category_name")).lower()
        if cat == category:
            seen.add(src)

    return max(1, len(seen))

def _recover_spatial_targets_from_graph(rec: dict):
    graph = _load_graph(rec)
    if not graph:
        return [], "GRAPH_NOT_FOUND"

    endpoints = _spatial_candidate_endpoints(rec)
    if len(endpoints) < 2:
        return [], "ENDPOINTS_NOT_FOUND"

    a, b = endpoints[:2]
    visual = [x for x in (a, b) if not x.startswith("ego:")]

    obs = {x: _observations_for_node(graph, x) for x in visual}

    for ent in visual:
        if not obs.get(ent):
            return [], f"ENDPOINT_NOT_OBSERVED:{ent}"

    selected = {}

    if len(visual) == 2:
        by_file = {}
        for ent in visual:
            for o in obs.get(ent, []):
                by_file.setdefault(o["filename"], {})[ent] = o

        common = []
        for fn, d in by_file.items():
            if all(ent in d for ent in visual):
                score = sum(
                    (10000 if d[ent]["clean"] else 0) + d[ent]["pixel_height"]
                    for ent in visual
                )
                common.append((score, fn, d))

        if common:
            common.sort(reverse=True, key=lambda x: x[0])
            selected = common[0][2]
        else:
            # This is not an ROI parser failure. Both endpoints are observed, but
            # never jointly visible in one camera frame. Plain spatial-relation
            # grounding should not silently force this into a single-view case.
            return [], "NO_COMMON_CAMERA_VIEW"

    elif len(visual) == 1:
        ent = visual[0]
        choices = obs.get(ent, [])
        choices = sorted(
            choices,
            key=lambda o: ((10000 if o["clean"] else 0) + o["pixel_height"]),
            reverse=True,
        )
        selected = {ent: choices[0]}

    targets = []
    for role, endpoint in (("ENDPOINT_A", a), ("ENDPOINT_B", b)):
        if endpoint.startswith("ego:"):
            targets.append({
                "role": role,
                "category": "ego vehicle",
                "filename": next(iter(selected.values()))["filename"] if selected else "",
                "camera": next(iter(selected.values()))["camera"] if selected else "",
                "bbox": None,
                "coarse_position": "ego viewpoint",
            })
            continue

        o = selected.get(endpoint)
        if not o:
            return [], f"SELECTED_OBSERVATION_MISSING:{endpoint}"

        targets.append({
            "role": role,
            "category": str(_node_category(graph, endpoint)),
            "filename": o["filename"],
            "camera": o["camera"],
            "bbox": o["bbox"],
            "coarse_position": position_phrase(
                o["bbox"], o["frame_width"], o["frame_height"]
            ),
        })

    return targets, ""


def extract_roi_targets(rec: dict):
    """
    Returns target descriptors for question generation without exposing the
    relation answer.

    Each item:
      role, category, filename, camera, bbox, coarse_position
    """
    c = source_candidate(rec)
    targets = []

    def add(role, obj, filename="", camera="", bbox=None, width=1600, height=900):
        category = infer_category(obj)
        if not category and isinstance(obj.get("label"), str):
            category = obj["label"]

        targets.append({
            "role": upper(role) or "TARGET",
            "category": category,
            "filename": filename,
            "camera": camera,
            "bbox": bbox,
            "coarse_position": position_phrase(bbox, width, height) if bbox else "",
        })

    # Current cross-view schema.
    evidence = c.get("evidence")
    if isinstance(evidence, list):
        for ev in evidence:
            if not isinstance(ev, dict):
                continue
            filename = ev.get("filename", "")
            camera = ev.get("camera", "")
            obs = ev.get("observations")
            if isinstance(obs, list):
                for o in obs:
                    if isinstance(o, dict):
                        add(
                            o.get("entity_role") or "TARGET",
                            o,
                            o.get("filename") or filename,
                            o.get("camera") or camera,
                            o.get("bbox_2d"),
                            o.get("frame_width", 1600),
                            o.get("frame_height", 900),
                        )

    # Temporal schema.
    frames = c.get("frames")
    if isinstance(frames, list):
        for fr in frames:
            if not isinstance(fr, dict):
                continue
            filename = fr.get("filename") or fr.get("source_filename") or ""
            camera = fr.get("camera", "")
            obs = fr.get("observations")
            if isinstance(obs, list):
                for o in obs:
                    if isinstance(o, dict):
                        add(
                            o.get("entity_role") or "TARGET",
                            o,
                            o.get("filename") or filename,
                            o.get("camera") or camera,
                            o.get("bbox_2d"),
                            o.get("frame_width", 1600),
                            o.get("frame_height", 900),
                        )

    # Static review schema.
    raw = c.get("raw_record")
    if isinstance(raw, dict):
        images = raw.get("images")
        if isinstance(images, list):
            for im in images:
                if not isinstance(im, dict):
                    continue
                filename = im.get("source_path") or im.get("source_filename") or ""
                camera = im.get("camera", "")
                entries = im.get("projection_entries")
                if isinstance(entries, list):
                    for e in entries:
                        if not isinstance(e, dict):
                            continue
                        role = upper(e.get("label"))
                        role = role.replace("ENTITY_A", "ENDPOINT_A").replace(
                            "ENTITY_B", "ENDPOINT_B"
                        )
                        add(
                            role or "TARGET",
                            e,
                            filename,
                            camera,
                            e.get("bbox"),
                            1600,
                            900,
                        )

    # Single L3-style target.
    if not targets and c.get("filename"):
        add(
            "TARGET",
            c,
            c.get("filename", ""),
            c.get("camera", ""),
            c.get("bbox_2d"),
            1600,
            900,
        )

    # Spatial V4 READY records often do not serialize projection_entries in the
    # candidate itself. Recover the two queried endpoints directly from the
    # Stage-1 graph and choose a common camera where possible.
    if not targets and rec.get("question_family") == "QF_SPATIAL_RELATION":
        recovered, spatial_recovery_reason = _recover_spatial_targets_from_graph(rec)
        targets.extend(recovered)
        if not recovered:
            rec["_spatial_roi_recovery_reason"] = spatial_recovery_reason

    # Deduplicate same role/object across temporal frames; keep best/biggest ROI
    # per role for appearance description.
    by_role = {}
    for t in targets:
        bbox = t.get("bbox")
        area = 0
        if isinstance(bbox, list) and len(bbox) == 4:
            area = max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])
        role = t["role"]
        if role not in by_role or area > by_role[role][0]:
            by_role[role] = (area, t)

    return [x[1] for x in by_role.values()]


def api_chat(endpoint, model, messages, max_tokens=600):
    url = endpoint.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=300) as resp:
        obj = json.loads(resp.read().decode("utf-8"))

    return obj["choices"][0]["message"]["content"]


def parse_json(text):
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass

    first = text.find("{")
    last = text.rfind("}")
    if first >= 0 and last > first:
        try:
            return json.loads(text[first:last+1])
        except Exception:
            pass

    return {}


def generator_messages(rec, targets, root, nuscenes_root):
    family = rec["question_family"]
    original = rec["question"]

    target_text = []
    content = []

    for i, t in enumerate(targets, 1):
        target_text.append(
            f"{t['role']}: category={t['category'] or 'unknown'}, "
            f"camera={t['camera'] or 'unknown'}, "
            f"coarse_position={t['coarse_position'] or 'unknown'}"
        )

        p = resolve_image(t["filename"], root, nuscenes_root)
        if p is not None:
            # Full context image.
            content.append({
                "type": "text",
                "text": f"Context image for {t['role']} ({t['camera']})",
            })
            content.append({
                "type": "image_url",
                "image_url": {"url": image_data_url(p)},
            })

            # ROI crop reveals WHICH object is being described to the construction
            # expert, but it will not be shown to the benchmarked model.
            if t.get("bbox"):
                content.append({
                    "type": "text",
                    "text": f"ROI crop for {t['role']}",
                })
                content.append({
                    "type": "image_url",
                    "image_url": {"url": image_data_url(p, t["bbox"])},
                })

    prompt = f"""
You are the DriveAnswer QUESTION-GENERATOR expert.

Question family: {family}

Legacy question:
{original}

Queried ROI metadata:
{chr(10).join(target_text)}

Rewrite the legacy question so a vision-language model can identify the exact
queried road user(s) from the raw image(s), WITHOUT being shown an overlay.

Requirements:
1. Preserve the original question family and semantic task.
2. Replace vague phrases such as "referenced road user" or "highlighted object"
   with a concise visual referring expression.
3. Use only visually evident attributes: object class, clothing/body appearance,
   vehicle color/type, coarse image position, camera/view, temporal frame, or a
   visually defensible ordinal among same-category objects.
4. Explicitly inspect the FULL context image for same-category distractors before
   writing the referent. Do not assume the ROI crop is unique.
5. If several visually similar objects are present, use a stable qualifier such
   as "leftmost", "rightmost", "closest to the center", or "third from the left"
   ONLY when that ordering is visually obvious in the relevant frame.
6. DO NOT reveal or strongly imply the answer relation, motion state, recovery
   result, or sufficiency label.
6a. If one endpoint is the ego vehicle, refer to it simply as "the ego vehicle".
    The ego is the camera/observer viewpoint and does NOT need to be visibly
    depicted in the image. Do not invent a bounding-box description for ego.
7. Do not mention hidden IDs, track tokens, graph nodes, bounding boxes, or ROI.
8. If two objects are queried, give each a distinct referring expression.
9. Prefer natural wording over long attribute lists.
10. If the target is tiny, heavily occluded, or remains indistinguishable from
    nearby same-category objects even after a defensible spatial/ordinal qualifier,
    set status to NEEDS_HUMAN_REVIEW instead of guessing.
11. Bicycle racks, cones, barriers, parked objects, and other static scene objects
    are allowed targets. Do NOT reject them merely because they are static.
12. For repeated-object categories such as traffic cones, barriers, bicycle racks,
    bollards, parked vehicles, or similar repeated scene elements: if more than
    one same-category instance is visible, the referring expression MUST contain
    a distinctive qualifier that uniquely identifies the intended instance
    (for example: leftmost/rightmost, second/third from the left, closest to the
    center, nearest to the curb, or another stable visible cue). A generic phrase
    such as "the orange traffic cone near the center" is NOT sufficient when
    multiple similar cones are visible.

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
                "for a visual-driving benchmark."
            ),
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt}] + content,
        },
    ]


def verifier_messages(rec, targets, generated, root, nuscenes_root):
    content = []

    # Verifier sees full image + target crops only to check whether the generated
    # descriptions are visually defensible and unique.
    for t in targets:
        p = resolve_image(t["filename"], root, nuscenes_root)
        if p is None:
            continue

        content.append({
            "type": "text",
            "text": f"Context for {t['role']} ({t['camera']})",
        })
        content.append({
            "type": "image_url",
            "image_url": {"url": image_data_url(p)},
        })

        if t.get("bbox"):
            content.append({
                "type": "text",
                "text": f"Gold construction ROI crop for {t['role']}",
            })
            content.append({
                "type": "image_url",
                "image_url": {"url": image_data_url(p, t["bbox"])},
            })

    prompt = f"""
You are the DriveAnswer QUESTION VERIFIER.

HARD RULE: if one endpoint is the ego vehicle, the ego is the camera/observer
viewpoint. Do NOT reject merely because the ego itself is not visible.

HARD RULE: when multiple same-category pedestrians/vehicles are present, coarse
position alone (e.g. "middle left", "middle right", "middle center") is not enough
for a unique referent. Require another distinctive visible cue or a stable ordinal.

Family:
{rec['question_family']}

Original question:
{rec['question']}

Proposed refined question:
{generated.get('refined_question','')}

Proposed referents:
{json.dumps(generated.get('referents', []), ensure_ascii=False)}

Verify ALL of the following:
- UNIQUE: each referring expression identifies the intended ROI rather than
  several same-looking nearby objects.
- DISTRACTOR_AWARE: inspect the full context image and determine whether visually
  similar same-category distractors exist.
- ORDINAL_VALID: if the wording uses "leftmost", "rightmost", "second", "third",
  etc., confirm that the ordering is obvious and stable in the relevant frame.
- VISUAL: every attribute used is actually visible.
- SIZE/OCCLUSION: the target is large and visible enough to be reasonably
  identifiable; tiny/far/heavily occluded repeated objects should not be accepted.
- NON_LEAKING: wording does not reveal the answer relation/motion/recovery/
  sufficiency outcome.
- FAMILY_PRESERVING: the same benchmark task is still being asked.
- CLEAR: natural and grammatically understandable.

Important:
- Static targets such as bicycle racks, cones, barriers, and parked objects are
  allowed. Do not reject them merely for being static.
- For repeated-object categories (traffic cones, barriers, bicycle racks,
  bollards, parked vehicles, etc.), if same_category_count_estimate > 1, the
  referring expression MUST include a distinctive qualifier that uniquely
  selects the intended instance.
- A generic phrase such as "the orange traffic cone near the center" must NOT
  be accepted when multiple visually similar cones are present.
- If multiple same-category objects exist and the current referent is ambiguous,
  use REVISE with a unique spatial/ordinal expression when possible.
- If no defensible unique expression exists, use REJECT.

Return JSON only:
{{
  "decision": "ACCEPT|REVISE|REJECT",
  "unique": true,
  "distractor_aware": true,
  "ordinal_valid": true,
  "visual": true,
  "size_occlusion_ok": true,
  "non_leaking": true,
  "family_preserving": true,
  "clear": true,
  "same_category_count_estimate": 1,
  "suggested_question": "...",
  "reason": "..."
}}
""".strip()

    return [
        {
            "role": "system",
            "content": (
                "You verify grounded benchmark questions conservatively. "
                "Count/inspect same-category distractors in the full scene, "
                "accept static objects when uniquely identifiable, and reject "
                "or revise ambiguous referring expressions."
            ),
        },
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt}] + content,
        },
    ]


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--root",
        type=Path,
        default=Path.home()
        / "Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    ap.add_argument(
        "--nuscenes-root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes",
    )
    ap.add_argument(
        "--input",
        type=Path,
        default=None,
    )
    ap.add_argument(
        "--endpoint",
        default="http://127.0.0.1:8000/v1",
    )
    ap.add_argument(
        "--generator-model",
        default="Qwen/Qwen3-VL-4B-Instruct",
    )
    ap.add_argument(
        "--verifier-model",
        default="Qwen/Qwen3-VL-4B-Instruct",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--family", default="")
    ap.add_argument("--all-ready", action="store_true")

    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    nuscenes_root = args.nuscenes_root.expanduser().resolve()

    input_path = (
        args.input.expanduser().resolve()
        if args.input
        else root
        / "driveanswer_mini_reconciled_v4"
        / "mini_benchmark_ready.jsonl"
    )

    rows = read_jsonl(input_path)

    if not args.all_ready:
        rows = [r for r in rows if needs_refinement(r.get("question", ""))]

    if args.family:
        rows = [
            r for r in rows
            if r.get("question_family") == args.family
        ]

    if args.limit:
        rows = rows[:args.limit]

    output_dir = root / "driveanswer_question_refinement_v46j"
    output_dir.mkdir(parents=True, exist_ok=True)

    refined = []
    accepted = []
    review = []

    for i, rec in enumerate(rows, 1):
        targets = extract_roi_targets(rec)
        rec['_det_same_category_count'] = _det_same_category_count(rec, targets) if targets else 1

        if not targets:
            item = {
                "case_id": rec["case_id"],
                "question_family": rec["question_family"],
                "original_question": rec["question"],
                "status": "NEEDS_HUMAN_REVIEW",
                "reason": rec.get("_spatial_roi_recovery_reason") or "NO_QUERY_ROI_RECOVERED",
                "source_record": rec,
            }
            refined.append(item)
            review.append(item)
            failure_reason = (
                rec.get("_spatial_roi_recovery_reason")
                or "NO_QUERY_ROI_RECOVERED"
            )
            print(
                f"{i}/{len(rows)} REVIEW {rec['case_id']} "
                f"{failure_reason}"
            )
            continue

        try:
            gen_raw = api_chat(
                args.endpoint,
                args.generator_model,
                generator_messages(
                    rec,
                    targets,
                    root,
                    nuscenes_root,
                ),
            )
            gen = parse_json(gen_raw)

            if (
                upper(gen.get("status")) != "ACCEPT"
                or not norm(gen.get("refined_question"))
            ):
                item = {
                    "case_id": rec["case_id"],
                    "question_family": rec["question_family"],
                    "original_question": rec["question"],
                    "status": "NEEDS_HUMAN_REVIEW",
                    "reason": "GENERATOR_UNCERTAIN",
                    "generator": gen,
                    "generator_raw": gen_raw,
                    "targets": targets,
                    "source_record": rec,
                }
                refined.append(item)
                review.append(item)
                print(
                    f"{i}/{len(rows)} REVIEW {rec['case_id']} "
                    "GENERATOR_UNCERTAIN"
                )
                continue

            verify_raw = api_chat(
                args.endpoint,
                args.verifier_model,
                verifier_messages(
                    rec,
                    targets,
                    gen,
                    root,
                    nuscenes_root,
                ),
            )
            ver = parse_json(verify_raw)

            checks = [
                bool(ver.get("unique")),
                bool(ver.get("distractor_aware")),
                bool(ver.get("ordinal_valid")),
                bool(ver.get("visual")),
                bool(ver.get("size_occlusion_ok")),
                bool(ver.get("non_leaking")),
                bool(ver.get("family_preserving")),
                bool(ver.get("clear")),
            ]

            decision = upper(ver.get("decision"))
            if any(str(x).startswith("ego:") for x in _spatial_candidate_endpoints(rec)):
                reason_low = norm(ver.get("reason")).lower()
                if "ego vehicle is not visible" in reason_low or "ego is not visible" in reason_low:
                    ver["ego_visibility_objection_ignored"] = True

            repeated_count = rec.get('_det_same_category_count', ver.get("same_category_count_estimate", 1))
            try:
                repeated_count = int(repeated_count)
            except Exception:
                repeated_count = 1

            proposed_q = norm(
                ver.get("suggested_question")
                if norm(ver.get("suggested_question"))
                else gen.get("refined_question")
            )

            qualifier_patterns = [
                # Stable ordinal / spatial qualifiers.
                r"\bleftmost\b", r"\brightmost\b",
                r"\bfirst\b", r"\bsecond\b", r"\bthird\b",
                r"\bfourth\b", r"\bfifth\b",
                r"\bfrom the left\b", r"\bfrom the right\b",
                r"\bclosest to\b", r"\bnearest to\b",
                r"\bfarthest from\b", r"\bnext to\b",
                r"\bby the curb\b", r"\bnear the curb\b",
                r"\bon the far left\b", r"\bon the far right\b",

                # Visible appearance qualifiers. These are legitimate grounding
                # cues and should count just as much as an ordinal.
                r"\bwearing\b", r"\bshirt\b", r"\bjacket\b",
                r"\bshorts\b", r"\bskirt\b", r"\bbackpack\b",
                r"\bumbrella\b", r"\bhat\b", r"\bstriped\b",
                r"\bwooden cargo bed\b", r"\bcorrugated\b",
                r"\bmini cooper\b",

                # Color + object class. Color alone is not enough, but
                # "silver car", "white sedan", etc. is a useful unique cue.
                r"\b(?:white|black|silver|blue|red|green|brown|orange|yellow)\s+"
                r"(?:car|sedan|suv|truck|van|bus|vehicle|barrier|cone)\b",
            ]
            has_distinctive_qualifier = any(
                re.search(p, proposed_q.lower())
                for p in qualifier_patterns
            )

            repeated_object_guard_ok = (
                repeated_count <= 1 or has_distinctive_qualifier
            )

            if decision == "ACCEPT" and all(checks) and repeated_object_guard_ok:
                final_q = proposed_q
                status = "ACCEPTED"
            elif (
                decision == "REVISE"
                and all(checks)
                and norm(ver.get("suggested_question"))
                and repeated_object_guard_ok
            ):
                final_q = norm(ver["suggested_question"])
                status = "ACCEPTED_AFTER_VERIFIER_REVISION"
            else:
                final_q = ""
                status = "NEEDS_HUMAN_REVIEW"

            if not repeated_object_guard_ok:
                ver["repeated_object_guard"] = "FAILED"
                ver["reason"] = (
                    norm(ver.get("reason"))
                    + " Deterministic guard: multiple same-category objects were "
                      "estimated, but the proposed referring expression lacks a "
                      "distinctive visual, spatial, or ordinal qualifier."
                ).strip()
            else:
                ver["repeated_object_guard"] = "PASSED"

            item = {
                "case_id": rec["case_id"],
                "question_family": rec["question_family"],
                "original_question": rec["question"],
                "refined_question": final_q,
                "status": status,
                "referents": gen.get("referents", []),
                "generator": gen,
                "verifier": ver,
                "targets": targets,
                "provenance": {
                    "generator_model": args.generator_model,
                    "verifier_model": args.verifier_model,
                    "answer_exposed_to_generator": False,
                    "answer_exposed_to_verifier": False,
                    "roi_exposed_only_to_construction_experts": True,
                },
                "source_record": rec,
            }

            refined.append(item)

            if status.startswith("ACCEPTED"):
                accepted.append(item)
                print(
                    f"{i}/{len(rows)} ACCEPT {rec['case_id']}\n"
                    f"  {final_q}"
                )
            else:
                review.append(item)
                print(
                    f"{i}/{len(rows)} REVIEW {rec['case_id']} "
                    f"{ver.get('reason','')}"
                )

        except Exception as exc:
            item = {
                "case_id": rec["case_id"],
                "question_family": rec["question_family"],
                "original_question": rec["question"],
                "status": "NEEDS_HUMAN_REVIEW",
                "reason": f"EXPERT_ERROR: {exc!r}",
                "targets": targets,
                "source_record": rec,
            }
            refined.append(item)
            review.append(item)
            print(
                f"{i}/{len(rows)} ERROR {rec['case_id']} {exc}"
            )

    write_jsonl(
        output_dir / "refined_questions.jsonl",
        refined,
    )
    write_jsonl(
        output_dir / "accepted_refined_questions.jsonl",
        accepted,
    )
    write_jsonl(
        output_dir / "needs_human_question_review.jsonl",
        review,
    )

    summary = {
        "input_ready_records": len(read_jsonl(input_path)),
        "records_targeted_for_refinement": len(rows),
        "accepted": len(accepted),
        "needs_human_review": len(review),
        "status_counts": dict(Counter(x["status"] for x in refined)),
        "family_counts": dict(
            Counter(x["question_family"] for x in refined)
        ),
        "policy": {
            "generic_questions_only_by_default": True,
            "question_generator_receives_gold_answer": False,
            "verifier_receives_gold_answer": False,
            "construction_experts_receive_roi": True,
            "benchmarked_model_receives_roi_overlay": False,
        },
        "construction_models": {
            "generator": args.generator_model,
            "verifier": args.verifier_model,
        },
    }

    (output_dir / "refinement_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n=== QUESTION REFINEMENT SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\nWrote:", output_dir)


if __name__ == "__main__":
    main()
