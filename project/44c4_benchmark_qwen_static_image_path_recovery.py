#!/usr/bin/env python3
"""
44c4_benchmark_qwen_static_image_path_recovery.py

Fixed provisional DriveAnswer benchmark wrapper.

Fixes two issues in 44c:
1. 44b is itself a wrapper and does not expose main(); the actual runner is
   44b.m.main().
2. V4 static MAP/SPATIAL records often need endpoint recovery from case_id and
   token aliases, not just exact graph node IDs.

No gold answer / graph / support metadata is exposed to the evaluated model.
Graph lookup is construction-side plumbing used only to recover model-visible
images and grounding provenance.
"""

from __future__ import annotations

import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
B44_PATH = HERE / "44b_benchmark_qwen_full_mini_cleanup.py"

if not B44_PATH.exists():
    raise SystemExit(f"Missing {B44_PATH}")

spec = importlib.util.spec_from_file_location("driveanswer44b", B44_PATH)
b = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(b)

m = b.m
GRAPH_DIR = b.GRAPH_DIR
_GRAPH_INDEX = None


def _nodes(g):
    x = g.get("nodes", [])
    return list(x.values()) if isinstance(x, dict) else (x if isinstance(x, list) else [])


def _edges(g):
    x = g.get("edges", [])
    return list(x.values()) if isinstance(x, dict) else (x if isinstance(x, list) else [])


def _case_relation(rec: dict) -> str:
    cid = str(rec.get("case_id") or "")
    if "__" not in cid:
        return ""
    return cid.split("__", 1)[1].split(":", 1)[0]


def _case_endpoints(rec: dict) -> list[str]:
    """
    Use 44b serialized candidate_ids first. Fall back to the canonical case_id.

    Examples:
      QF_SPATIAL_RELATION__ahead_of:agent:TOKA:agent:TOKB
      QF_MAP_RELATION__inside:agent:TOK:map:walkway:UUID
      QF_MAP_RELATION__assigned_to_lane:ego:TOK:map:lane:UUID
    """
    vals = b._candidate_endpoints(rec)
    if vals:
        return vals

    cid = str(rec.get("case_id") or "")
    if "__" not in cid:
        return []

    suffix = cid.split("__", 1)[1]
    if ":" not in suffix:
        return []

    # Strip relation.
    payload = suffix.split(":", 1)[1]
    parts = payload.split(":")

    fam = rec.get("question_family")

    if fam == "QF_SPATIAL_RELATION":
        # agent:TOK:agent:TOK or agent:TOK:ego:TOK
        if len(parts) >= 4:
            return [
                f"{parts[0]}:{parts[1]}",
                f"{parts[2]}:{parts[3]}",
            ]

    if fam == "QF_MAP_RELATION":
        # entity prefix/token followed by map:<layer>:<uuid...>
        if len(parts) >= 5:
            entity = f"{parts[0]}:{parts[1]}"
            try:
                mi = parts.index("map", 2)
            except ValueError:
                return [entity]
            map_id = ":".join(parts[mi:])
            return [entity, map_id]

    return []


def _aliases_for_node(n: dict) -> set[str]:
    aliases = set()
    nid = n.get("id") or n.get("node_id")
    if nid:
        aliases.add(str(nid))

    token_keys = (
        "token",
        "instance_token",
        "agent_token",
        "track_token",
        "sample_annotation_token",
        "sample_token",
    )
    for k in token_keys:
        v = n.get(k)
        if not v:
            continue
        v = str(v)
        aliases.add(v)

        ntype = str(n.get("node_type") or "")
        if ntype in {"AgentState", "AgentTrack"}:
            aliases.add(f"agent:{v}")
        if ntype in {"EgoState", "EgoVehicle"}:
            aliases.add(f"ego:{v}")

    return aliases


def _build_index():
    global _GRAPH_INDEX
    if _GRAPH_INDEX is not None:
        return _GRAPH_INDEX

    alias_to_graphs = defaultdict(set)
    exact_relation = defaultdict(set)
    graph_nodes = {}

    files = sorted(GRAPH_DIR.glob("*.json"))
    print(f"[44c4] Building graph/token index from {len(files)} graphs...")

    for p in files:
        try:
            g = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue

        aliases = set()
        for n in _nodes(g):
            aliases |= _aliases_for_node(n)

        graph_nodes[p] = aliases
        for a in aliases:
            alias_to_graphs[a].add(p)

        for e in _edges(g):
            s = str(e.get("source") or "")
            t = str(e.get("target") or "")
            r = str(e.get("relation") or "")
            if s and t and r:
                exact_relation[(s, t, r)].add(p)

    print(
        "[44c4] index ready:",
        f"aliases={len(alias_to_graphs)}",
        f"relation_triples={len(exact_relation)}",
    )
    _GRAPH_INDEX = alias_to_graphs, exact_relation, graph_nodes
    return _GRAPH_INDEX


def _serialized_path(rec: dict):
    c = b._candidate(rec)
    raw = b._raw(c)

    for obj in (rec, c, raw):
        for key in ("graph_path", "graph_source_path"):
            v = obj.get(key)
            if isinstance(v, str):
                p = Path(v).expanduser()
                if p.exists():
                    return p

    gid = raw.get("graph_id") or c.get("graph_id") or rec.get("graph_id")
    if isinstance(gid, str) and gid.startswith("graph:"):
        p = GRAPH_DIR / f"{gid.split(':',1)[1]}.json"
        if p.exists():
            return p
    return None


def _indexed_path(rec: dict):
    endpoints = _case_endpoints(rec)
    if not endpoints:
        return None

    alias_to_graphs, exact_relation, graph_nodes = _build_index()
    rel = _case_relation(rec)

    # If exact node IDs happen to be available, use exact queried edge first.
    if len(endpoints) >= 2 and rel:
        exact = exact_relation.get((endpoints[0], endpoints[1], rel), set())
        if exact:
            return sorted(exact)[0]

    sets = []
    for ep in endpoints:
        gs = set(alias_to_graphs.get(ep, set()))

        # Token fallback for prefixed query ids.
        if not gs and ":" in ep:
            raw_tok = ep.split(":", 1)[1]
            gs |= set(alias_to_graphs.get(raw_tok, set()))

        sets.append(gs)

    if not sets or any(not s for s in sets):
        return None

    common = set(sets[0])
    for s in sets[1:]:
        common &= s

    if common:
        # Same policy as the proven 46g/46j fallback: endpoint identifiers are
        # scene/state-specific enough in mini; choose stable path when multiple.
        return sorted(common)[0]

    return None


def _graph_path(rec: dict):
    return _serialized_path(rec) or _indexed_path(rec)


def _load_graph(rec: dict):
    p = _graph_path(rec)
    if p is None:
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _matching_graph_node_ids(graph: dict, query_id: str) -> list[str]:
    """
    Resolve a query endpoint such as agent:<token> to actual graph node IDs.

    V4 sometimes kept the persistent entity/instance identity while Stage-1
    observed_in edges are attached to AgentState IDs. We therefore match the
    query identity against provenance/token aliases on graph nodes.
    """
    q = str(query_id or "")
    if not q:
        return []

    raw = q.split(":", 1)[1] if ":" in q else q
    out = []

    for n in _nodes(graph):
        nid = n.get("id") or n.get("node_id")
        if not nid:
            continue
        nid = str(nid)

        aliases = {nid}
        for key in (
            "token",
            "instance_token",
            "agent_token",
            "track_token",
            "sample_annotation_token",
            "source_token",
        ):
            v = n.get(key)
            if v:
                aliases.add(str(v))

        # Prefix-compatible aliases.
        ntype = str(n.get("node_type") or "")
        for a in list(aliases):
            if ntype in {"AgentState", "AgentTrack", "Agent"}:
                aliases.add(f"agent:{a}")
            if ntype in {"EgoState", "EgoVehicle"}:
                aliases.add(f"ego:{a}")

        if q in aliases or raw in aliases:
            out.append(nid)

    # Exact node-id match first.
    out = sorted(set(out), key=lambda x: (x != q, x))
    return out


_base_observations_for = b._observations_for


def _observations_for_alias_aware(graph: dict, entity_id: str):
    # Normal exact-ID path.
    exact = _base_observations_for(graph, entity_id)
    if exact:
        return exact

    # Alias/state resolution path.
    out = []
    seen = set()
    for nid in _matching_graph_node_ids(graph, entity_id):
        for o in _base_observations_for(graph, nid):
            key = (
                o.get("frame_id"),
                o.get("filename"),
                tuple(o.get("bbox_2d") or []),
            )
            if key in seen:
                continue
            seen.add(key)
            oo = dict(o)
            oo["query_entity_id"] = entity_id
            oo["resolved_graph_node_id"] = nid
            out.append(oo)

    return out


_base_entity_descriptor = b._entity_descriptor


def _entity_descriptor_alias_aware(graph: dict, node_id: str):
    if str(node_id).startswith("ego:"):
        return "EGO_VEHICLE"

    # Preserve exact behavior when possible.
    nodes = b._node_map(graph)
    if node_id in nodes:
        return _base_entity_descriptor(graph, node_id)

    matches = _matching_graph_node_ids(graph, node_id)
    if matches:
        return _base_entity_descriptor(graph, matches[0])

    return _base_entity_descriptor(graph, node_id)


_base_resolve_image_path = m.resolve_image_path


def _resolve_image_path_robust(filename: str, root: Path, nuscenes_root: Path):
    """
    Resolve reconstructed Stage-1 CameraFrame filenames robustly.

    The graph may store:
      - samples/CAM_*/file.jpg
      - v1.0-mini/samples/CAM_*/file.jpg
      - an absolute path
      - only the image basename

    Do not use overlays/review assets.
    """
    if not filename:
        return None

    # Preserve the base evaluator behavior first.
    p = _base_resolve_image_path(filename, root, nuscenes_root)
    if p is not None:
        return p

    raw = Path(str(filename)).expanduser()
    basename = raw.name

    # Known nuScenes roots used in this project.
    roots = [
        nuscenes_root,
        nuscenes_root / "v1.0-mini",
        nuscenes_root.parent / "v1.0-mini",
        Path.home() / "Desktop/nuscenes/v1.0-mini",
    ]

    # If filename already contains samples/... or v1.0-mini/samples/...
    parts = raw.parts
    tail_from_samples = None
    if "samples" in parts:
        i = parts.index("samples")
        tail_from_samples = Path(*parts[i:])

    candidates = []
    for nr in roots:
        if tail_from_samples is not None:
            candidates.append(nr / tail_from_samples)

    # Derive camera from filename/path when possible. Filename is authoritative.
    cameras = [
        "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
        "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
    ]
    camera = next(
        (
            cam for cam in cameras
            if f"__{cam}__" in basename
            or f"/{cam}/" in str(filename)
        ),
        None,
    )
    if camera:
        for nr in roots:
            candidates.append(nr / "samples" / camera / basename)

    # Last deterministic fallback: basename search under standard camera dirs.
    # This is not semantic matching; nuScenes image basenames are unique.
    for nr in roots:
        samples = nr / "samples"
        if samples.exists():
            if camera:
                candidates.append(samples / camera / basename)
            else:
                for cam_dir in samples.glob("CAM_*"):
                    candidates.append(cam_dir / basename)

    seen = set()
    for c in candidates:
        key = str(c)
        if key in seen:
            continue
        seen.add(key)
        if c.exists():
            return c

    return None


# Base build_messages/make_image_content resolve this from the base module's
# globals at runtime, so patch the actual runner module.
m.resolve_image_path = _resolve_image_path_robust


# Patch 44b's own globals. Its static reconstruction, referent hints, and
# grounding-gold functions resolve these names dynamically.
b._observations_for = _observations_for_alias_aware
b._entity_descriptor = _entity_descriptor_alias_aware


# Patch 44b's own globals. Its static reconstruction and grounding helpers
# resolve these dynamically.
b._graph_path = _graph_path
b._load_graph = _load_graph


def preflight():
    root = Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion"
    ready_path = root / "driveanswer_mini_reconciled_v4" / "mini_benchmark_ready.jsonl"
    if not ready_path.exists():
        return

    rows = [
        json.loads(x)
        for x in ready_path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    static = [
        r for r in rows
        if r.get("question_family") in {"QF_SPATIAL_RELATION", "QF_MAP_RELATION"}
    ]

    serialized = indexed = 0
    unresolved = []
    for r in static:
        if _serialized_path(r):
            serialized += 1
        elif _indexed_path(r):
            indexed += 1
        else:
            unresolved.append(r.get("case_id"))

    image_records_recovered = 0
    filesystem_images_resolved = 0
    image_record_unresolved = []
    filesystem_unresolved = []

    project_root = root
    nus_root = Path.home() / "Desktop/nuscenes"

    for r in static:
        ims = b._static_graph_image_records(r)
        if not ims:
            image_record_unresolved.append(r.get("case_id"))
            continue

        image_records_recovered += 1

        paths = [
            _resolve_image_path_robust(im.get("filename"), project_root, nus_root)
            for im in ims
        ]
        if paths and all(p is not None for p in paths):
            filesystem_images_resolved += 1
        else:
            filesystem_unresolved.append({
                "case_id": r.get("case_id"),
                "filenames": [im.get("filename") for im in ims],
            })

    print(
        "[44c4 preflight]",
        f"static={len(static)}",
        f"serialized={serialized}",
        f"index_recovered={indexed}",
        f"graph_resolved={serialized + indexed}",
        f"graph_unresolved={len(unresolved)}",
        f"image_records_recovered={image_records_recovered}",
        f"filesystem_images_resolved={filesystem_images_resolved}",
        f"filesystem_images_unresolved={len(filesystem_unresolved)}",
    )
    for item in filesystem_unresolved[:10]:
        print("[44c4 filesystem unresolved]", item)


if __name__ == "__main__":
    preflight()

    # 44b is a wrapper around the real base module.
    # Its monkeypatches have already been installed into b.m at import time.
    # Run the actual base main(), not b.main().
    m.main()
