#!/usr/bin/env python3
"""
44c_benchmark_qwen_graph_index_recovery.py

DriveAnswer provisional benchmark runner.

Wraps 44b_benchmark_qwen_full_mini_cleanup.py and fixes the systematic
"missing images" failure for V4 static spatial/map cases whose reconciliation
lost graph_path / graph_id metadata.

Recovery policy:
1. Use the normal 44b serialized graph path / graph id when available.
2. Otherwise build a deterministic mini-scale Stage-1 index:
     (source endpoint, target endpoint, relation) -> graph path
     endpoint -> graph paths
3. Prefer an exact directed relation match.
4. Fall back to the unique graph containing all query endpoints.
5. If multiple graphs remain, choose a graph only when the exact endpoint set
   and relation distinguish it deterministically; otherwise return None rather
   than guessing.

No benchmark labels, world truth, support labels, sufficiency labels, or graph
metadata are exposed to the evaluated model. Graph recovery is used only to
reconstruct the model-visible image(s) and gold grounding provenance.

Requirements in the same project directory:
  44_benchmark_qwen_full_mini.py
  44b_benchmark_qwen_full_mini_cleanup.py

Smoke:
  python 44c_benchmark_qwen_graph_index_recovery.py \
    --endpoint http://127.0.0.1:8000/v1 \
    --model Qwen/Qwen3-VL-4B-Instruct \
    --conditions zero \
    --limit 20

Full:
  python 44c_benchmark_qwen_graph_index_recovery.py \
    --endpoint http://127.0.0.1:8000/v1 \
    --model Qwen/Qwen3-VL-4B-Instruct \
    --conditions both \
    --bootstrap 1000
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
B44_PATH = HERE / "44b_benchmark_qwen_full_mini_cleanup.py"

if not B44_PATH.exists():
    raise SystemExit(
        f"Missing {B44_PATH}\n"
        "Put 44c in the same directory as 44b and the base 44 runner."
    )

spec = importlib.util.spec_from_file_location("driveanswer44b", B44_PATH)
b = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(b)

GRAPH_DIR = b.GRAPH_DIR

_GRAPH_INDEX = None


def _nodes(graph: dict) -> list[dict]:
    x = graph.get("nodes", [])
    if isinstance(x, dict):
        return list(x.values())
    return x if isinstance(x, list) else []


def _edges(graph: dict) -> list[dict]:
    x = graph.get("edges", [])
    if isinstance(x, dict):
        return list(x.values())
    return x if isinstance(x, list) else []


def _relation_from_case_id(rec: dict) -> str:
    cid = str(rec.get("case_id") or "").strip()
    if "__" not in cid:
        return ""
    suffix = cid.split("__", 1)[1]
    return suffix.split(":", 1)[0] if ":" in suffix else suffix


def _build_graph_index():
    """
    Build once for nuScenes mini.

    Returns:
      endpoint_to_graphs: endpoint id -> set[Path]
      relation_triples:   (source, target, relation) -> set[Path]
      graph_node_sets:    Path -> frozenset[node ids]
    """
    global _GRAPH_INDEX
    if _GRAPH_INDEX is not None:
        return _GRAPH_INDEX

    endpoint_to_graphs = defaultdict(set)
    relation_triples = defaultdict(set)
    graph_node_sets = {}

    if not GRAPH_DIR.exists():
        _GRAPH_INDEX = (
            endpoint_to_graphs,
            relation_triples,
            graph_node_sets,
        )
        return _GRAPH_INDEX

    files = sorted(GRAPH_DIR.glob("*.json"))
    print(f"[44c] Building Stage-1 graph index from {len(files)} graph files...")

    loaded = 0
    for p in files:
        try:
            g = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue

        node_ids = set()
        for n in _nodes(g):
            nid = n.get("id") or n.get("node_id")
            if nid:
                node_ids.add(str(nid))

        graph_node_sets[p] = frozenset(node_ids)
        for nid in node_ids:
            endpoint_to_graphs[nid].add(p)

        for e in _edges(g):
            s = str(e.get("source") or "")
            t = str(e.get("target") or "")
            rel = str(e.get("relation") or "")
            if s and t and rel:
                relation_triples[(s, t, rel)].add(p)

        loaded += 1

    print(
        "[44c] Graph index ready:",
        f"{loaded} loaded;",
        f"{len(endpoint_to_graphs)} endpoint ids;",
        f"{len(relation_triples)} relation triples",
    )

    _GRAPH_INDEX = (
        endpoint_to_graphs,
        relation_triples,
        graph_node_sets,
    )
    return _GRAPH_INDEX


def _serialized_graph_path(rec: dict) -> Path | None:
    """
    Reproduce the safe serialized-path portion of 44b without calling its
    fallback, so 44c can distinguish serialized recovery from indexed recovery.
    """
    c = b._candidate(rec)
    raw = b._raw(c)

    for obj in (rec, c, raw):
        for key in ("graph_path", "graph_source_path"):
            value = obj.get(key)
            if isinstance(value, str):
                p = Path(value).expanduser()
                if p.exists():
                    return p

    gid = (
        raw.get("graph_id")
        or c.get("graph_id")
        or rec.get("graph_id")
    )
    if isinstance(gid, str) and gid.startswith("graph:"):
        token = gid.split(":", 1)[1]
        p = GRAPH_DIR / f"{token}.json"
        if p.exists():
            return p

    return None


def _indexed_graph_path(rec: dict) -> Path | None:
    endpoints = b._candidate_endpoints(rec)
    if not endpoints:
        return None

    relation = _relation_from_case_id(rec)
    endpoint_to_graphs, relation_triples, graph_node_sets = _build_graph_index()

    # Exact directed relation match is strongest and works for both spatial and
    # map-relation cases when both endpoint ids are serialized.
    if len(endpoints) >= 2 and relation:
        a, z = endpoints[0], endpoints[1]
        exact = relation_triples.get((a, z, relation), set())

        if len(exact) == 1:
            return next(iter(exact))

        # Some graph schemas may serialize a semantically equivalent edge in the
        # opposite direction. Do NOT use reverse direction for answer truth, but
        # it is safe as a graph-location fallback only when unique and both query
        # endpoints are present in that graph.
        if not exact:
            rev = relation_triples.get((z, a, relation), set())
            if len(rev) == 1:
                rp = next(iter(rev))
                if all(e in graph_node_sets.get(rp, set()) for e in endpoints):
                    return rp

    # Intersect graph membership for every endpoint. This is especially useful
    # when the candidate metadata retained IDs but lost graph_path/graph_id.
    graph_sets = [
        endpoint_to_graphs.get(e, set())
        for e in endpoints
        if e
    ]
    if not graph_sets or any(not s for s in graph_sets):
        return None

    common = set(graph_sets[0])
    for s in graph_sets[1:]:
        common &= set(s)

    if len(common) == 1:
        return next(iter(common))

    # If several graphs contain all endpoints, use the queried relation only to
    # disambiguate graph LOCATION, never to score or expose the answer.
    if len(common) > 1 and len(endpoints) >= 2 and relation:
        a, z = endpoints[0], endpoints[1]
        rel_matches = relation_triples.get((a, z, relation), set()) & common
        if len(rel_matches) == 1:
            return next(iter(rel_matches))

    # Ambiguous means unresolved. Never guess.
    return None


def _graph_path_44c(rec: dict) -> Path | None:
    p = _serialized_graph_path(rec)
    if p is not None:
        return p
    return _indexed_graph_path(rec)


def _load_graph_44c(rec: dict) -> dict | None:
    p = _graph_path_44c(rec)
    if p is None:
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


# Monkeypatch 44b. Its static image reconstruction, referent hints, and grounding
# gold functions resolve these globals at runtime, so all of them inherit the
# new deterministic graph recovery.
b._graph_path = _graph_path_44c
b._load_graph = _load_graph_44c


def _preflight_static_resolution():
    """
    Lightweight diagnostic on the benchmark READY pool, if the base module
    exposes its normal loader. Failure to preflight does not block execution.
    """
    try:
        root = Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion"
        ready_path = root / "driveanswer_mini_reconciled_v4" / "mini_benchmark_ready.jsonl"
        if not ready_path.exists():
            return

        rows = []
        with ready_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))

        static = [
            r for r in rows
            if r.get("question_family") in {
                "QF_SPATIAL_RELATION",
                "QF_MAP_RELATION",
            }
        ]

        resolved = 0
        indexed = 0
        unresolved = []

        for r in static:
            sp = _serialized_graph_path(r)
            if sp is not None:
                resolved += 1
                continue
            ip = _indexed_graph_path(r)
            if ip is not None:
                resolved += 1
                indexed += 1
            else:
                unresolved.append(r.get("case_id"))

        print(
            "[44c preflight]",
            f"static={len(static)}",
            f"graph_resolved={resolved}",
            f"index_recovered={indexed}",
            f"unresolved={len(unresolved)}",
        )
        if unresolved:
            for cid in unresolved[:10]:
                print("[44c preflight unresolved]", cid)
    except Exception as e:
        print("[44c preflight warning]", type(e).__name__, str(e))


if __name__ == "__main__":
    _preflight_static_resolution()

    if not hasattr(b, "main"):
        raise SystemExit(
            "44b does not expose main(); please send me the current 44b file."
        )

    b.main()
