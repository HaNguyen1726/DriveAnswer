#!/usr/bin/env python3
"""
44c2_benchmark_qwen_graph_recovery_fixed.py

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
    print(f"[44c2] Building graph/token index from {len(files)} graphs...")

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
        "[44c2] index ready:",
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

    print(
        "[44c2 preflight]",
        f"static={len(static)}",
        f"serialized={serialized}",
        f"index_recovered={indexed}",
        f"resolved_total={serialized + indexed}",
        f"unresolved={len(unresolved)}",
    )
    for cid in unresolved[:15]:
        print("[44c2 unresolved]", cid)


if __name__ == "__main__":
    preflight()

    # 44b is a wrapper around the real base module.
    # Its monkeypatches have already been installed into b.m at import time.
    # Run the actual base main(), not b.main().
    m.main()
