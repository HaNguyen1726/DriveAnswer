#!/usr/bin/env python3
"""
46f_probe_spatial_graph_schema.py

Diagnostic probe for QF_SPATIAL_RELATION ROI recovery.

This script DOES NOT modify benchmark records.
It inspects failing spatial cases and prints exactly how the query endpoints
appear in the Stage-1 graph:
  - candidate_ids / case-id endpoints
  - graph path
  - exact/fuzzy matching nodes
  - node attributes
  - incident edges
  - state/provenance neighbors
  - observed_in / partially_observed_in edges
  - candidate CameraFrame endpoints

Default cases are several failures from the 46e smoke test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_CASES = [
    "QF_SPATIAL_RELATION__ahead_of:agent:31a84c9c6a834702a6233a57acd781fc:agent:839facedbfd945b4ab6d2d0e0863d06b",
    "QF_SPATIAL_RELATION__ahead_of:agent:33858de4c2c74c35bf03f94e025d13fa:agent:12852b178b514bef87e3dbdce643d9a4",
    "QF_SPATIAL_RELATION__ahead_of:agent:83656d0925874b418bfd079d6ba2f29e:agent:3498848e9bec4b64a15358d9ce5ba4d9",
    "QF_SPATIAL_RELATION__behind:agent:661e97109b8a4b2d8dfe9cd50085f573:agent:3147c46b179d4817b2b669943e97fa7f",
]


def read_jsonl(path: Path):
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def nodes_list(graph):
    x = graph.get("nodes", [])
    return list(x.values()) if isinstance(x, dict) else x


def edges_list(graph):
    x = graph.get("edges", [])
    return list(x.values()) if isinstance(x, dict) else x


def node_id(n):
    return str(n.get("id") or n.get("node_id") or "")


def source_candidate(rec):
    src = rec.get("source_record")
    if isinstance(src, dict):
        if isinstance(src.get("candidate"), dict):
            return src["candidate"]
        return src
    return rec


def candidate_raw(c):
    x = c.get("raw_record")
    return x if isinstance(x, dict) else {}


def endpoints_from_case(case_id):
    if "__" not in case_id:
        return []
    suffix = case_id.split("__", 1)[1]
    parts = suffix.split(":")
    if len(parts) < 5:
        return []
    return [
        f"{parts[1]}:{parts[2]}",
        f"{parts[3]}:{parts[4]}",
    ]


def collect_candidate_ids(rec):
    c = source_candidate(rec)
    raw = candidate_raw(c)
    vals = {}
    for label, obj in (("record", rec), ("candidate", c), ("raw", raw)):
        x = obj.get("candidate_ids")
        if isinstance(x, dict):
            vals[label] = x
    return vals


def infer_graph_path(rec, graph_dir):
    c = source_candidate(rec)
    raw = candidate_raw(c)
    for obj in (rec, c, raw):
        for k in ("graph_path", "graph_source_path"):
            v = obj.get(k)
            if isinstance(v, str):
                p = Path(v).expanduser()
                if p.exists():
                    return p

    gid = raw.get("graph_id") or c.get("graph_id") or rec.get("graph_id")
    if isinstance(gid, str) and gid.startswith("graph:"):
        tok = gid.split(":", 1)[1]
        p = graph_dir / f"{tok}.json"
        if p.exists():
            return p

    # Try common sample-token fields.
    for obj in (raw, c, rec):
        for k in ("sample_token", "anchor_sample_token", "source_sample_token"):
            tok = obj.get(k)
            if isinstance(tok, str):
                p = graph_dir / f"{tok}.json"
                if p.exists():
                    return p
    return None


def token_of(endpoint):
    return endpoint.split(":", 1)[1] if ":" in endpoint else endpoint


def matching_nodes(graph, endpoint):
    tok = token_of(endpoint)
    hits = []
    for n in nodes_list(graph):
        nid = node_id(n)
        values = [
            nid,
            str(n.get("token") or ""),
            str(n.get("instance_token") or ""),
            str(n.get("agent_token") or ""),
            str(n.get("track_token") or ""),
            str(n.get("sample_annotation_token") or ""),
        ]
        score = 0
        if nid == endpoint:
            score = 100
        elif tok and any(v == tok for v in values):
            score = 90
        elif tok and any(tok in v for v in values if v):
            score = 70
        elif tok and tok[:12] and any(tok[:12] in v for v in values if v):
            score = 50
        if score:
            hits.append((score, n))
    hits.sort(key=lambda z: (-z[0], node_id(z[1])))
    return hits[:20]


def incident_edges(graph, ids):
    ids = set(ids)
    out = []
    for e in edges_list(graph):
        s, t = str(e.get("source")), str(e.get("target"))
        if s in ids or t in ids:
            out.append(e)
    return out


def compact_node(n):
    keys = [
        "id", "node_id", "node_type", "category", "category_name",
        "token", "instance_token", "agent_token", "track_token",
        "sample_token", "sample_annotation_token",
    ]
    return {k: n.get(k) for k in keys if n.get(k) is not None}


def compact_edge(e):
    keys = [
        "source", "target", "relation", "bbox_2d", "pixel_height",
        "camera", "visibility", "sample_token",
    ]
    return {k: e.get(k) for k in keys if e.get(k) is not None}


def inspect_case(rec, graph_dir):
    cid = rec["case_id"]
    result = {
        "case_id": cid,
        "case_id_endpoints": endpoints_from_case(cid),
        "candidate_ids": collect_candidate_ids(rec),
    }

    gp = infer_graph_path(rec, graph_dir)
    result["graph_path"] = str(gp) if gp else None
    if not gp:
        result["diagnosis"] = "GRAPH_PATH_NOT_FOUND"
        return result

    graph = json.loads(gp.read_text(encoding="utf-8"))
    result["graph_node_count"] = len(nodes_list(graph))
    result["graph_edge_count"] = len(edges_list(graph))

    endpoint_reports = []
    for endpoint in result["case_id_endpoints"]:
        hits = matching_nodes(graph, endpoint)
        hit_ids = [node_id(n) for _, n in hits]
        inc = incident_edges(graph, hit_ids)

        # One-hop neighbor IDs, then inspect observations from neighbors too.
        neighbor_ids = set()
        for e in inc:
            neighbor_ids.add(str(e.get("source")))
            neighbor_ids.add(str(e.get("target")))

        second_inc = incident_edges(graph, neighbor_ids)

        obs = [
            compact_edge(e)
            for e in second_inc
            if e.get("relation") in {"observed_in", "partially_observed_in"}
        ]

        relation_counts = {}
        for e in inc:
            rel = str(e.get("relation") or "")
            relation_counts[rel] = relation_counts.get(rel, 0) + 1

        endpoint_reports.append({
            "endpoint": endpoint,
            "token": token_of(endpoint),
            "matching_nodes": [
                {"score": score, **compact_node(n)}
                for score, n in hits
            ],
            "incident_relation_counts": relation_counts,
            "incident_edges": [compact_edge(e) for e in inc[:50]],
            "one_hop_observation_edges": obs[:50],
        })

    result["endpoints"] = endpoint_reports

    if any(r["matching_nodes"] for r in endpoint_reports):
        if any(r["one_hop_observation_edges"] for r in endpoint_reports):
            result["diagnosis"] = "NODE_MATCH_FOUND_AND_OBSERVATIONS_EXIST"
        else:
            result["diagnosis"] = "NODE_MATCH_FOUND_BUT_NO_OBSERVATIONS_WITHIN_ONE_HOP"
    else:
        result["diagnosis"] = "ENDPOINT_TOKENS_DO_NOT_MATCH_GRAPH_NODES"

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    ap.add_argument(
        "--ready",
        type=Path,
        default=None,
    )
    ap.add_argument(
        "--graph-dir",
        type=Path,
        default=Path.home() / "Desktop/nuscenes/driveanswer_stage1_v2_world_truth_temporal/graphs",
    )
    ap.add_argument("--case-id", action="append", default=[])
    args = ap.parse_args()

    root = args.root.expanduser()
    ready = (
        args.ready.expanduser()
        if args.ready
        else root / "driveanswer_mini_reconciled_v4/mini_benchmark_ready.jsonl"
    )
    graph_dir = args.graph_dir.expanduser()

    rows = read_jsonl(ready)
    by_id = {r.get("case_id"): r for r in rows}

    case_ids = args.case_id or DEFAULT_CASES
    reports = []

    for cid in case_ids:
        rec = by_id.get(cid)
        if not rec:
            print(f"\n=== {cid} ===")
            print("CASE_NOT_FOUND_IN_READY")
            reports.append({"case_id": cid, "diagnosis": "CASE_NOT_FOUND_IN_READY"})
            continue

        rep = inspect_case(rec, graph_dir)
        reports.append(rep)

        print(f"\n=== {cid} ===")
        print("diagnosis:", rep.get("diagnosis"))
        print("graph:", rep.get("graph_path"))
        print("candidate_ids:", json.dumps(rep.get("candidate_ids"), indent=2))

        for er in rep.get("endpoints", []):
            print(f"\nENDPOINT {er['endpoint']}")
            print("matching nodes:")
            print(json.dumps(er["matching_nodes"], indent=2))
            print("incident relation counts:")
            print(json.dumps(er["incident_relation_counts"], indent=2))
            print("one-hop observation edges:")
            print(json.dumps(er["one_hop_observation_edges"], indent=2))

    out = root / "driveanswer_spatial_schema_probe_v46f.json"
    out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print("\nWrote:", out)


if __name__ == "__main__":
    main()
