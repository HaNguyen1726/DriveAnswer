#!/usr/bin/env python3

import json
from pathlib import Path


PROJECT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

DEV_DIR = PROJECT / "driveanswer_layer4_development_set"

GRAPH_DIR = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_stage1_v2_world_truth_temporal/graphs"
)

CASE_ID = "DEV_SPATIAL_RELATION_PRIMARY_01"


def load_jsonl(path):
    records = []

    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line:
                records.append(json.loads(line))

    return records


def walk(data, path="$"):
    if isinstance(data, dict):
        for key, value in data.items():
            current = f"{path}.{key}"

            lowered = key.lower()

            if any(
                term in lowered
                for term in [
                    "bbox",
                    "box",
                    "projection",
                    "camera",
                    "observ",
                    "pixel",
                    "image",
                    "track",
                    "entity",
                    "agent",
                    "endpoint",
                    "subject",
                    "object",
                    "source",
                    "target",
                ]
            ):
                preview = value

                if isinstance(value, (dict, list)):
                    preview = f"<{type(value).__name__}>"

                print(f"{current}: {preview}")

            walk(value, current)

    elif isinstance(data, list):
        for index, item in enumerate(data[:20]):
            walk(item, f"{path}[{index}]")


records = []

for filename in [
    "layer4_primary_10_annotations_final.jsonl",
    "layer4_backup_5_annotations_final.jsonl",
]:
    path = DEV_DIR / filename

    if path.exists():
        records.extend(load_jsonl(path))


case = next(
    (
        record
        for record in records
        if record.get("development_case_id") == CASE_ID
    ),
    None,
)

if case is None:
    raise RuntimeError(f"Case not found: {CASE_ID}")


print("=" * 80)
print("LAYER-4 CASE")
print("=" * 80)
print(json.dumps(case, indent=2))


graph_path = (
    case.get("scene_context", {}).get("graph_path")
    or case.get("graph_path")
)

if graph_path:
    graph_path = Path(graph_path)

    if not graph_path.is_absolute():
        graph_path = PROJECT / graph_path
else:
    graph_id = (
        case.get("scene_context", {}).get("graph_id")
        or case.get("graph_id")
    )

    if graph_id:
        graph_path = GRAPH_DIR / f"{graph_id}.json"
    else:
        graph_path = None


print()
print("=" * 80)
print("GRAPH PATH")
print("=" * 80)
print(graph_path)


if graph_path is None or not graph_path.exists():
    raise RuntimeError("Graph path could not be resolved.")


graph = json.loads(graph_path.read_text(encoding="utf-8"))


print()
print("=" * 80)
print("GRAPH TOP-LEVEL KEYS")
print("=" * 80)

if isinstance(graph, dict):
    for key, value in graph.items():
        if isinstance(value, list):
            print(f"{key}: list[{len(value)}]")
        elif isinstance(value, dict):
            print(f"{key}: dict[{len(value)}]")
        else:
            print(f"{key}: {type(value).__name__}")


print()
print("=" * 80)
print("RELEVANT GRAPH PATHS")
print("=" * 80)
walk(graph)


output = PROJECT / "projection_schema_diagnostic.txt"

with output.open("w", encoding="utf-8") as f:
    import contextlib

    with contextlib.redirect_stdout(f):
        print("=" * 80)
        print("LAYER-4 CASE")
        print("=" * 80)
        print(json.dumps(case, indent=2))

        print()
        print("=" * 80)
        print("GRAPH PATH")
        print("=" * 80)
        print(graph_path)

        print()
        print("=" * 80)
        print("GRAPH TOP-LEVEL KEYS")
        print("=" * 80)

        if isinstance(graph, dict):
            for key, value in graph.items():
                if isinstance(value, list):
                    print(f"{key}: list[{len(value)}]")
                elif isinstance(value, dict):
                    print(f"{key}: dict[{len(value)}]")
                else:
                    print(f"{key}: {type(value).__name__}")

        print()
        print("=" * 80)
        print("RELEVANT GRAPH PATHS")
        print("=" * 80)
        walk(graph)


print()
print(f"Saved diagnostic to:\n{output}")
