#!/usr/bin/env python3

import json
from pathlib import Path


PROJECT_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

DEVELOPMENT_DIR = (
    PROJECT_ROOT / "driveanswer_layer4_development_set"
)

GRAPH_DIR = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_stage1_v2_world_truth_temporal/graphs"
)

INPUT_FILES = [
    DEVELOPMENT_DIR
    / "layer4_primary_10_annotations_final.jsonl",
    DEVELOPMENT_DIR
    / "layer4_backup_5_annotations_final.jsonl",
]


def load_jsonl(path):
    records = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON on line {line_number} "
                    f"of {path}: {exc}"
                ) from exc

    return records


def resolve_graph_path(record):
    scene_context = record.get("scene_context", {}) or {}

    graph_path = scene_context.get("graph_path")

    if graph_path:
        graph_path = Path(graph_path).expanduser()

        if not graph_path.is_absolute():
            graph_path = PROJECT_ROOT / graph_path

        graph_path = graph_path.resolve()

        if graph_path.exists():
            return graph_path

    graph_id = (
        scene_context.get("graph_id")
        or record.get("source_candidate", {}).get("graph_id")
    )

    if graph_id:
        graph_id = str(graph_id).replace("graph:", "")
        candidate = GRAPH_DIR / f"{graph_id}.json"

        if candidate.exists():
            return candidate.resolve()

    return None


def graph_nodes_by_id(graph):
    output = {}

    for node in graph.get("nodes", []) or []:
        if not isinstance(node, dict):
            continue

        node_id = (
            node.get("id")
            or node.get("node_id")
            or node.get("entity_id")
        )

        if node_id:
            output[str(node_id)] = node

    return output


def node_display_name(node):
    if not node:
        return "NOT FOUND"

    return (
        node.get("name")
        or node.get("category")
        or node.get("semantic_type")
        or node.get("map_element_type")
        or node.get("node_type")
        or "UNNAMED NODE"
    )


def node_type(node):
    if not node:
        return "NOT FOUND"

    return (
        node.get("node_type")
        or node.get("type")
        or node.get("entity_role")
        or node.get("semantic_type")
        or "UNKNOWN"
    )


def map_element_kind(node, node_id):
    if node:
        for key in [
            "map_element_type",
            "semantic_type",
            "category",
            "layer_name",
            "subtype",
            "node_type",
        ]:
            value = node.get(key)

            if value:
                return str(value)

    node_id = str(node_id or "")

    if ":" in node_id:
        return node_id.split(":", 1)[0]

    return "UNKNOWN"


def collect_observations(record):
    material = record.get("manual_review_material", {}) or {}

    observations = []

    for item in material.get("observation_records", []) or []:
        if isinstance(item, dict):
            observations.append(item)

    temporal_trace = material.get("temporal_trace", {}) or {}

    for item in temporal_trace.get(
        "observation_records",
        [],
    ) or []:
        if isinstance(item, dict):
            observations.append(item)

    return observations


def observation_source_id(observation):
    return (
        observation.get("source")
        or observation.get("state_id")
        or observation.get("entity_id")
        or observation.get("agent_id")
    )


def observation_summary(observations, agent_id):
    matches = []

    for observation in observations:
        if str(observation_source_id(observation)) != str(agent_id):
            continue

        matches.append(
            {
                "camera": observation.get("camera"),
                "filename": observation.get("filename"),
                "bbox_2d": observation.get("bbox_2d"),
                "observability": observation.get("observability"),
                "support_mechanism": observation.get(
                    "support_mechanism"
                ),
            }
        )

    return matches


def main():
    records = []

    for path in INPUT_FILES:
        if not path.exists():
            raise FileNotFoundError(f"Missing input file:\n{path}")

        records.extend(load_jsonl(path))

    map_cases = [
        record
        for record in records
        if record.get("question_family") == "QF_MAP_RELATION"
    ]

    if not map_cases:
        raise RuntimeError("No QF_MAP_RELATION cases found.")

    report = []

    print()
    print("=" * 100)
    print("MAP-RELATION TARGET CHECK")
    print("=" * 100)

    for record in map_cases:
        case_id = record.get("development_case_id")

        source_candidate = record.get(
            "source_candidate",
            {},
        ) or {}

        candidate_ids = source_candidate.get(
            "candidate_ids",
            {},
        ) or {}

        world_truth = source_candidate.get(
            "world_truth_fact",
            {},
        ) or {}

        agent_id = (
            candidate_ids.get("source_node_id")
            or world_truth.get("source_node_id")
        )

        map_element_id = (
            candidate_ids.get("target_node_id")
            or world_truth.get("target_node_id")
        )

        relation = (
            world_truth.get("relation")
            or source_candidate.get("relation")
            or record.get("provisional_target_label")
        )

        graph_path = resolve_graph_path(record)

        graph = None
        nodes = {}

        if graph_path:
            graph = json.loads(
                graph_path.read_text(encoding="utf-8")
            )
            nodes = graph_nodes_by_id(graph)

        agent_node = nodes.get(str(agent_id))
        map_node = nodes.get(str(map_element_id))

        observations = collect_observations(record)
        agent_observations = observation_summary(
            observations,
            agent_id,
        )

        agent_id_status = (
            "PRESENT"
            if agent_id
            else "MISSING"
        )

        map_id_status = (
            "PRESENT"
            if map_element_id
            else "MISSING"
        )

        graph_status = (
            "FOUND"
            if graph_path
            else "MISSING"
        )

        agent_node_status = (
            "FOUND"
            if agent_node
            else "NOT FOUND"
        )

        map_node_status = (
            "FOUND"
            if map_node
            else "NOT FOUND"
        )

        observation_status = (
            "FOUND"
            if agent_observations
            else "NOT FOUND"
        )

        overall_status = "PASS"

        if (
            not agent_id
            or not map_element_id
            or not graph_path
            or not agent_node
            or not map_node
            or not agent_observations
        ):
            overall_status = "CHECK"

        result = {
            "case_id": case_id,
            "selection_role": (
                record.get("selection_role")
                or (
                    "BACKUP"
                    if "BACKUP" in str(case_id)
                    else "PRIMARY"
                )
            ),
            "relation": relation,
            "agent_id": agent_id,
            "agent_id_status": agent_id_status,
            "agent_node_status": agent_node_status,
            "agent_name": node_display_name(agent_node),
            "agent_node_type": node_type(agent_node),
            "agent_category": (
                agent_node.get("category")
                if agent_node
                else None
            ),
            "map_element_id": map_element_id,
            "map_id_status": map_id_status,
            "map_node_status": map_node_status,
            "map_element_name": node_display_name(map_node),
            "map_element_kind": map_element_kind(
                map_node,
                map_element_id,
            ),
            "graph_path": (
                str(graph_path)
                if graph_path
                else None
            ),
            "graph_status": graph_status,
            "agent_observation_status": observation_status,
            "agent_observations": agent_observations,
            "overall_status": overall_status,
        }

        report.append(result)

        print()
        print("-" * 100)
        print(f"Case:              {case_id}")
        print(f"Role:              {result['selection_role']}")
        print(f"Proposed relation: {relation}")
        print()
        print(f"Target agent ID:   {agent_id}")
        print(f"Agent ID status:   {agent_id_status}")
        print(f"Agent graph node:  {agent_node_status}")
        print(f"Agent type:        {result['agent_node_type']}")
        print(f"Agent name:        {result['agent_name']}")
        print(f"Agent category:    {result['agent_category']}")
        print()
        print(f"Map element ID:    {map_element_id}")
        print(f"Map ID status:     {map_id_status}")
        print(f"Map graph node:    {map_node_status}")
        print(f"Map element kind:  {result['map_element_kind']}")
        print(f"Map element name:  {result['map_element_name']}")
        print()
        print(f"Graph:             {graph_status}")
        print(f"Graph path:        {graph_path}")
        print()
        print(
            "Agent observation: "
            f"{observation_status} "
            f"({len(agent_observations)} matching record(s))"
        )

        for index, observation in enumerate(
            agent_observations,
            start=1,
        ):
            print(
                f"  Observation {index}: "
                f"camera={observation['camera']}, "
                f"bbox={observation['bbox_2d']}"
            )
            print(
                f"                  "
                f"filename={observation['filename']}"
            )

        print()
        print(f"OVERALL STATUS:    {overall_status}")

    output_json = (
        PROJECT_ROOT
        / "map_relation_target_check.json"
    )

    output_json.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    output_text = (
        PROJECT_ROOT
        / "map_relation_target_check.txt"
    )

    with output_text.open("w", encoding="utf-8") as file:
        for item in report:
            file.write("=" * 100 + "\n")
            file.write(f"Case: {item['case_id']}\n")
            file.write(f"Role: {item['selection_role']}\n")
            file.write(
                f"Relation: {item['relation']}\n"
            )
            file.write(
                f"Target agent: {item['agent_id']}\n"
            )
            file.write(
                f"Agent category: "
                f"{item['agent_category']}\n"
            )
            file.write(
                f"Agent graph node: "
                f"{item['agent_node_status']}\n"
            )
            file.write(
                f"Map element: "
                f"{item['map_element_id']}\n"
            )
            file.write(
                f"Map element kind: "
                f"{item['map_element_kind']}\n"
            )
            file.write(
                f"Map graph node: "
                f"{item['map_node_status']}\n"
            )
            file.write(
                f"Agent observation: "
                f"{item['agent_observation_status']}\n"
            )
            file.write(
                f"Overall status: "
                f"{item['overall_status']}\n"
            )
            file.write("\n")

    print()
    print("=" * 100)
    print("SUMMARY")
    print("=" * 100)
    print(f"Map cases checked: {len(report)}")
    print(
        "PASS: "
        f"{sum(item['overall_status'] == 'PASS' for item in report)}"
    )
    print(
        "CHECK: "
        f"{sum(item['overall_status'] == 'CHECK' for item in report)}"
    )
    print()
    print(f"Text report:\n{output_text}")
    print()
    print(f"JSON report:\n{output_json}")


if __name__ == "__main__":
    main()
