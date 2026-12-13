import argparse
import csv
import json
from pathlib import Path
from urllib.parse import quote


def load_jsonl(path):
    records = []

    with Path(path).open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON on line {line_number} of {path}: {exc}"
                ) from exc

    return records


def excel_hyperlink(path, label):
    """
    Returns an Excel formula such as:
    =HYPERLINK("file:///Users/.../image.jpg","image.jpg")
    """
    path = Path(path).expanduser().resolve()

    # Encode spaces and special characters, but keep path separators.
    uri = "file://" + quote(str(path), safe="/:+@")

    safe_label = str(label).replace('"', '""')

    return f'=HYPERLINK("{uri}","{safe_label}")'


def resolve_graph_path(record, project_root, graph_dir):
    scene_context = record.get("scene_context", {})

    graph_path_value = scene_context.get("graph_path")
    graph_id = scene_context.get("graph_id")

    candidates = []

    if graph_path_value:
        raw = Path(graph_path_value).expanduser()

        if raw.is_absolute():
            candidates.append(raw)
        else:
            candidates.append(project_root / raw)
            candidates.append(Path.cwd() / raw)

    if graph_id:
        candidates.append(graph_dir / f"{graph_id}.json")

    for candidate in candidates:
        candidate = candidate.resolve()

        if candidate.exists():
            return candidate

    if candidates:
        return candidates[0].resolve()

    return None


def collect_image_values(record):
    material = record.get("manual_review_material", {})

    values = []

    # Primary finalized field.
    values.extend(material.get("image_filenames", []) or [])

    # Some scripts store records inside temporal_trace.
    trace = material.get("temporal_trace", {})

    for obs in trace.get("observation_records", []) or []:
        filename = obs.get("filename")

        if filename:
            values.append(filename)

    # Remove duplicates while preserving order.
    unique = []
    seen = set()

    for value in values:
        if not value:
            continue

        value = str(value)

        if value not in seen:
            seen.add(value)
            unique.append(value)

    return unique


def resolve_image_path(image_value, nuscenes_root):
    raw = Path(image_value).expanduser()

    if raw.is_absolute():
        return raw.resolve()

    return (nuscenes_root / raw).resolve()


def case_role(record, source_name):
    role = record.get("selection_role")

    if role:
        return role

    if "backup" in source_name.lower():
        return "BACKUP"

    return "PRIMARY"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--development-dir",
        default="driveanswer_layer4_development_set",
    )

    parser.add_argument(
        "--nuscenes-root",
        default=str(Path.home() / "Desktop" / "nuscenes"),
    )

    parser.add_argument(
        "--project-root",
        default=str(
            Path.home()
            / "Desktop"
            / "nuscenes"
            / "driveanswer_world_truth_completion"
        ),
    )

    parser.add_argument(
        "--graph-dir",
        default=str(
            Path.home()
            / "Desktop"
            / "nuscenes"
            / "driveanswer_stage1_v2_world_truth_temporal"
            / "graphs"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default="driveanswer_layer4_development_set/track_a_links",
    )

    args = parser.parse_args()

    development_dir = Path(args.development_dir).expanduser().resolve()
    nuscenes_root = Path(args.nuscenes_root).expanduser().resolve()
    project_root = Path(args.project_root).expanduser().resolve()
    graph_dir = Path(args.graph_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    output_dir.mkdir(parents=True, exist_ok=True)

    input_files = [
        development_dir / "layer4_primary_10_annotations_final.jsonl",
        development_dir / "layer4_backup_5_annotations_final.jsonl",
    ]

    all_records = []

    for input_path in input_files:
        if not input_path.exists():
            raise FileNotFoundError(
                f"Required annotation file not found:\n{input_path}"
            )

        for record in load_jsonl(input_path):
            all_records.append(
                {
                    "record": record,
                    "source_file": input_path.name,
                }
            )

    # Determine maximum number of images so the case-level CSV
    # receives enough hyperlink columns.
    max_images = 0

    for item in all_records:
        image_values = collect_image_values(item["record"])
        max_images = max(max_images, len(image_values))

    case_rows = []
    file_rows = []

    missing_graphs = []
    missing_images = []

    for item in all_records:
        record = item["record"]
        source_file = item["source_file"]

        case_id = record.get("development_case_id")
        family = record.get("question_family")
        role = case_role(record, source_file)

        graph_path = resolve_graph_path(
            record,
            project_root=project_root,
            graph_dir=graph_dir,
        )

        graph_exists = bool(graph_path and graph_path.exists())

        if graph_path and not graph_exists:
            missing_graphs.append(
                {
                    "development_case_id": case_id,
                    "graph_path": str(graph_path),
                }
            )

        case_row = {
            "development_case_id": case_id,
            "question_family": family,
            "selection_role": role,
            "source_jsonl": source_file,
            "graph_path": str(graph_path) if graph_path else "",
            "graph_exists": graph_exists,
            "graph_link": (
                excel_hyperlink(graph_path, graph_path.name)
                if graph_path
                else ""
            ),
        }

        if graph_path:
            file_rows.append(
                {
                    "development_case_id": case_id,
                    "question_family": family,
                    "selection_role": role,
                    "file_type": "GRAPH",
                    "camera": "",
                    "sequence_index": "",
                    "local_path": str(graph_path),
                    "exists": graph_exists,
                    "excel_link": excel_hyperlink(
                        graph_path,
                        graph_path.name,
                    ),
                }
            )

        image_values = collect_image_values(record)
        image_paths = [
            resolve_image_path(value, nuscenes_root)
            for value in image_values
        ]

        case_row["image_count"] = len(image_paths)
        case_row["all_images_exist"] = all(
            path.exists() for path in image_paths
        )

        observation_records = (
            record.get("manual_review_material", {})
            .get("temporal_trace", {})
            .get("observation_records", [])
            or []
        )

        camera_by_filename = {}

        for obs in observation_records:
            filename = obs.get("filename")
            camera = obs.get("camera")

            if filename:
                camera_by_filename[str(filename)] = camera or ""

        for index in range(1, max_images + 1):
            if index <= len(image_paths):
                image_path = image_paths[index - 1]
                original_value = image_values[index - 1]
                camera = camera_by_filename.get(
                    str(original_value),
                    image_path.parent.name
                    if image_path.parent.name.startswith("CAM_")
                    else "",
                )

                exists = image_path.exists()

                case_row[f"image_{index}_camera"] = camera
                case_row[f"image_{index}_path"] = str(image_path)
                case_row[f"image_{index}_exists"] = exists
                case_row[f"image_{index}_link"] = excel_hyperlink(
                    image_path,
                    image_path.name,
                )

                file_rows.append(
                    {
                        "development_case_id": case_id,
                        "question_family": family,
                        "selection_role": role,
                        "file_type": "IMAGE",
                        "camera": camera,
                        "sequence_index": index,
                        "local_path": str(image_path),
                        "exists": exists,
                        "excel_link": excel_hyperlink(
                            image_path,
                            image_path.name,
                        ),
                    }
                )

                if not exists:
                    missing_images.append(
                        {
                            "development_case_id": case_id,
                            "image_path": str(image_path),
                        }
                    )
            else:
                case_row[f"image_{index}_camera"] = ""
                case_row[f"image_{index}_path"] = ""
                case_row[f"image_{index}_exists"] = ""
                case_row[f"image_{index}_link"] = ""

        case_rows.append(case_row)

    case_output = output_dir / "track_a_case_hyperlinks.csv"
    file_output = output_dir / "track_a_file_index.csv"
    audit_output = output_dir / "track_a_file_audit.json"

    case_fieldnames = [
        "development_case_id",
        "question_family",
        "selection_role",
        "source_jsonl",
        "graph_path",
        "graph_exists",
        "graph_link",
        "image_count",
        "all_images_exist",
    ]

    for index in range(1, max_images + 1):
        case_fieldnames.extend(
            [
                f"image_{index}_camera",
                f"image_{index}_path",
                f"image_{index}_exists",
                f"image_{index}_link",
            ]
        )

    with case_output.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=case_fieldnames,
        )
        writer.writeheader()
        writer.writerows(case_rows)

    file_fieldnames = [
        "development_case_id",
        "question_family",
        "selection_role",
        "file_type",
        "camera",
        "sequence_index",
        "local_path",
        "exists",
        "excel_link",
    ]

    with file_output.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=file_fieldnames,
        )
        writer.writeheader()
        writer.writerows(file_rows)

    audit = {
        "input_files": [str(path) for path in input_files],
        "nuscenes_root": str(nuscenes_root),
        "project_root": str(project_root),
        "graph_dir": str(graph_dir),
        "case_count": len(case_rows),
        "file_count": len(file_rows),
        "maximum_images_per_case": max_images,
        "missing_graph_count": len(missing_graphs),
        "missing_image_count": len(missing_images),
        "missing_graphs": missing_graphs,
        "missing_images": missing_images,
        "outputs": {
            "case_hyperlinks": str(case_output),
            "file_index": str(file_output),
            "audit": str(audit_output),
        },
    }

    with audit_output.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
