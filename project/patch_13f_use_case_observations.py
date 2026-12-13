#!/usr/bin/env python3

from pathlib import Path


SCRIPT = Path("13f_build_annotated_track_a_review_package.py")

text = SCRIPT.read_text(encoding="utf-8")


INSERT_BEFORE = "def find_projection_for_image(node, image_record):\n"

NEW_FUNCTION = r'''
def find_projection_from_case(record, entity_id, image_record):
    """
    Resolve a verified 2D projection from the Layer-4 case's prepared
    manual-review observation records.

    These records are the preferred annotation source because they already
    bind:
      entity/state ID -> camera frame -> filename -> bbox_2d.
    """
    if not entity_id:
        return None

    entity_id = str(entity_id)

    material = record.get("manual_review_material", {}) or {}

    candidate_records = []

    # Direct, synchronized, or cross-view observations selected for review.
    direct_records = material.get("observation_records", []) or []

    for observation in direct_records:
        if isinstance(observation, dict):
            candidate_records.append(observation)

    # Temporally ordered observations selected for motion/transition review.
    temporal_trace = material.get("temporal_trace", {}) or {}
    temporal_records = temporal_trace.get("observation_records", []) or []

    for observation in temporal_records:
        if isinstance(observation, dict):
            candidate_records.append(observation)

    image_path = Path(image_record["path"])
    image_name = image_path.name

    requested_camera = image_record.get("camera")
    requested_sample_token = (
        image_record.get("sample_token")
        or image_record.get("frame_sample_token")
    )
    requested_sample_data_token = image_record.get(
        "sample_data_token"
    )

    matches = []

    for observation in candidate_records:
        observation_entity_id = (
            observation.get("source")
            or observation.get("state_id")
            or observation.get("entity_id")
            or observation.get("agent_id")
            or observation.get("node_id")
        )

        if str(observation_entity_id) != entity_id:
            continue

        bbox = normalize_bbox(
            observation.get("bbox_2d")
            or observation.get("bbox_2d_unclipped")
            or observation.get("bbox")
            or observation.get("projected_bbox")
        )

        if bbox is None:
            continue

        observation_filename = (
            observation.get("filename")
            or observation.get("image_filename")
            or observation.get("image_path")
        )

        observation_camera = (
            observation.get("camera")
            or observation.get("channel")
            or observation.get("sensor_channel")
        )

        observation_sample_token = (
            observation.get("frame_sample_token")
            or observation.get("state_sample_token")
            or observation.get("sample_token")
        )

        observation_sample_data_token = observation.get(
            "sample_data_token"
        )

        score = 0

        if observation_filename:
            if Path(str(observation_filename)).name == image_name:
                score += 100

        if (
            requested_camera
            and observation_camera
            and requested_camera == observation_camera
        ):
            score += 30

        if (
            requested_sample_token
            and observation_sample_token
            and requested_sample_token == observation_sample_token
        ):
            score += 40

        if (
            requested_sample_data_token
            and observation_sample_data_token
            and requested_sample_data_token
            == observation_sample_data_token
        ):
            score += 80

        # Exact filename is required when filenames are available.
        if observation_filename:
            if Path(str(observation_filename)).name != image_name:
                continue

        # Camera mismatch is not acceptable when both sides specify it.
        if (
            requested_camera
            and observation_camera
            and requested_camera != observation_camera
        ):
            continue

        matches.append(
            {
                "bbox": bbox,
                "score": score,
                "observation": observation,
                "source": "manual_review_material",
            }
        )

    if not matches:
        return None

    matches.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return matches[0]


'''

if "def find_projection_from_case(record, entity_id, image_record):" not in text:
    if INSERT_BEFORE not in text:
        raise RuntimeError(
            "Could not locate find_projection_for_image() insertion point."
        )

    text = text.replace(
        INSERT_BEFORE,
        NEW_FUNCTION + INSERT_BEFORE,
        1,
    )


OLD_CALL = '''                projection = find_projection_for_image(
                    nodes[label],
                    image_record,
                )
'''

NEW_CALL = '''                projection = find_projection_from_case(
                    record,
                    endpoint_id,
                    image_record,
                )

                # Fall back to graph-node observations only when the
                # annotation-ready Layer-4 material has no matching record.
                if projection is None:
                    projection = find_projection_for_image(
                        nodes[label],
                        image_record,
                    )
'''

if OLD_CALL not in text:
    raise RuntimeError(
        "Could not locate the original projection resolver call."
    )

text = text.replace(
    OLD_CALL,
    NEW_CALL,
    1,
)


# Make the selection role robust in the generated case dictionary.
text = text.replace(
    '"selection_role": role,',
    '"selection_role": str(role or ("BACKUP" if "BACKUP" in case_id else "PRIMARY")),',
)


SCRIPT.write_text(text, encoding="utf-8")

print(f"Patched: {SCRIPT.resolve()}")
