#!/usr/bin/env python3

from pathlib import Path


SCRIPT = Path("13f_build_annotated_track_a_review_package.py")
text = SCRIPT.read_text(encoding="utf-8")


OLD = '''def extract_case_endpoint_ids(record):
    family = record.get("question_family")

    entity_a = first_nonempty(
'''

NEW = '''def extract_case_endpoint_ids(record):
    family = record.get("question_family")

    # Prefer the explicit candidate endpoints produced by Stage II.
    candidate_ids = (
        record.get("source_candidate", {}).get("candidate_ids", {})
        or {}
    )

    world_truth_fact = (
        record.get("source_candidate", {}).get("world_truth_fact", {})
        or {}
    )

    explicit_source = (
        candidate_ids.get("source_node_id")
        or world_truth_fact.get("source_node_id")
    )

    explicit_target = (
        candidate_ids.get("target_node_id")
        or world_truth_fact.get("target_node_id")
    )

    entity_a = first_nonempty(
'''

if OLD not in text:
    raise RuntimeError(
        "Could not find extract_case_endpoint_ids() start."
    )

text = text.replace(OLD, NEW, 1)


OLD_RETURN = '''    return {
        "entity_a": entity_a,
        "entity_b": entity_b,
        "target": target,
    }
'''

NEW_RETURN = '''    # Override generic recursive guesses with explicit Stage-II
    # endpoints whenever they are available.
    if family in [
        "QF_SPATIAL_RELATION",
        "QF_TEMPORAL_RELATION_CHANGE",
    ]:
        entity_a = normalize_id(explicit_source) or entity_a
        entity_b = normalize_id(explicit_target) or entity_b

    elif family == "QF_MAP_RELATION":
        # The source endpoint is the observable road user.
        # The target endpoint is the map element and normally has no
        # camera bounding box.
        target = normalize_id(explicit_source) or target

    elif family in [
        "QF_MOTION_STATE",
        "QF_CROSS_VIEW_RECOVERY",
    ]:
        target = (
            normalize_id(explicit_source)
            or normalize_id(explicit_target)
            or target
        )

    return {
        "entity_a": entity_a,
        "entity_b": entity_b,
        "target": target,
        "map_element": (
            normalize_id(explicit_target)
            if family == "QF_MAP_RELATION"
            else None
        ),
    }
'''

if OLD_RETURN not in text:
    raise RuntimeError(
        "Could not find endpoint return block."
    )

text = text.replace(OLD_RETURN, NEW_RETURN, 1)


# Show the map-element identifier in the HTML metadata.
OLD_HTML = '''    if endpoints.get("target"):
        endpoint_text.append(
            f"Target: {endpoints['target']}"
        )
'''

NEW_HTML = '''    if endpoints.get("target"):
        endpoint_text.append(
            f"Target agent: {endpoints['target']}"
        )

    if endpoints.get("map_element"):
        endpoint_text.append(
            f"Map element: {endpoints['map_element']}"
        )
'''

if OLD_HTML not in text:
    raise RuntimeError(
        "Could not find endpoint HTML block."
    )

text = text.replace(OLD_HTML, NEW_HTML, 1)


SCRIPT.write_text(text, encoding="utf-8")
print(f"Patched: {SCRIPT.resolve()}")
