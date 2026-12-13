from pathlib import Path

path = Path("13g_fix_all_family_overlays.py")
text = path.read_text(encoding="utf-8")

# Fix map endpoint schema.
old = '''    source_id = (
        candidate_ids.get("source_node_id")
        or world_truth.get("source_node_id")
    )

    target_id = (
        candidate_ids.get("target_node_id")
        or world_truth.get("target_node_id")
    )
'''

new = '''    source_id = (
        candidate_ids.get("source_node_id")
        or candidate_ids.get("entity_node_id")
        or world_truth.get("source_node_id")
        or world_truth.get("entity_node_id")
    )

    target_id = (
        candidate_ids.get("target_node_id")
        or candidate_ids.get("map_node_id")
        or world_truth.get("target_node_id")
        or world_truth.get("map_node_id")
    )
'''

if old not in text:
    raise RuntimeError("Could not find candidate_endpoints block.")

text = text.replace(old, new, 1)

# Always derive camera from the actual image path.
old = '''        camera = item.get("camera")

        if not camera and path.parent.name.startswith("CAM_"):
            camera = path.parent.name
'''

new = '''        camera = item.get("camera")

        # The path is authoritative. camera_names may not align with
        # temporally expanded image_filenames.
        if path.parent.name.startswith("CAM_"):
            camera = path.parent.name
'''

if old not in text:
    raise RuntimeError("Could not find camera resolution block.")

text = text.replace(old, new, 1)

path.write_text(text, encoding="utf-8")
print(f"Patched: {path.resolve()}")
