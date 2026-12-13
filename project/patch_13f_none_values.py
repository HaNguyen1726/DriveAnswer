from pathlib import Path

path = Path("13f_build_annotated_track_a_review_package.py")
text = path.read_text(encoding="utf-8")

# Add a safe HTML conversion helper immediately after the imports.
marker = "from PIL import Image, ImageDraw, ImageFont\n"

helper = '''
from PIL import Image, ImageDraw, ImageFont


def html_text(value):
    """Convert any value, including None, into escaped HTML text."""
    if value is None:
        return ""
    return html.escape(str(value))
'''

if "def html_text(value):" not in text:
    if marker not in text:
        raise RuntimeError("Could not find the PIL import marker.")

    text = text.replace(marker, helper, 1)

# Make role assignment unconditionally produce a string.
old_role = '''        role = (
            record.get("selection_role")
            or (
                "BACKUP"
                if "BACKUP" in case_id
                else "PRIMARY"
            )
        )
'''

new_role = '''        role_value = record.get("selection_role")

        if role_value is None or not str(role_value).strip():
            role = (
                "BACKUP"
                if "BACKUP" in case_id
                else "PRIMARY"
            )
        else:
            role = str(role_value)
'''

if old_role not in text:
    print("Warning: exact role block was not found; continuing with HTML fixes.")
else:
    text = text.replace(old_role, new_role, 1)

# Replace unsafe render_case_card expressions.
replacements = {
    'html.escape(case_id)': 'html_text(case_id)',
    'html.escape(case["selection_role"])': 'html_text(case.get("selection_role"))',
    'html.escape(FAMILY_NAMES[family])': 'html_text(FAMILY_NAMES.get(family, family))',
    'html.escape(case["provisional_label"] or "NO LABEL")':
        'html_text(case.get("provisional_label") or "NO LABEL")',
    'html.escape(" | ".join(endpoint_text))':
        'html_text(" | ".join(endpoint_text))',
    'html.escape(case["semantic_signature"] or "Not provided")':
        'html_text(case.get("semantic_signature") or "Not provided")',
    'html.escape(case["distance_bucket"] or "Not provided")':
        'html_text(case.get("distance_bucket") or "Not provided")',
    'html.escape(case["evidence_route"] or "Not provided")':
        'html_text(case.get("evidence_route") or "Not provided")',
    'html.escape(case["graph_relative_path"])':
        'html_text(case.get("graph_relative_path"))',
    'html.escape(image["overlay_relative_path"])':
        'html_text(image.get("overlay_relative_path"))',
    'html.escape(image["link_label"])':
        'html_text(image.get("link_label"))',
    'html.escape(image["original_relative_path"])':
        'html_text(image.get("original_relative_path"))',
    'html.escape(label)': 'html_text(label)',
    'html.escape(storage_key)': 'html_text(storage_key)',
    'html.escape(value)': 'html_text(value)',
}

for old, new in replacements.items():
    text = text.replace(old, new)

path.write_text(text, encoding="utf-8")

print(f"Patched: {path.resolve()}")
