#!/usr/bin/env python3
"""
53b_inspect_core_pipeline_candidates.py

Read-only targeted inspection of likely DriveAnswer core pipeline scripts found
by the Stage 53 migration preflight.

Purpose:
- Inspect ONLY likely core Layer 1-3 / eligibility / current-generation scripts.
- Exclude external_models and benchmark/debug-only files.
- Print docstrings, local imports, argparse options, and referenced project paths.
- Build a compact dependency/input-output audit before packaging.

No files are moved or modified.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

ROOT = Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion"

CANDIDATES = [
    "01_audit_world_truth_gaps.py",
    "03_derive_temporal_relation_changes.py",
    "06_inject_lane_facts_into_layer2.py",
    "09_inject_motion_and_temporal_facts.py",
    "10_inject_temporal_relation_changes.py",
    "11_build_initial_question_family_eligibility.py",
    "12_refine_and_deduplicate_eligibility.py",
    "13b_enrich_development_temporal_images.py",
    "13c_remove_temporal_leakage_from_spatial_cases.py",
    "13h_check_map_relation_targets.py",
    "13i_inspect_map_case_schema.py",
    "14_build_layer4_temporal_v2.py",
    "14b_fix_temporal_v2_chronology.py",
    "14c_fix_temporal_family_semantics.py",
    "17_build_layer3_visibility_audit.py",
    "18_check_layer3_metadata_image_alignment.py",
    "19_verify_raw_nuscenes_visibility.py",
    "45b_generate_temporal_relation_and_decision.py",
    "46j_refine_spatial_balanced_uniqueness.py",
    "47f_refine_temporal_decision_clean_surface.py",
    "48_audit_and_freeze_question_construction.py",
    "49a2_extract_privileged_decision_evidence_autoroot.py",
    "49b_audit_decision_conflict_signals.py",
    "49c_propose_decision_labels.py",
    "49d_build_decision_human_review.py",
    "51_rebuild_decision_observations.py",
]

PATHISH = re.compile(
    r"""(?P<q>['"])(?P<v>[^'"]*(?:\.jsonl|\.json|\.csv|\.pkl|\.pickle|\.parquet|\.png|\.jpg|/)[^'"]*)(?P=q)"""
)

def summarize_ast(path: Path):
    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        return {"syntax_error": str(e)}

    imports = []
    args = []
    funcs = []
    classes = []
    doc = ast.get_docstring(tree)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append((node.module or "") + "." + ",".join(a.name for a in node.names))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.append(node.name)
        elif isinstance(node, ast.ClassDef):
            classes.append(node.name)
        elif isinstance(node, ast.Call):
            # argparse add_argument("...")
            if isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    args.append(node.args[0].value)

    path_refs = []
    for m in PATHISH.finditer(text):
        v = m.group("v")
        if len(v) <= 240:
            path_refs.append(v)

    # Keep order, dedupe.
    path_refs = list(dict.fromkeys(path_refs))
    imports = list(dict.fromkeys(imports))
    args = list(dict.fromkeys(args))

    local_imports = [
        x for x in imports
        if not x.split(".")[0] in {
            "os","sys","json","csv","re","math","time","argparse","pathlib","typing",
            "collections","dataclasses","statistics","itertools","functools","hashlib",
            "numpy","pandas","PIL","cv2","torch","requests","tqdm","nuscenes","shutil",
            "glob","copy","random","datetime","uuid","html"
        }
    ]

    return {
        "docstring_first_lines": (doc.splitlines()[:8] if doc else []),
        "argparse_options": args,
        "local_or_unusual_imports": local_imports,
        "all_imports": imports,
        "function_names": funcs[:80],
        "class_names": classes,
        "path_like_literals": path_refs[:100],
    }

def main():
    print("=== STAGE 53B TARGETED CORE PIPELINE INSPECTION ===")
    print("root:", ROOT)

    report = {"root": str(ROOT), "scripts": {}, "missing": []}

    for name in CANDIDATES:
        path = ROOT / name
        if not path.exists():
            report["missing"].append(name)
            print(f"\n### {name} — MISSING")
            continue

        info = summarize_ast(path)
        report["scripts"][name] = info

        print(f"\n### {name}")
        print("size_bytes:", path.stat().st_size)

        docs = info.get("docstring_first_lines", [])
        if docs:
            print("docstring:")
            for x in docs:
                print(" ", x)

        print("argparse:", info.get("argparse_options", []))
        print("local/unusual imports:", info.get("local_or_unusual_imports", []))

        refs = info.get("path_like_literals", [])
        print("path-like literals:")
        for x in refs[:25]:
            print(" ", x)

        funcs = info.get("function_names", [])
        if funcs:
            print("functions:", funcs[:30])

    out = ROOT / "driveanswer_stage53b_core_pipeline_inspection.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ===")
    print("candidate scripts:", len(CANDIDATES))
    print("found:", len(report["scripts"]))
    print("missing:", len(report["missing"]), report["missing"])
    print("Wrote:", out)
    print("No files were moved or modified.")

if __name__ == "__main__":
    main()
