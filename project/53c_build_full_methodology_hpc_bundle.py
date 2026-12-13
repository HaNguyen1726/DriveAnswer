#!/usr/bin/env python3
"""
53c_build_full_methodology_hpc_bundle.py

Build a SAFE DriveAnswer HPC migration bundle.

Philosophy
----------
Preserve essentially the entire methodological/code state of the project so the
full nuScenes run does not require rediscovering mini-era fixes.

INCLUDE:
- all DriveAnswer Python source files (recursively)
- common.py / common/ helpers
- configs and small text documentation
- small review/calibration/audit/freeze/manifest/summary artifacts
- recovered legacy scripts such as 43_reconcile_and_complete_mini_v2.py
- a tiny regression-reference set from existing graph outputs when available
- environment snapshot and bundle manifest

EXCLUDE:
- nuScenes images/data
- external_models/
- Senna / OmniDrive model repos
- venvs / caches / git
- checkpoints / model weights
- large image/overlay/HTML asset collections
- large generated graph/output directories except a few tiny regression samples
- benchmark raw image packages

Default is PRECHECK ONLY.
Use --write only after reviewing the inclusion/exclusion summary.

This script never deletes or modifies the source project.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------
# Conservative rules
# ---------------------------------------------------------------------

CODE_EXTS = {".py"}
CONFIG_DOC_EXTS = {
    ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".md", ".rst",
}
STATE_EXTS = {".json", ".jsonl", ".csv", ".txt", ".html"}

# A methodological state file is included if either its filename or parent path
# contains one of these terms, subject to the size limit below.
STATE_KEYWORDS = {
    "review",
    "calibration",
    "audit",
    "manifest",
    "summary",
    "freeze",
    "frozen",
    "ontology",
    "schema",
    "rubric",
    "human",
    "visibility",
    "decision",
    "stage48",
    "stage49",
    "stage51",
    "stage52",
    "reconciliation",
    "eligibility",
}

# Entire trees that should never be copied as normal project source.
EXCLUDED_DIR_NAMES = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "external_models",
    "models",
    "model",
    "checkpoints",
    "checkpoint",
    "weights",
    "cache",
    "caches",
    "downloads",
}

# Additional path fragments for known bulk/reproducible outputs.
EXCLUDED_PATH_FRAGMENTS = {
    "qwen_benchmark",
    "qwen_full_mini_benchmark",
    "qwen_stage48_temporal_benchmark",
    "assets",
    "overlays",
    "overlay",
    "rendered",
    "visualizations",
    "images",
    "samples",
    "sweeps",
    "v1.0-mini",
    "v1.0-trainval",
}

BINARY_EXTS = {
    ".jpg", ".jpeg", ".png", ".webp", ".gif",
    ".mp4", ".mov", ".avi",
    ".pt", ".pth", ".ckpt", ".safetensors", ".bin",
    ".npy", ".npz",
    ".zip", ".tar", ".gz", ".bz2", ".7z",
}

# Small methodological state can be a few MB, but not giant generated JSONL.
MAX_STATE_FILE_MB = 8
MAX_CONFIG_DOC_MB = 4

# Bundle hard stop. If estimated bundle is larger than this, refuse to write.
MAX_TOTAL_MB = 750

# Known graph directories from the validated mini pipeline.
# We copy only a couple of tiny serialized graph files as regression references.
REGRESSION_GRAPH_DIR_CANDIDATES = [
    "driveanswer_stage1_v2_world_truth_temporal/graphs",
    "driveanswer_stage1_v2_world_truth_complete",
    "driveanswer_stage1_v2_lane_canonical/graphs",
    "driveanswer_stage1_v2_lane_enriched/graphs",
]

# Known small/current artifacts worth prioritizing.
PINNED_RELATIVE_PATHS = [
    "43_reconcile_and_complete_mini_v2.py",
    "46j_refine_spatial_balanced_uniqueness.py",
    "47f_refine_temporal_decision_clean_surface.py",
    "48_audit_and_freeze_question_construction.py",
    "49a2_extract_privileged_decision_evidence_autoroot.py",
    "49b_audit_decision_conflict_signals.py",
    "49c_propose_decision_labels.py",
    "49d_build_decision_human_review.py",
    "51_rebuild_decision_observations.py",
    "51b_inspect_decision_observation_packages.py",
    "51c_smoke_test_decision_qwen.py",
    "driveanswer_stage52i0_scene_coverage_audit.json",
    "driveanswer_hpc_migration_preflight.json",
    "driveanswer_stage53b_core_pipeline_inspection.json",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def mb(nbytes: int) -> float:
    return nbytes / (1024 * 1024)


def relparts(path: Path, root: Path):
    return tuple(p.lower() for p in path.relative_to(root).parts)


def is_excluded_tree(path: Path, root: Path) -> bool:
    parts = relparts(path, root)
    if any(p in EXCLUDED_DIR_NAMES for p in parts[:-1]):
        return True
    joined = "/".join(parts)
    if any(frag in joined for frag in EXCLUDED_PATH_FRAGMENTS):
        return True
    return False


def state_is_methodological(path: Path, root: Path) -> bool:
    rel = str(path.relative_to(root)).lower()
    return any(k in rel for k in STATE_KEYWORDS)


def classify(path: Path, root: Path):
    """
    Return (include: bool, category: str, reason: str).
    """
    if not path.is_file():
        return False, "skip", "not_file"

    if is_excluded_tree(path, root):
        return False, "excluded", "excluded_tree_or_bulk_path"

    ext = path.suffix.lower()
    size = path.stat().st_size

    if ext in BINARY_EXTS:
        return False, "excluded", "binary_or_bulk_media"

    # All project Python source is preserved.
    if ext in CODE_EXTS:
        return True, "source_code", "all_python_source"

    # Config/docs are preserved if reasonably small.
    if ext in CONFIG_DOC_EXTS:
        if mb(size) <= MAX_CONFIG_DOC_MB:
            return True, "config_docs", "small_config_or_documentation"
        return False, "excluded", "config_doc_too_large"

    # Methodological state only; do not blindly include every generated JSONL.
    if ext in STATE_EXTS and state_is_methodological(path, root):
        if mb(size) <= MAX_STATE_FILE_MB:
            return True, "method_state", "small_methodological_state"
        return False, "excluded", "method_state_too_large"

    return False, "excluded", "not_needed_for_migration"


def choose_regression_graphs(root: Path, count_per_dir: int = 2):
    chosen = []
    notes = []
    for rel in REGRESSION_GRAPH_DIR_CANDIDATES:
        d = root / rel
        if not d.exists() or not d.is_dir():
            notes.append({"dir": rel, "status": "missing"})
            continue

        candidates = []
        for p in d.glob("*.json"):
            try:
                size = p.stat().st_size
            except FileNotFoundError:
                continue
            if size <= 5 * 1024 * 1024:
                candidates.append((p.name, size, p))

        candidates.sort(key=lambda x: (x[0], x[1]))
        selected = [p for _, _, p in candidates[:count_per_dir]]
        chosen.extend(selected)
        notes.append({
            "dir": rel,
            "status": "found",
            "available_small_json": len(candidates),
            "selected": [str(p.relative_to(root)) for p in selected],
        })

    # Dedupe
    seen = set()
    unique = []
    for p in chosen:
        rp = str(p.relative_to(root))
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique, notes


def collect_files(root: Path):
    included = {}
    excluded_counts = Counter()
    excluded_examples = defaultdict(list)

    for p in root.rglob("*"):
        if not p.is_file():
            continue

        inc, cat, reason = classify(p, root)
        if inc:
            included[p] = {
                "category": cat,
                "reason": reason,
            }
        else:
            excluded_counts[reason] += 1
            if len(excluded_examples[reason]) < 8:
                excluded_examples[reason].append(str(p.relative_to(root)))

    # Force pinned files when they exist and are not binary/bulk data.
    pinned_status = []
    for rel in PINNED_RELATIVE_PATHS:
        p = root / rel
        if p.exists() and p.is_file():
            ext = p.suffix.lower()
            if ext not in BINARY_EXTS and mb(p.stat().st_size) <= MAX_STATE_FILE_MB:
                included[p] = {
                    "category": "pinned",
                    "reason": "known_current_or_validation_artifact",
                }
                pinned_status.append({"path": rel, "status": "included"})
            else:
                pinned_status.append({"path": rel, "status": "present_but_not_safe"})
        else:
            pinned_status.append({"path": rel, "status": "missing"})

    # Add tiny regression graph examples even though their parent dirs are bulk.
    regression_graphs, regression_notes = choose_regression_graphs(root)
    for p in regression_graphs:
        included[p] = {
            "category": "regression_reference",
            "reason": "tiny_serialized_graph_for_hpc_regression_check",
        }

    return included, excluded_counts, excluded_examples, pinned_status, regression_notes


def environment_snapshot():
    out = {}
    try:
        out["python_version"] = sys.version
    except Exception:
        pass
    try:
        out["pip_freeze"] = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except Exception as e:
        out["pip_freeze_error"] = repr(e)
    return out


def copy_one(src: Path, root: Path, bundle_root: Path):
    rel = src.relative_to(root)
    dst = bundle_root / "project" / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    ap.add_argument("--write", action="store_true")
    ap.add_argument(
        "--output-name",
        default="DriveAnswer_Full_Methodology_HPC_Bundle",
    )
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    if not root.exists():
        raise SystemExit(f"Project root not found: {root}")

    included, excluded_counts, excluded_examples, pinned_status, regression_notes = collect_files(root)

    # Category stats
    category_counts = Counter(meta["category"] for meta in included.values())
    category_bytes = Counter()
    for p, meta in included.items():
        category_bytes[meta["category"]] += p.stat().st_size

    total_bytes = sum(p.stat().st_size for p in included)
    total_mb = mb(total_bytes)

    print("=== STAGE 53C FULL-METHODOLOGY MIGRATION PRECHECK ===")
    print("project root:", root)
    print("included files:", len(included))
    print(f"estimated payload: {total_mb:.2f} MB")

    print("\nINCLUDED BY CATEGORY")
    for cat in sorted(category_counts):
        print(
            f"  {cat:22s} "
            f"files={category_counts[cat]:5d} "
            f"size={mb(category_bytes[cat]):8.2f} MB"
        )

    print("\nPINNED CURRENT FILES")
    for x in pinned_status:
        print(f"  {x['status']:20s} {x['path']}")

    print("\nREGRESSION GRAPH REFERENCES")
    for x in regression_notes:
        print(" ", json.dumps(x))

    print("\nEXCLUSION REASONS")
    for reason, count in excluded_counts.most_common():
        print(f"  {reason:35s} {count}")
        for ex in excluded_examples[reason][:3]:
            print("      ", ex)

    # Important sanity checks.
    source_names = {p.name for p in included if p.suffix.lower() == ".py"}
    must_have = [
        "43_reconcile_and_complete_mini_v2.py",
        "14_build_layer4_temporal_v2.py",
        "17_build_layer3_visibility_audit.py",
        "18_check_layer3_metadata_image_alignment.py",
        "19_verify_raw_nuscenes_visibility.py",
        "45b_generate_temporal_relation_and_decision.py",
        "46j_refine_spatial_balanced_uniqueness.py",
        "47f_refine_temporal_decision_clean_surface.py",
        "48_audit_and_freeze_question_construction.py",
        "49a2_extract_privileged_decision_evidence_autoroot.py",
        "51_rebuild_decision_observations.py",
    ]
    missing_must_have = [x for x in must_have if x not in source_names]

    # common.py or common package
    has_common_py = (root / "common.py") in included
    has_common_pkg = any(
        p.suffix.lower() == ".py"
        and len(p.relative_to(root).parts) >= 2
        and p.relative_to(root).parts[0] == "common"
        for p in included
    )
    common_ok = has_common_py or has_common_pkg

    print("\nSANITY CHECKS")
    print("  critical scripts missing:", missing_must_have)
    print("  common helper included:", common_ok)
    print("  payload under hard limit:", total_mb <= MAX_TOTAL_MB)

    manifest = {
        "project_root": str(root),
        "estimated_payload_mb": total_mb,
        "included_file_count": len(included),
        "included_by_category": dict(category_counts),
        "included_mb_by_category": {
            k: mb(v) for k, v in category_bytes.items()
        },
        "critical_scripts_missing": missing_must_have,
        "common_helper_included": common_ok,
        "pinned_status": pinned_status,
        "regression_reference_selection": regression_notes,
        "excluded_counts": dict(excluded_counts),
        "policy": {
            "include_all_python_source": True,
            "include_small_configs_docs": True,
            "include_small_methodological_state": True,
            "exclude_external_models": True,
            "exclude_nuscenes_bulk_data": True,
            "exclude_images_model_weights_caches": True,
            "include_tiny_regression_graph_samples": True,
            "scene_level_split_required_on_full_dataset": True,
        },
        "files": [
            {
                "relative_path": str(p.relative_to(root)),
                "bytes": p.stat().st_size,
                "category": meta["category"],
                "reason": meta["reason"],
            }
            for p, meta in sorted(included.items(), key=lambda kv: str(kv[0]))
        ],
    }

    preflight = root / "driveanswer_stage53c_full_methodology_precheck.json"
    preflight.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nWrote precheck:", preflight)

    if missing_must_have:
        raise SystemExit(
            "PRECHECK STOP: critical scripts are missing. Restore/locate them before packaging."
        )
    if not common_ok:
        raise SystemExit(
            "PRECHECK STOP: common.py/common package not detected; early pipeline imports depend on it."
        )
    if total_mb > MAX_TOTAL_MB:
        raise SystemExit(
            f"PRECHECK STOP: estimated payload {total_mb:.1f} MB exceeds {MAX_TOTAL_MB} MB hard limit."
        )

    if not args.write:
        print("\nPRECHECK PASS: nothing copied. Re-run with --write to create the migration bundle.")
        return

    bundle_dir = root / args.output_name
    zip_path = root / f"{args.output_name}.zip"

    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    if zip_path.exists():
        zip_path.unlink()

    (bundle_dir / "project").mkdir(parents=True)
    (bundle_dir / "migration_docs").mkdir(parents=True)

    copied_manifest = {}
    for src, meta in included.items():
        dst = copy_one(src, root, bundle_dir)
        copied_manifest[str(dst.relative_to(bundle_dir))] = {
            "bytes": dst.stat().st_size,
            "sha256": sha256(dst),
            "category": meta["category"],
            "source_relative_path": str(src.relative_to(root)),
        }

    env = environment_snapshot()
    (bundle_dir / "migration_docs" / "environment_snapshot.json").write_text(
        json.dumps(env, indent=2),
        encoding="utf-8",
    )

    # Human-readable transfer notes.
    readme = """# DriveAnswer Full-Methodology HPC Bundle

This bundle intentionally preserves the full small-code/methodological state
validated on nuScenes mini.

It intentionally excludes:
- nuScenes bulk data and camera images
- model repositories and model weights
- virtual environments
- cache directories
- large generated overlays and benchmark image packages

## On HPC

1. Unzip this bundle.
2. Download full nuScenes separately under a stable dataset root.
3. Recreate the Python environment from `migration_docs/environment_snapshot.json`.
4. Do NOT start with all scenes.
5. First run the bundled tiny regression references and one full-nuScenes scene.
6. Confirm Layer 1-3 schema, visibility/grounding behavior, and candidate counts.
7. Then run ~10 diverse full-dataset scenes.
8. Only after both checks pass, submit the full construction jobs.
9. Create few-shot/gold assignments at the nuScenes scene level before final freeze.

Older scripts are retained intentionally because they encode fixes, audits, and
schema recovery logic that may be useful for regression/debugging. Final full-data
execution should still follow the latest validated stage chain.
"""
    (bundle_dir / "migration_docs" / "README_HPC_TRANSFER.md").write_text(
        readme,
        encoding="utf-8",
    )

    final_manifest = {
        "bundle_name": args.output_name,
        "source_root": str(root),
        "file_count": len(copied_manifest),
        "files": copied_manifest,
        "precheck": manifest,
    }
    (bundle_dir / "BUNDLE_MANIFEST.json").write_text(
        json.dumps(final_manifest, indent=2),
        encoding="utf-8",
    )

    shutil.make_archive(
        str(zip_path.with_suffix("")),
        "zip",
        root_dir=bundle_dir,
    )

    print("\n=== STAGE 53C PACKAGE COMPLETE ===")
    print("folder:", bundle_dir)
    print("zip:", zip_path)
    print(f"zip size: {mb(zip_path.stat().st_size):.2f} MB")
    print("source project was not modified except for the precheck/output bundle files.")


if __name__ == "__main__":
    main()
