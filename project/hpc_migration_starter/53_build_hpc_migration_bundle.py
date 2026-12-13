#!/usr/bin/env python3
"""
53_build_hpc_migration_bundle.py

Run this on the LOCAL DriveAnswer project before moving to HPC.

Default behavior is PRELIGHT ONLY:
- inspect the actual project tree
- locate known authoritative scripts
- discover likely core graph/L1-L3/candidate scripts
- list small calibration/review artifacts
- flag missing known scripts
- write nothing

Use --write only after reviewing the preflight.

The output ZIP contains code/config/small validation metadata only.
It intentionally excludes nuScenes images, venvs, model weights, giant outputs,
overlays, caches and old reconciliation directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

KNOWN = [
    "43_reconcile_and_complete_mini_v2.py",
    "46j_refine_spatial_balanced_uniqueness.py",
    "47f_refine_temporal_decision_clean_surface.py",
    "48_audit_and_freeze_question_construction.py",
    "49a2_extract_privileged_decision_evidence_autoroot.py",
    "49b_audit_decision_conflict_signals.py",
    "49c_propose_decision_labels.py",
    "49d_build_decision_human_review.py",
    "50_benchmark_stage48_temporal_zero_shot.py",
    "51_rebuild_decision_observations.py",
    "51b_inspect_decision_observation_packages.py",
    "51c_smoke_test_decision_qwen.py",
]

# We do not assume exact historical filenames for the core graph pipeline.
# These terms are used only to surface candidates for human confirmation.
DISCOVERY_TERMS = [
    "graph", "layer1", "layer_1", "layer2", "layer_2", "layer3", "layer_3",
    "world_truth", "projection", "cross_view", "temporal", "eligibility",
    "candidate", "grounding", "map", "nuscenes"
]

SMALL_ARTIFACTS = [
    "driveanswer_stage48_question_freeze",
    "driveanswer_stage49a_decision_evidence",
    "driveanswer_stage51_decision_observations/stage51_summary.json",
    "driveanswer_mini_reconciled_v4/reconciliation_summary.json",
    "driveanswer_stage52i0_scene_coverage_audit.json",
]

EXCLUDE_PARTS = {
    ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".venv", "venv",
    "node_modules", "checkpoints", "models", "weights", "cache", "caches",
}
EXCLUDE_NAME_PATTERNS = [
    re.compile(r"\.(jpg|jpeg|png|webp|mp4|avi|mov)$", re.I),
    re.compile(r"\.(pt|pth|ckpt|safetensors|bin)$", re.I),
]
MAX_SINGLE_FILE_MB = 25

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def excluded(path: Path) -> bool:
    if any(part in EXCLUDE_PARTS for part in path.parts):
        return True
    if any(p.search(path.name) for p in EXCLUDE_NAME_PATTERNS):
        return True
    try:
        if path.is_file() and path.stat().st_size > MAX_SINGLE_FILE_MB * 1024 * 1024:
            return True
    except FileNotFoundError:
        return True
    return False

def find_exact(root: Path, name: str):
    hits = [p for p in root.rglob(name) if p.is_file() and not excluded(p)]
    return sorted(hits)

def discover_core(root: Path):
    hits = []
    for p in root.rglob("*.py"):
        if excluded(p):
            continue
        low = p.name.lower()
        score = sum(term in low for term in DISCOVERY_TERMS)
        if score >= 1:
            hits.append((score, p))
    hits.sort(key=lambda x: (-x[0], str(x[1])))
    return hits

def safe_copy(src: Path, dst_root: Path, project_root: Path):
    rel = src.relative_to(project_root)
    dst = dst_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return rel

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Desktop/nuscenes/driveanswer_world_truth_completion",
    )
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--include-discovered", action="store_true",
                    help="With --write, include discovered core .py candidates after review.")
    args = ap.parse_args()

    root = args.root.expanduser().resolve()
    if not root.exists():
        raise SystemExit(f"Project root not found: {root}")

    exact = {}
    missing = []
    ambiguous = []
    for name in KNOWN:
        hits = find_exact(root, name)
        exact[name] = [str(p) for p in hits]
        if not hits:
            missing.append(name)
        elif len(hits) > 1:
            ambiguous.append(name)

    discovered = discover_core(root)

    print("=== DRIVEANSWER HPC MIGRATION PREFLIGHT ===")
    print("project root:", root)
    print("\nKNOWN AUTHORITATIVE FILES")
    for name in KNOWN:
        hits = exact[name]
        print(f"  {name}: {len(hits)}")
        for h in hits:
            print("    ", h)

    print("\nMISSING KNOWN FILES:", len(missing))
    for x in missing:
        print("  ", x)

    print("\nAMBIGUOUS KNOWN FILES:", len(ambiguous))
    for x in ambiguous:
        print("  ", x)

    print("\nDISCOVERED CORE-PIPELINE CANDIDATES")
    for score, p in discovered[:80]:
        print(f"  score={score:02d} {p.relative_to(root)}")

    print("\nSMALL VALIDATION/CALIBRATION ARTIFACTS")
    artifact_hits = []
    for rel in SMALL_ARTIFACTS:
        p = root / rel
        print(" ", rel, "FOUND" if p.exists() else "missing")
        if p.exists():
            artifact_hits.append(p)

    preflight = {
        "project_root": str(root),
        "known": exact,
        "missing_known": missing,
        "ambiguous_known": ambiguous,
        "discovered_core_candidates": [
            {"score": s, "path": str(p.relative_to(root))}
            for s, p in discovered[:200]
        ],
        "small_artifacts": [
            str(p.relative_to(root)) for p in artifact_hits
        ],
        "policy": {
            "preflight_first": True,
            "dataset_excluded": True,
            "images_excluded": True,
            "model_weights_excluded": True,
            "max_single_file_mb": MAX_SINGLE_FILE_MB,
        },
    }

    preflight_path = root / "driveanswer_hpc_migration_preflight.json"
    preflight_path.write_text(json.dumps(preflight, indent=2), encoding="utf-8")
    print("\nWrote preflight:", preflight_path)

    if not args.write:
        print("PRECHECK COMPLETE: nothing packaged. Review discovered core files, then rerun with --write.")
        return

    if ambiguous:
        raise SystemExit("Refusing to package while known authoritative filenames are ambiguous.")

    out = root / "driveanswer_hpc_migration_bundle"
    if out.exists():
        shutil.rmtree(out)
    (out / "project").mkdir(parents=True)
    (out / "mini_validation").mkdir(parents=True)
    (out / "docs").mkdir(parents=True)

    copied = []

    for name, hits in exact.items():
        if len(hits) == 1:
            rel = safe_copy(Path(hits[0]), out / "project", root)
            copied.append(str(Path("project") / rel))

    if args.include_discovered:
        for _, p in discovered:
            rel = safe_copy(p, out / "project", root)
            entry = str(Path("project") / rel)
            if entry not in copied:
                copied.append(entry)

    # Copy small validation artifacts conservatively.
    for p in artifact_hits:
        if p.is_file():
            if not excluded(p):
                rel = p.relative_to(root)
                dst = out / "mini_validation" / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
                copied.append(str(Path("mini_validation") / rel))
        elif p.is_dir():
            for f in p.rglob("*"):
                if f.is_file() and not excluded(f):
                    rel = f.relative_to(root)
                    dst = out / "mini_validation" / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dst)
                    copied.append(str(Path("mini_validation") / rel))

    # Freeze environment metadata, but not the environment itself.
    try:
        freeze = subprocess.check_output(
            ["python", "-m", "pip", "freeze"],
            text=True,
            stderr=subprocess.STDOUT,
        )
        (out / "docs" / "pip_freeze_local.txt").write_text(freeze, encoding="utf-8")
    except Exception as e:
        (out / "docs" / "pip_freeze_error.txt").write_text(repr(e), encoding="utf-8")

    # Bundle manifest with checksums.
    checksums = {}
    for f in out.rglob("*"):
        if f.is_file():
            checksums[str(f.relative_to(out))] = {
                "bytes": f.stat().st_size,
                "sha256": sha256(f),
            }

    manifest = {
        "source_project_root": str(root),
        "files": checksums,
        "known_missing_at_pack_time": missing,
        "discovered_core_included": bool(args.include_discovered),
        "notes": [
            "nuScenes dataset is intentionally excluded.",
            "Model weights/checkpoints are intentionally excluded.",
            "Mini outputs are validation references, not full-data construction inputs.",
            "Final full-data split must be scene-disjoint before few-shot/gold freeze.",
        ],
    }
    (out / "BUNDLE_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Zip.
    zip_path = root / "DriveAnswer_HPC_Migration_Bundle.zip"
    if zip_path.exists():
        zip_path.unlink()
    shutil.make_archive(str(zip_path.with_suffix("")), "zip", root_dir=out)

    print("\n=== PACKAGE COMPLETE ===")
    print("folder:", out)
    print("zip:", zip_path)
    print("files:", len(checksums))
    print("NOTE: review BUNDLE_MANIFEST.json before transfer.")

if __name__ == "__main__":
    main()
