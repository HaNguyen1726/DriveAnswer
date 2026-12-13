#!/usr/bin/env python3

from pathlib import Path
from datetime import datetime
import re


ROOTS = [
    Path("/Users/b845s937/Desktop/nuscenes/"
         "driveanswer_world_truth_completion"),
    Path("/Users/b845s937/Desktop/nuscenes"),
]

OUTPUT = Path("temporal_graph_builder_candidates.txt")

PATTERNS = [
    (r"history_states", 15),
    (r"min_history", 12),
    (r"window_state_ids", 15),
    (r"motion_metrics", 8),
    (r"AgentTrack", 5),
    (r"AgentState", 5),
    (r"state_of", 5),
    (r"next_state", 5),
    (r"range\s*\(\s*5\s*\)", 10),
    (r"\[\s*-5\s*:", 10),
    (r"maxlen\s*=\s*5", 10),
    (r"driveanswer_stage1_v2", 6),
]

PENALTIES = [
    "inspect",
    "audit",
    "review",
    "overlay",
    "sample",
    "enrich",
    "find_",
    "13",
    "14",
]


def main():
    seen = set()
    candidates = []

    for root in ROOTS:
        if not root.exists():
            continue

        for path in root.rglob("*.py"):
            resolved = path.resolve()

            if resolved in seen:
                continue

            seen.add(resolved)

            if any(
                part in {
                    ".git",
                    "__pycache__",
                    "venv",
                    ".venv",
                    "node_modules",
                }
                for part in path.parts
            ):
                continue

            try:
                text = path.read_text(
                    encoding="utf-8",
                    errors="ignore",
                )
            except OSError:
                continue

            score = 0
            reasons = []

            for pattern, points in PATTERNS:
                if re.search(pattern, text, re.IGNORECASE):
                    score += points
                    reasons.append(pattern)

            name = path.name.lower()

            for penalty in PENALTIES:
                if penalty in name:
                    score -= 6
                    reasons.append(f"penalty:{penalty}")

            if score <= 0:
                continue

            candidates.append({
                "path": path,
                "score": score,
                "mtime": path.stat().st_mtime,
                "reasons": reasons,
            })

    candidates.sort(
        key=lambda row: (row["score"], row["mtime"]),
        reverse=True,
    )

    lines = []

    for rank, row in enumerate(candidates[:30], start=1):
        modified = datetime.fromtimestamp(
            row["mtime"]
        ).strftime("%Y-%m-%d %H:%M:%S")

        lines.append(f"{rank:2d}. {row['path']}")
        lines.append(f"    score: {row['score']}")
        lines.append(f"    modified: {modified}")
        lines.append(
            "    matched: " + ", ".join(row["reasons"])
        )
        lines.append("")

    OUTPUT.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n".join(lines))
    print(f"Saved: {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()
