#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path


DIRECT_RELATIONS = {
    "observed_in",
    "partially_observed_in",
}

# nuScenes visibility bins:
# 1 = 0-40%
# 2 = 40-60%
# 3 = 60-80%
# 4 = 80-100%
#
# These are deliberately approximate midpoint-derived occlusion priors.
SOURCE_OCCLUSION_PRIOR = {
    "1": 0.80,
    "2": 0.50,
    "3": 0.30,
    "4": 0.10,
}


def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, float(x)))


def bbox_area(b):
    if not isinstance(b, list) or len(b) != 4:
        return 0.0

    x1, y1, x2, y2 = map(float, b)

    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def intersection_area(a, b):
    if (
        not isinstance(a, list)
        or len(a) != 4
        or not isinstance(b, list)
        or len(b) != 4
    ):
        return 0.0

    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)

    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def target_overlap_fraction(target_bbox, other_bbox):
    """
    Fraction of the target's projected box covered by another projected box.

    This is NOT true pixel-level occlusion. It is a geometric overlap proxy.
    """
    area = bbox_area(target_bbox)

    if area <= 0:
        return 0.0

    return clamp(
        intersection_area(target_bbox, other_bbox) / area
    )


def distance_for_state(node):
    er = node.get("ego_relative")

    if isinstance(er, dict):
        d = er.get("distance_m")

        if isinstance(d, (int, float)) and math.isfinite(d):
            return float(d)

    return None


def size_risk(pixel_height):
    if not isinstance(pixel_height, (int, float)):
        return 0.0, None

    h = float(pixel_height)

    if h < 8:
        return 1.0, "TINY_TARGET_LT_8PX"

    if h < 14:
        return 0.85, "VERY_SMALL_TARGET_LT_14PX"

    if h < 25:
        return 0.60, "SMALL_TARGET_LT_25PX"

    if h < 40:
        return 0.30, "MODEST_TARGET_LT_40PX"

    return 0.0, None


def risk_tier(score):
    if score >= 0.75:
        return "CRITICAL"
    if score >= 0.50:
        return "HIGH"
    if score >= 0.25:
        return "MODERATE"
    return "LOW"


def augment_graph(graph):
    nodes_list = graph.get("nodes", [])
    edges = graph.get("edges", [])

    nodes = {
        n.get("id"): n
        for n in nodes_list
        if n.get("id") is not None
    }

    # Direct projected observations grouped by camera frame.
    by_frame = defaultdict(list)

    for edge in edges:
        if edge.get("relation") not in DIRECT_RELATIONS:
            continue

        source = edge.get("source")
        target = edge.get("target")

        if source not in nodes or target not in nodes:
            continue

        if nodes[target].get("node_type") != "CameraFrame":
            continue

        by_frame[target].append(edge)

    stats = Counter()

    # ------------------------------------------------------------------
    # Observation-level augmentation.
    # ------------------------------------------------------------------
    for frame_id, observations in by_frame.items():

        for edge in observations:
            state_id = edge["source"]
            state_node = nodes[state_id]

            target_bbox = edge.get("bbox_2d")
            target_distance = distance_for_state(state_node)

            foreground_overlaps = []
            all_overlaps = []
            foreground_ids = []
            overlapping_ids = []

            for other in observations:
                if other is edge:
                    continue

                other_state_id = other.get("source")

                if other_state_id == state_id:
                    continue

                other_node = nodes.get(other_state_id)

                if other_node is None:
                    continue

                overlap = target_overlap_fraction(
                    target_bbox,
                    other.get("bbox_2d"),
                )

                if overlap <= 0:
                    continue

                all_overlaps.append(overlap)

                if overlap >= 0.02:
                    overlapping_ids.append(other_state_id)

                other_distance = distance_for_state(other_node)

                # Only call it foreground if another object's 3D center
                # is closer to ego than the target.
                if (
                    target_distance is not None
                    and other_distance is not None
                    and other_distance + 0.5 < target_distance
                ):
                    foreground_overlaps.append(overlap)

                    if overlap >= 0.02:
                        foreground_ids.append(other_state_id)

            foreground_max = (
                max(foreground_overlaps)
                if foreground_overlaps
                else 0.0
            )

            foreground_sum = clamp(
                sum(foreground_overlaps)
            )

            any_overlap_max = (
                max(all_overlaps)
                if all_overlaps
                else 0.0
            )

            visibility_token = str(
                state_node.get("visibility_token", "")
            )

            source_occ = SOURCE_OCCLUSION_PRIOR.get(
                visibility_token
            )

            # Conservative combination:
            # use the stronger of dataset visibility-derived occlusion
            # and closer-box foreground-overlap proxy.
            estimated_occlusion = foreground_max

            if source_occ is not None:
                estimated_occlusion = max(
                    estimated_occlusion,
                    source_occ,
                )

            visible_fraction = edge.get(
                "visible_fraction_estimate"
            )

            if isinstance(visible_fraction, (int, float)):
                boundary_loss = clamp(
                    1.0 - float(visible_fraction)
                )
            else:
                boundary_loss = 0.0

            srisk, size_reason = size_risk(
                edge.get("pixel_height")
            )

            crowd_count = len(
                set(overlapping_ids)
            )

            foreground_count = len(
                set(foreground_ids)
            )

            crowding_risk = min(
                1.0,
                crowd_count / 5.0,
            )

            source_risk = (
                source_occ
                if source_occ is not None
                else 0.0
            )

            score = clamp(
                0.35 * source_risk
                + 0.30 * foreground_max
                + 0.15 * boundary_loss
                + 0.15 * srisk
                + 0.05 * crowding_risk
            )

            reasons = []

            if visibility_token == "1":
                reasons.append(
                    "VERY_LOW_NUSCENES_VISIBILITY"
                )
            elif visibility_token == "2":
                reasons.append(
                    "LOW_NUSCENES_VISIBILITY"
                )
            elif visibility_token == "3":
                reasons.append(
                    "MODERATE_NUSCENES_VISIBILITY"
                )

            if size_reason:
                reasons.append(size_reason)

            if edge.get("boundary_clipped"):
                reasons.append("BOUNDARY_TRUNCATED")

            if boundary_loss >= 0.40:
                reasons.append(
                    "SEVERE_BOUNDARY_TRUNCATION"
                )

            if foreground_max >= 0.50:
                reasons.append(
                    "HIGH_FOREGROUND_OVERLAP_PROXY"
                )
            elif foreground_max >= 0.20:
                reasons.append(
                    "MODERATE_FOREGROUND_OVERLAP_PROXY"
                )
            elif foreground_max >= 0.05:
                reasons.append(
                    "LOW_FOREGROUND_OVERLAP_PROXY"
                )

            if foreground_count >= 3:
                reasons.append(
                    "MULTIPLE_POSSIBLE_FOREGROUND_OCCLUDERS"
                )

            if crowd_count >= 4:
                reasons.append(
                    "VISUALLY_CROWDED_REGION"
                )

            edge["foreground_overlap_estimate"] = round(
                foreground_max,
                6,
            )

            edge["foreground_overlap_sum_capped"] = round(
                foreground_sum,
                6,
            )

            edge["any_box_overlap_max"] = round(
                any_overlap_max,
                6,
            )

            edge["foreground_crowding"] = foreground_count
            edge["crowding_overlap_count"] = crowd_count

            edge["foreground_candidate_state_ids"] = sorted(
                set(foreground_ids)
            )

            edge["overlapping_state_ids"] = sorted(
                set(overlapping_ids)
            )

            edge["source_visibility_occlusion_prior"] = (
                None
                if source_occ is None
                else round(source_occ, 6)
            )

            edge["estimated_occlusion"] = round(
                estimated_occlusion,
                6,
            )

            edge["estimated_occlusion_method"] = (
                "MAX_OF_NUSCENES_VISIBILITY_PRIOR_AND_"
                "CLOSER_PROJECTED_BOX_OVERLAP"
            )

            edge["visibility_risk_score"] = round(
                score,
                6,
            )

            edge["visibility_risk_tier"] = risk_tier(
                score
            )

            edge["visibility_risk_reasons"] = reasons

            edge["visibility_risk_review_flag"] = (
                score >= 0.50
                or foreground_max >= 0.20
                or edge.get("boundary_clipped") is True
                or visibility_token in {"1", "2"}
            )

            # Blur is intentionally NOT guessed from geometry.
            edge["blur"] = "UNKNOWN_REQUIRES_VISUAL_REVIEW"
            edge["blur_score"] = None
            edge["is_blurry"] = None

            edge["visibility_estimate_provenance"] = {
                "source_visibility":
                    "NUSCENES_VISIBILITY_TOKEN",
                "foreground_overlap":
                    "PROJECTED_2D_BOX_OVERLAP_WITH_CLOSER_3D_AGENT",
                "blur":
                    "NOT_AUTOMATICALLY_INFERRED",
                "note":
                    "Occlusion is a heuristic evidence-triage estimate, "
                    "not pixel-level ground truth.",
            }

            stats[
                f"risk_{edge['visibility_risk_tier']}"
            ] += 1

            if foreground_max >= 0.20:
                stats["foreground_overlap_ge_0.20"] += 1

            if crowd_count >= 4:
                stats["crowded_region"] += 1

    # ------------------------------------------------------------------
    # Aggregate observation-level risk onto AgentState nodes.
    # This is summary metadata only.
    # ------------------------------------------------------------------
    per_state = defaultdict(list)

    for edge in edges:
        if edge.get("relation") not in DIRECT_RELATIONS:
            continue

        if "visibility_risk_score" not in edge:
            continue

        per_state[edge["source"]].append(edge)

    tier_rank = {
        "LOW": 0,
        "MODERATE": 1,
        "HIGH": 2,
        "CRITICAL": 3,
    }

    for state_id, obs in per_state.items():
        node = nodes.get(state_id)

        if node is None:
            continue

        scores = [
            float(e["visibility_risk_score"])
            for e in obs
        ]

        reasons = sorted({
            reason
            for e in obs
            for reason in e.get(
                "visibility_risk_reasons",
                []
            )
        })

        worst = max(
            obs,
            key=lambda e: tier_rank.get(
                e.get("visibility_risk_tier"),
                -1,
            ),
        )

        best = min(
            obs,
            key=lambda e: float(
                e.get("visibility_risk_score", 1.0)
            ),
        )

        node["visibility_risk_profile"] = {
            "num_direct_observations": len(obs),
            "worst_score": round(max(scores), 6),
            "best_score": round(min(scores), 6),
            "mean_score": round(
                sum(scores) / len(scores),
                6,
            ),
            "worst_tier":
                worst.get("visibility_risk_tier"),
            "best_tier":
                best.get("visibility_risk_tier"),
            "review_flag":
                any(
                    e.get("visibility_risk_review_flag")
                    for e in obs
                ),
            "reasons": reasons,
            "blur_status":
                "UNKNOWN_REQUIRES_VISUAL_REVIEW",
        }

    graph["layer3_visibility_extension"] = {
        "version": "visibility_extension_v1",
        "status": "PILOT",
        "occlusion_is_proxy": True,
        "blur_is_not_automatically_inferred": True,
        "source_graph_preserved": True,
    }

    return stats


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--graphs-dir",
        type=Path,
        required=True,
    )

    ap.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    args = ap.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    totals = Counter()
    count = 0

    for src in sorted(args.graphs_dir.glob("*.json")):
        graph = json.loads(src.read_text())

        stats = augment_graph(graph)

        totals.update(stats)

        dst = args.output_dir / src.name

        dst.write_text(
            json.dumps(
                graph,
                indent=2,
            )
        )

        count += 1

        if count % 50 == 0:
            print(
                f"augmented {count} graphs",
                flush=True,
            )

    summary = {
        "graphs_augmented": count,
        "statistics": dict(totals),
        "source_dir": str(args.graphs_dir),
        "output_dir": str(args.output_dir),
        "important_note":
            "estimated_occlusion is a geometric proxy; "
            "blur remains unknown pending visual review.",
    }

    (
        args.output_dir.parent
        / "visibility_augmentation_summary.json"
    ).write_text(
        json.dumps(summary, indent=2)
    )

    print()
    print("DONE")
    print("graphs:", count)

    for k, v in sorted(totals.items()):
        print(f"{k:35s} {v}")

    print(
        "\noutput:",
        args.output_dir,
    )


if __name__ == "__main__":
    main()
