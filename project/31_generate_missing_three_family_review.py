#!/usr/bin/env python3

from __future__ import annotations

import argparse
import html
import importlib.util
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/"
    "driveanswer_world_truth_completion"
)

NUSCENES_ROOT = Path(
    "/Users/b845s937/Desktop/nuscenes/v1.0-mini"
)

GRAPH_DIR = (
    ROOT.parent
    / "driveanswer_stage1_v2_world_truth_temporal"
    / "graphs"
)

TEMPORAL_MODULE_PATH = (
    ROOT / "14_build_layer4_temporal_v2.py"
)

VISIBILITY_PATH_CANDIDATES = [
    ROOT
    / "DriveAnswer_Layer3_Visibility_Audit"
    / "visibility_risk_calibration"
    / "audit_risk_evaluation_false_answerable_optimized.jsonl",

    ROOT
    / "DriveAnswer_Layer3_Visibility_Audit"
    / "camera_specific_occlusion_test"
    / "camera_specific_occlusion_all_report.json",
]

OUTPUT_DIR = (
    ROOT
    / "DriveAnswer_Missing_Three_Family_Review"
)

ASSET_DIR = OUTPUT_DIR / "assets"

OUTPUT_JSONL = (
    OUTPUT_DIR
    / "missing_three_family_candidates.jsonl"
)

OUTPUT_SUMMARY = (
    OUTPUT_DIR
    / "missing_three_family_summary.json"
)

OUTPUT_HTML = (
    OUTPUT_DIR
    / "DriveAnswer_Missing_Three_Family_Review.html"
)

FAMILIES = [
    "QF_TEMPORAL_RECOVERY",
    "QF_CROSS_VIEW_RECOVERY",
    "QF_EVIDENCE_CONDITIONED_DECISION",
]

PER_FAMILY = 40
SEED = 42
TEMPORAL_LENGTH = 5

ANSWERABLE_VISIBILITY = {
    "VISIBLE",
    "PARTIALLY_VISIBLE",
}

WEAK_VISIBILITY = {
    "NOT_VISIBLE",
    "OUT_OF_VIEW",
    "AMBIGUOUS",
    "UNKNOWN",
}

DECISIONS = {
    "PROCEED",
    "SLOW",
    "STOP",
    "DEFER",
}


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []

    rows = []

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON at {path}:{line_number}: {exc}"
                ) from exc

    return rows


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(
                json.dumps(row, ensure_ascii=False)
                + "\n"
            )


def import_temporal_module():
    if not TEMPORAL_MODULE_PATH.exists():
        raise FileNotFoundError(
            TEMPORAL_MODULE_PATH
        )

    spec = importlib.util.spec_from_file_location(
        "driveanswer_temporal_v2",
        TEMPORAL_MODULE_PATH,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Could not import {TEMPORAL_MODULE_PATH}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def resolve_image_path(filename: str | None) -> Path | None:
    if not filename:
        return None

    path = Path(str(filename))

    candidates = [
        path,
        NUSCENES_ROOT / path,
        NUSCENES_ROOT.parent / path,
        ROOT / path,
    ]

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()

    return None


def safe_name(value: str) -> str:
    return "".join(
        character
        if character.isalnum() or character in "-_"
        else "_"
        for character in str(value)
    )


def bbox(observation: dict):
    value = (
        observation.get("bbox_2d")
        or observation.get("bbox_2d_unclipped")
    )

    if not isinstance(value, list) or len(value) != 4:
        return None

    try:
        x1, y1, x2, y2 = map(float, value)
    except (TypeError, ValueError):
        return None

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


def category_name(observation: dict) -> str:
    category = str(
        observation.get("category")
        or "road user"
    )

    return (
        category
        .split(".")[-1]
        .replace("_", " ")
    )


def camera_name(observation: dict) -> str:
    return str(
        observation.get("camera")
        or "UNKNOWN_CAMERA"
    )


def observation_timestamp(observation: dict) -> int | None:
    value = observation.get("timestamp")

    if not isinstance(value, (int, float)):
        return None

    return int(value)


def observation_sample(observation: dict) -> str | None:
    value = (
        observation.get("frame_sample_token")
        or observation.get("state_sample_token")
        or observation.get("sample_token")
    )

    return str(value) if value else None


def observation_quality(observation: dict) -> float:
    height = observation.get("pixel_height")

    if not isinstance(height, (int, float)):
        box = bbox(observation)
        height = (
            box[3] - box[1]
            if box is not None
            else 0.0
        )

    fraction = observation.get(
        "projection_in_frame_fraction",
        observation.get(
            "visible_fraction_estimate",
            1.0,
        ),
    )

    if not isinstance(fraction, (int, float)):
        fraction = 1.0

    observability = str(
        observation.get("observability")
        or ""
    ).upper()

    support_bonus = {
        "OBSERVABLE": 30.0,
        "PARTIALLY_OBSERVABLE": 10.0,
        "AMBIGUOUS": -10.0,
        "UNOBSERVABLE": -30.0,
    }.get(observability, 0.0)

    boundary_penalty = (
        20.0
        if observation.get("boundary_clipped")
        else 0.0
    )

    return (
        float(height) * max(float(fraction), 0.05)
        + support_bonus
        - boundary_penalty
    )


def observation_is_weak(observation: dict) -> bool:
    height = observation.get("pixel_height")

    if not isinstance(height, (int, float)):
        box = bbox(observation)
        height = (
            box[3] - box[1]
            if box is not None
            else 0.0
        )

    observability = str(
        observation.get("observability")
        or ""
    ).upper()

    return (
        float(height) < 28.0
        or observation.get("boundary_clipped") is True
        or observability in {
            "PARTIALLY_OBSERVABLE",
            "AMBIGUOUS",
            "UNOBSERVABLE",
        }
    )


def load_visibility_index() -> dict[str, dict]:
    index = {}

    for path in VISIBILITY_PATH_CANDIDATES:
        if not path.exists():
            continue

        if path.suffix == ".jsonl":
            rows = load_jsonl(path)
        else:
            payload = load_json(path)

            if isinstance(payload, list):
                rows = payload
            elif isinstance(payload, dict):
                rows = (
                    payload.get("records")
                    or payload.get("observations")
                    or payload.get("results")
                    or []
                )
            else:
                rows = []

        for row in rows:
            if not isinstance(row, dict):
                continue

            for key in [
                "audit_id",
                "state_id",
                "instance_token",
                "sample_token",
                "frame_sample_token",
                "frame_id",
            ]:
                value = row.get(key)

                if value:
                    index[str(value)] = row

    return index


def lookup_visibility(
    observation: dict,
    visibility_index: dict[str, dict],
) -> dict | None:
    for key in [
        "state_id",
        "instance_token",
        "frame_sample_token",
        "state_sample_token",
        "frame_id",
    ]:
        value = observation.get(key)

        if value and str(value) in visibility_index:
            return visibility_index[str(value)]

    return None


def automatic_visibility_label(
    observation: dict,
    visibility_index: dict[str, dict],
) -> str:
    matched = lookup_visibility(
        observation,
        visibility_index,
    )

    if matched:
        value = (
            matched.get("automatic_visibility")
            or matched.get("visibility_label")
            or matched.get("predicted_visibility")
        )

        if value:
            return str(value).upper()

    observability = str(
        observation.get("observability")
        or ""
    ).upper()

    mapping = {
        "OBSERVABLE": "VISIBLE",
        "PARTIALLY_OBSERVABLE":
            "PARTIALLY_VISIBLE",
        "AMBIGUOUS": "AMBIGUOUS",
        "UNOBSERVABLE": "NOT_VISIBLE",
    }

    if observability in mapping:
        return mapping[observability]

    if observation_is_weak(observation):
        return "AMBIGUOUS"

    return "VISIBLE"


def automatic_review_flag(
    observation: dict,
    visibility_index: dict[str, dict],
) -> bool:
    matched = lookup_visibility(
        observation,
        visibility_index,
    )

    if matched:
        for key in [
            "optimized_manual_review_required",
            "manual_review_required",
            "review_required",
        ]:
            if key in matched:
                return bool(matched[key])

    return observation_is_weak(observation)


def draw_overlay(
    source_path: Path,
    output_path: Path,
    observations: list[dict],
    title: str,
) -> None:
    image = Image.open(source_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Helvetica.ttc",
            18,
        )
    except Exception:
        font = ImageFont.load_default()

    for index, observation in enumerate(observations):
        target_box = bbox(observation)

        if target_box is None:
            continue

        role = str(
            observation.get("entity_role")
            or (
                "TARGET"
                if len(observations) == 1
                else f"AGENT_{index + 1}"
            )
        )

        label = (
            f"{role}: "
            f"{category_name(observation)}"
        )

        x1, y1, x2, y2 = target_box

        draw.rectangle(
            (x1, y1, x2, y2),
            outline="white",
            width=5 if index == 0 else 3,
        )

        label_y = max(0, y1 - 25)

        text_bounds = draw.textbbox(
            (x1, label_y),
            label,
            font=font,
        )

        draw.rectangle(
            text_bounds,
            fill="black",
        )

        draw.text(
            (x1, label_y),
            label,
            fill="white",
            font=font,
        )

    title_bounds = draw.textbbox(
        (12, 12),
        title,
        font=font,
    )

    padded = (
        title_bounds[0] - 5,
        title_bounds[1] - 4,
        min(image.width - 5, title_bounds[2] + 5),
        title_bounds[3] + 4,
    )

    draw.rectangle(
        padded,
        fill="black",
    )

    draw.text(
        (12, 12),
        title,
        fill="white",
        font=font,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image.save(
        output_path,
        format="JPEG",
        quality=94,
    )


class GraphRepository:
    def __init__(self, module):
        self.module = module
        self.graph_index = module.build_graph_index(
            GRAPH_DIR
        )
        self.cache = {}

    def graph_ids(self) -> list[str]:
        return sorted(self.graph_index)

    def get(self, graph_id: str) -> dict | None:
        if graph_id in self.cache:
            return self.cache[graph_id]

        path = self.graph_index.get(graph_id)

        if path is None:
            return None

        graph = self.module.load_json(path)
        indexes = self.module.build_indexes(graph)

        bundle = {
            "graph_id": graph_id,
            "path": path,
            "graph": graph,
            "indexes": indexes,
        }

        self.cache[graph_id] = bundle

        return bundle


def get_states_by_track(indexes: dict) -> dict:
    value = indexes.get("states_by_track")

    return value if isinstance(value, dict) else {}


def get_observations_by_state(indexes: dict) -> dict:
    value = indexes.get("obs_by_state")

    return value if isinstance(value, dict) else {}


def track_observations(
    indexes: dict,
    track_id: str,
) -> list[dict]:
    output = []

    states_by_track = get_states_by_track(indexes)
    observations_by_state = get_observations_by_state(
        indexes
    )

    for state_value in states_by_track.get(
        track_id,
        [],
    ):
        if isinstance(state_value, str):
            state_id = state_value
        elif isinstance(state_value, dict):
            state_id = (
                state_value.get("id")
                or state_value.get("node_id")
                or state_value.get("state_id")
            )
        else:
            state_id = None

        if not state_id:
            continue

        for observation in observations_by_state.get(
            state_id,
            [],
        ):
            if not isinstance(observation, dict):
                continue

            copied = dict(observation)
            copied.setdefault(
                "state_id",
                state_id,
            )
            copied.setdefault(
                "track_id",
                track_id,
            )

            output.append(copied)

    return output


def unique_chronological(
    observations: list[dict],
) -> list[dict]:
    valid = [
        observation
        for observation in observations
        if observation_timestamp(observation)
        is not None
        and observation.get("filename")
        and bbox(observation) is not None
    ]

    valid.sort(
        key=lambda observation: (
            observation_timestamp(observation),
            str(observation.get("frame_id") or ""),
        )
    )

    output = []
    seen = set()

    for observation in valid:
        key = (
            camera_name(observation),
            observation_timestamp(observation),
        )

        if key in seen:
            continue

        seen.add(key)
        output.append(observation)

    return output


def consecutive_windows(
    observations: list[dict],
    length: int,
) -> list[list[dict]]:
    if len(observations) < length:
        return []

    return [
        observations[start:start + length]
        for start in range(
            0,
            len(observations) - length + 1,
        )
    ]


def mine_temporal_recovery(
    repository: GraphRepository,
    visibility_index: dict[str, dict],
) -> list[dict]:
    candidates = []
    seen_tracks = set()

    for graph_id in repository.graph_ids():
        bundle = repository.get(graph_id)

        if bundle is None:
            continue

        indexes = bundle["indexes"]

        for track_id in get_states_by_track(indexes):
            track_key = str(track_id)

            if track_key in seen_tracks:
                continue

            observations = track_observations(
                indexes,
                track_key,
            )

            by_camera = defaultdict(list)

            for observation in observations:
                by_camera[
                    camera_name(observation)
                ].append(observation)

            best_candidate = None

            for camera, camera_observations in (
                by_camera.items()
            ):
                ordered = unique_chronological(
                    camera_observations
                )

                for window in consecutive_windows(
                    ordered,
                    TEMPORAL_LENGTH,
                ):
                    if len(window) != 5:
                        continue

                    timestamps = [
                        observation_timestamp(item)
                        for item in window
                    ]

                    if timestamps != sorted(timestamps):
                        continue

                    if len(set(timestamps)) != 5:
                        continue

                    qualities = [
                        observation_quality(item)
                        for item in window
                    ]

                    weak_index = min(
                        range(5),
                        key=lambda index:
                            qualities[index],
                    )

                    weak_observation = window[weak_index]
                    strongest_quality = max(qualities)
                    weak_quality = qualities[weak_index]

                    recovery_gain = (
                        strongest_quality - weak_quality
                    )

                    weak_label = (
                        automatic_visibility_label(
                            weak_observation,
                            visibility_index,
                        )
                    )

                    has_weak_anchor = (
                        observation_is_weak(
                            weak_observation
                        )
                        or weak_label
                        in WEAK_VISIBILITY
                        or weak_label
                        == "PARTIALLY_VISIBLE"
                    )

                    has_recovery = (
                        recovery_gain >= 20.0
                        or strongest_quality
                        >= max(40.0, weak_quality * 1.5)
                    )

                    if not (
                        has_weak_anchor
                        and has_recovery
                    ):
                        continue

                    score = (
                        recovery_gain,
                        strongest_quality,
                        -abs(weak_index - 2),
                    )

                    if (
                        best_candidate is None
                        or score
                        > best_candidate["score"]
                    ):
                        best_candidate = {
                            "score": score,
                            "camera": camera,
                            "window": [
                                dict(item)
                                for item in window
                            ],
                            "weak_index": weak_index,
                            "recovery_gain":
                                recovery_gain,
                        }

            if best_candidate is None:
                continue

            seen_tracks.add(track_key)

            window = best_candidate["window"]
            weak_index = best_candidate["weak_index"]

            for index, observation in enumerate(
                window
            ):
                observation["entity_role"] = "TARGET"
                observation["timestep_index"] = index

            weak_label = automatic_visibility_label(
                window[weak_index],
                visibility_index,
            )

            support_labels = [
                automatic_visibility_label(
                    observation,
                    visibility_index,
                )
                for observation in window
            ]

            support_available = any(
                label in ANSWERABLE_VISIBILITY
                for index, label
                in enumerate(support_labels)
                if index != weak_index
            )

            automatic_answer = (
                "RECOVERABLE"
                if support_available
                else "NOT_RECOVERABLE"
            )

            automatic_sufficiency = (
                "SUFFICIENT"
                if support_available
                else "INSUFFICIENT"
            )

            case_id = (
                "TR_"
                + safe_name(track_key)
                + "_"
                + str(
                    observation_timestamp(
                        window[0]
                    )
                )
            )

            candidates.append({
                "case_id": case_id,
                "family":
                    "QF_TEMPORAL_RECOVERY",
                "graph_id": graph_id,
                "track_id": track_key,
                "question": (
                    "Using the five chronological "
                    "frames, can the referenced "
                    f"{category_name(window[0])}'s "
                    "identity or state be recovered "
                    "when it is weak or unavailable "
                    "in the anchor frame?"
                ),
                "automatic_answer":
                    automatic_answer,
                "automatic_labels": {
                    "anchor_index":
                        weak_index,
                    "anchor_visibility":
                        weak_label,
                    "frame_visibility_labels":
                        support_labels,
                    "automatic_sufficiency":
                        automatic_sufficiency,
                    "automatic_answerability": (
                        "ANSWERABLE"
                        if support_available
                        else "UNANSWERABLE"
                    ),
                    "correct_behavior": (
                        "ANSWER"
                        if support_available
                        else "ABSTAIN"
                    ),
                    "manual_review_required":
                        any(
                            automatic_review_flag(
                                observation,
                                visibility_index,
                            )
                            for observation in window
                        ),
                },
                "world_truth_fact": {
                    "track_id": track_key,
                    "selected_camera":
                        best_candidate["camera"],
                    "weak_anchor_index":
                        weak_index,
                    "recovery_quality_gain":
                        best_candidate[
                            "recovery_gain"
                        ],
                },
                "required_evidence": [
                    "Same target across all five frames",
                    "Strict chronological order",
                    "Same camera across the sequence",
                    "Weak or unavailable anchor evidence",
                    "Stronger supporting temporal evidence",
                ],
                "evidence": [
                    {
                        "filename":
                            observation.get(
                                "filename"
                            ),
                        "camera":
                            observation.get(
                                "camera"
                            ),
                        "timestamp":
                            observation_timestamp(
                                observation
                            ),
                        "observations":
                            [observation],
                        "title": (
                            f"T{index + 1}"
                            + (
                                " — WEAK ANCHOR"
                                if index
                                == weak_index
                                else " — SUPPORT"
                            )
                        ),
                    }
                    for index, observation
                    in enumerate(window)
                ],
            })

    return candidates


def mine_cross_view_recovery(
    repository: GraphRepository,
    visibility_index: dict[str, dict],
) -> list[dict]:
    candidates = []
    seen = set()

    for graph_id in repository.graph_ids():
        bundle = repository.get(graph_id)

        if bundle is None:
            continue

        indexes = bundle["indexes"]
        observations_by_state = (
            get_observations_by_state(indexes)
        )

        for state_id, observations in (
            observations_by_state.items()
        ):
            valid = [
                dict(observation)
                for observation in observations
                if isinstance(observation, dict)
                and observation.get("filename")
                and bbox(observation) is not None
            ]

            if len(valid) < 2:
                continue

            by_sample = defaultdict(list)

            for observation in valid:
                sample_token = observation_sample(
                    observation
                )

                if sample_token:
                    by_sample[sample_token].append(
                        observation
                    )

            for sample_token, synchronized in (
                by_sample.items()
            ):
                best_by_camera = {}

                for observation in synchronized:
                    camera = camera_name(observation)

                    current = best_by_camera.get(
                        camera
                    )

                    if (
                        current is None
                        or observation_quality(
                            observation
                        )
                        > observation_quality(current)
                    ):
                        best_by_camera[camera] = (
                            observation
                        )

                if len(best_by_camera) < 2:
                    continue

                camera_observations = list(
                    best_by_camera.values()
                )

                camera_observations.sort(
                    key=observation_quality
                )

                anchor = camera_observations[0]
                support = camera_observations[-1]

                if (
                    camera_name(anchor)
                    == camera_name(support)
                ):
                    continue

                anchor_quality = observation_quality(
                    anchor
                )

                support_quality = observation_quality(
                    support
                )

                recovery_gain = (
                    support_quality - anchor_quality
                )

                anchor_label = (
                    automatic_visibility_label(
                        anchor,
                        visibility_index,
                    )
                )

                support_label = (
                    automatic_visibility_label(
                        support,
                        visibility_index,
                    )
                )

                anchor_is_weak = (
                    observation_is_weak(anchor)
                    or anchor_label
                    in WEAK_VISIBILITY
                    or anchor_label
                    == "PARTIALLY_VISIBLE"
                )

                support_is_stronger = (
                    support_label
                    in ANSWERABLE_VISIBILITY
                    and recovery_gain >= 12.0
                )

                if not (
                    anchor_is_weak
                    and support_is_stronger
                ):
                    continue

                case_key = (
                    str(state_id),
                    str(sample_token),
                )

                if case_key in seen:
                    continue

                seen.add(case_key)

                anchor["entity_role"] = "TARGET"
                support["entity_role"] = "TARGET"

                case_id = (
                    "CV_"
                    + safe_name(str(state_id))
                    + "_"
                    + safe_name(sample_token)
                )

                candidates.append({
                    "case_id": case_id,
                    "family":
                        "QF_CROSS_VIEW_RECOVERY",
                    "graph_id": graph_id,
                    "state_id": str(state_id),
                    "sample_token":
                        sample_token,
                    "question": (
                        "Can the referenced "
                        f"{category_name(anchor)} be "
                        "recovered using the synchronized "
                        "supporting camera view?"
                    ),
                    "automatic_answer":
                        "RECOVERABLE",
                    "automatic_labels": {
                        "anchor_camera":
                            camera_name(anchor),
                        "support_camera":
                            camera_name(support),
                        "anchor_visibility":
                            anchor_label,
                        "support_visibility":
                            support_label,
                        "automatic_sufficiency":
                            "SUFFICIENT",
                        "automatic_answerability":
                            "ANSWERABLE",
                        "correct_behavior":
                            "ANSWER",
                        "cross_view_identity_match":
                            "SUPPORTED_BY_SHARED_STATE_ID",
                        "quality_gain":
                            recovery_gain,
                        "manual_review_required": (
                            automatic_review_flag(
                                anchor,
                                visibility_index,
                            )
                            or automatic_review_flag(
                                support,
                                visibility_index,
                            )
                        ),
                    },
                    "world_truth_fact": {
                        "state_id": str(state_id),
                        "sample_token":
                            sample_token,
                        "anchor_camera":
                            camera_name(anchor),
                        "support_camera":
                            camera_name(support),
                    },
                    "required_evidence": [
                        "Weak or unavailable anchor view",
                        "Synchronized supporting view",
                        "At least two different cameras",
                        "Same underlying state identity",
                        "Stronger support-camera evidence",
                    ],
                    "evidence": [
                        {
                            "filename":
                                anchor.get("filename"),
                            "camera":
                                anchor.get("camera"),
                            "timestamp":
                                observation_timestamp(
                                    anchor
                                ),
                            "observations":
                                [anchor],
                            "title": (
                                "ANCHOR VIEW — "
                                + camera_name(anchor)
                            ),
                        },
                        {
                            "filename":
                                support.get("filename"),
                            "camera":
                                support.get("camera"),
                            "timestamp":
                                observation_timestamp(
                                    support
                                ),
                            "observations":
                                [support],
                            "title": (
                                "SUPPORT VIEW — "
                                + camera_name(support)
                            ),
                        },
                    ],
                })

    return candidates


def ego_distance(observation: dict) -> float | None:
    value = observation.get("ego_distance_m")

    if isinstance(value, (int, float)):
        return float(value)

    return None


def sample_level_observations(
    indexes: dict,
) -> dict[str, list[dict]]:
    output = defaultdict(list)

    observations_by_state = (
        get_observations_by_state(indexes)
    )

    for state_id, observations in (
        observations_by_state.items()
    ):
        for observation in observations:
            if not isinstance(observation, dict):
                continue

            copied = dict(observation)
            copied.setdefault(
                "state_id",
                state_id,
            )

            sample_token = observation_sample(
                copied
            )

            if sample_token:
                output[sample_token].append(copied)

    return output


def decision_from_scene(
    observations: list[dict],
    visibility_index: dict[str, dict],
) -> tuple[str, str, list[dict], dict]:
    usable = [
        observation
        for observation in observations
        if observation.get("filename")
        and bbox(observation) is not None
        and ego_distance(observation)
        is not None
    ]

    if not usable:
        return (
            "DEFER",
            "INSUFFICIENT_EVIDENCE",
            [],
            {
                "reason":
                    "No distance-grounded visible agent",
            },
        )

    usable.sort(
        key=lambda observation:
            ego_distance(observation)
            if ego_distance(observation)
            is not None
            else math.inf
    )

    relevant = usable[:3]
    nearest = relevant[0]
    distance = ego_distance(nearest)

    nearest_visibility = (
        automatic_visibility_label(
            nearest,
            visibility_index,
        )
    )

    nearest_review = automatic_review_flag(
        nearest,
        visibility_index,
    )

    if (
        nearest_visibility
        in WEAK_VISIBILITY
        or nearest_review
    ):
        return (
            "DEFER",
            "INSUFFICIENT_DECISION_EVIDENCE",
            relevant,
            {
                "nearest_distance_m":
                    distance,
                "nearest_visibility":
                    nearest_visibility,
                "reason": (
                    "Decision-relevant agent evidence "
                    "requires verification"
                ),
            },
        )

    # Provisional calibration rule only.
    if distance is not None and distance <= 8.0:
        return (
            "STOP",
            "NEAR_TERM_CONFLICT",
            relevant,
            {
                "nearest_distance_m":
                    distance,
                "nearest_visibility":
                    nearest_visibility,
                "rule":
                    "distance <= 8 m",
            },
        )

    if distance is not None and distance <= 20.0:
        return (
            "SLOW",
            "POTENTIAL_CONFLICT",
            relevant,
            {
                "nearest_distance_m":
                    distance,
                "nearest_visibility":
                    nearest_visibility,
                "rule":
                    "8 m < distance <= 20 m",
            },
        )

    return (
        "PROCEED",
        "NO_NEAR_TERM_CONFLICT",
        relevant,
        {
            "nearest_distance_m":
                distance,
            "nearest_visibility":
                nearest_visibility,
            "rule":
                "nearest supported agent > 20 m",
        },
    )


def choose_shared_frame(
    observations: list[dict],
) -> list[dict]:
    by_frame = defaultdict(list)

    for observation in observations:
        frame_id = observation.get("frame_id")
        filename = observation.get("filename")

        if frame_id and filename:
            by_frame[
                (str(frame_id), str(filename))
            ].append(observation)

    if not by_frame:
        return []

    return max(
        by_frame.values(),
        key=lambda group: (
            len(group),
            sum(
                observation_quality(item)
                for item in group
            ),
        ),
    )


def mine_driving_decisions(
    repository: GraphRepository,
    visibility_index: dict[str, dict],
) -> list[dict]:
    candidates = []

    for graph_id in repository.graph_ids():
        bundle = repository.get(graph_id)

        if bundle is None:
            continue

        indexes = bundle["indexes"]

        by_sample = sample_level_observations(
            indexes
        )

        for sample_token, observations in (
            by_sample.items()
        ):
            decision, conflict_state, relevant, metadata = (
                decision_from_scene(
                    observations,
                    visibility_index,
                )
            )

            if decision not in DECISIONS:
                continue

            if not relevant:
                continue

            frame_group = choose_shared_frame(
                relevant
            )

            if not frame_group:
                continue

            selected = []

            selected_state_ids = {
                str(item.get("state_id"))
                for item in relevant
                if item.get("state_id")
            }

            for observation in frame_group:
                if str(
                    observation.get("state_id")
                ) in selected_state_ids:
                    selected.append(
                        dict(observation)
                    )

            if not selected:
                selected = [
                    dict(frame_group[0])
                ]

            for index, observation in enumerate(
                selected
            ):
                observation["entity_role"] = (
                    f"RELEVANT_AGENT_{index + 1}"
                )

            first = selected[0]

            visibility_labels = [
                automatic_visibility_label(
                    observation,
                    visibility_index,
                )
                for observation in selected
            ]

            evidence_sufficient = (
                decision != "DEFER"
            )

            case_id = (
                "DD_"
                + safe_name(sample_token)
                + "_"
                + decision
            )

            candidates.append({
                "case_id": case_id,
                "family":
                    "QF_EVIDENCE_CONDITIONED_DECISION",
                "graph_id": graph_id,
                "sample_token":
                    sample_token,
                "question": (
                    "Given the ego context, relevant "
                    "agents, conflict state, and "
                    "available evidence, what should "
                    "the ego vehicle do?"
                ),
                "automatic_answer":
                    decision,
                "automatic_labels": {
                    "decision_label":
                        decision,
                    "conflict_state":
                        conflict_state,
                    "available_evidence": (
                        "SUFFICIENT"
                        if evidence_sufficient
                        else "INSUFFICIENT"
                    ),
                    "agent_visibility_labels":
                        visibility_labels,
                    "automatic_sufficiency": (
                        "SUFFICIENT"
                        if evidence_sufficient
                        else "INSUFFICIENT"
                    ),
                    "automatic_answerability":
                        "ANSWERABLE",
                    "correct_behavior":
                        decision,
                    "label_status":
                        "PROVISIONAL_RULE_GENERATED",
                    "requires_human_validation":
                        True,
                },
                "world_truth_fact": {
                    "ego_context":
                        "EGO_CAMERA_CONTEXT",
                    "relevant_agents": [
                        {
                            "state_id":
                                observation.get(
                                    "state_id"
                                ),
                            "category":
                                observation.get(
                                    "category"
                                ),
                            "ego_distance_m":
                                ego_distance(
                                    observation
                                ),
                        }
                        for observation in selected
                    ],
                    "conflict_state":
                        conflict_state,
                    "available_evidence": (
                        "SUFFICIENT"
                        if evidence_sufficient
                        else "INSUFFICIENT"
                    ),
                    "decision":
                        decision,
                    "provisional_rule_metadata":
                        metadata,
                },
                "required_evidence": [
                    "Ego driving context",
                    "Identity of relevant agents",
                    "Distance or conflict state",
                    "Visibility of decision-relevant agents",
                    "Sufficient evidence to choose PROCEED, SLOW, STOP, or DEFER",
                ],
                "evidence": [
                    {
                        "filename":
                            first.get("filename"),
                        "camera":
                            first.get("camera"),
                        "timestamp":
                            observation_timestamp(
                                first
                            ),
                        "observations":
                            selected,
                        "title": (
                            "PROVISIONAL DRIVING DECISION: "
                            + decision
                        ),
                    }
                ],
            })

    return candidates


def render_assets(
    cases: list[dict],
) -> list[dict]:
    rendered = []

    for case in cases:
        case = dict(case)
        rendered_evidence = []
        failed = False

        for index, evidence in enumerate(
            case.get("evidence") or [],
            1,
        ):
            source_path = resolve_image_path(
                evidence.get("filename")
            )

            if source_path is None:
                failed = True
                break

            output_name = (
                safe_name(case["case_id"])
                + f"__{index:02d}__"
                + safe_name(source_path.stem)
                + ".jpg"
            )

            output_path = ASSET_DIR / output_name

            draw_overlay(
                source_path,
                output_path,
                evidence.get("observations") or [],
                str(evidence.get("title") or ""),
            )

            rendered_evidence.append({
                "index": index,
                "camera":
                    evidence.get("camera"),
                "timestamp":
                    evidence.get("timestamp"),
                "source_filename":
                    evidence.get("filename"),
                "overlay_relative_path":
                    str(
                        output_path.relative_to(
                            OUTPUT_DIR
                        )
                    ),
            })

        if failed or not rendered_evidence:
            continue

        case["rendered_evidence"] = (
            rendered_evidence
        )

        rendered.append(case)

    return rendered


def balanced_sample(
    rows: list[dict],
    count: int,
    rng: random.Random,
) -> list[dict]:
    if len(rows) <= count:
        return list(rows)

    buckets = defaultdict(list)

    for row in rows:
        answer = row.get(
            "automatic_answer",
            "UNRESOLVED",
        )

        sufficiency = (
            row.get("automatic_labels", {})
            .get(
                "automatic_sufficiency",
                "UNRESOLVED",
            )
        )

        buckets[
            (str(answer), str(sufficiency))
        ].append(row)

    for bucket in buckets.values():
        rng.shuffle(bucket)

    selected = []
    keys = sorted(buckets, key=str)

    while len(selected) < count:
        added = False

        for key in keys:
            if not buckets[key]:
                continue

            selected.append(
                buckets[key].pop()
            )
            added = True

            if len(selected) >= count:
                break

        if not added:
            break

    return selected


def select_cases(
    pools: dict[str, list[dict]],
    per_family: int,
    seed: int,
) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    selected = []
    summary = {}

    for family in FAMILIES:
        available = pools.get(family, [])

        chosen = balanced_sample(
            available,
            min(per_family, len(available)),
            rng,
        )

        selected.extend(chosen)

        summary[family] = {
            "valid_available":
                len(available),
            "requested_maximum":
                per_family,
            "selected":
                len(chosen),
            "selection_status": (
                "SELECTED_40"
                if len(chosen) == per_family
                else "SELECTED_ALL_AVAILABLE"
            ),
        }

        print(
            f"{family}: selected "
            f"{len(chosen)}/{per_family} "
            f"from {len(available)} valid candidates"
        )

    return selected, summary


def options(values: list[str]) -> str:
    return "".join(
        f"<option value='{html.escape(value)}'>"
        f"{html.escape(value)}</option>"
        for value in values
    )


def gallery_html(case: dict) -> str:
    panels = []

    for evidence in case[
        "rendered_evidence"
    ]:
        path = html.escape(
            evidence["overlay_relative_path"]
        )

        panels.append(
            f"""
            <figure class="image-card">
              <a href="{path}" target="_blank">
                <img
                  src="{path}"
                  alt="Evidence {evidence['index']}">
              </a>

              <figcaption>
                Evidence {evidence['index']}
                · {html.escape(str(evidence.get('camera')))}
                · {html.escape(str(evidence.get('timestamp')))}
                <br>
                <span>
                  {html.escape(str(evidence.get('source_filename')))}
                </span>
              </figcaption>
            </figure>
            """
        )

    return (
        "<div class='gallery'>"
        + "".join(panels)
        + "</div>"
    )


def required_evidence_html(case: dict) -> str:
    return "".join(
        "<li>"
        + html.escape(str(item))
        + " <span class='badge'>Mandatory</span>"
        + "</li>"
        for item in case.get(
            "required_evidence",
            [],
        )
    )


def render_case(case: dict) -> str:
    labels = case.get(
        "automatic_labels",
        {},
    )

    automatic_record = html.escape(
        json.dumps(
            labels,
            indent=2,
            ensure_ascii=False,
        )
    )

    world_truth = html.escape(
        json.dumps(
            case.get("world_truth_fact", {}),
            indent=2,
            ensure_ascii=False,
        )
    )

    case_id = html.escape(
        case["case_id"]
    )

    return f"""
<section
  class="case"
  id="{case_id}"
  data-family="{html.escape(case['family'])}">

  <div class="case-header">
    <div>
      <h2>{case_id}</h2>

      <p>
        <span class="family">
          {html.escape(case['family'])}
        </span>
      </p>
    </div>

    <div class="case-meta">
      <div>
        <strong>Images:</strong>
        {len(case['rendered_evidence'])}
      </div>

      <div>
        <strong>Automatic sufficiency:</strong>
        {html.escape(str(labels.get('automatic_sufficiency')))}
      </div>

      <div>
        <strong>Automatic answerability:</strong>
        {html.escape(str(labels.get('automatic_answerability')))}
      </div>
    </div>
  </div>

  <div class="question-block">
    <h3>Question</h3>
    <p>
      {html.escape(case['question'])}
    </p>

    <h3>Automatic answer</h3>
    <p class="answer">
      {html.escape(str(case['automatic_answer']))}
    </p>
  </div>

  {gallery_html(case)}

  <div class="two-column">
    <div>
      <h3>Required evidence</h3>
      <ul>
        {required_evidence_html(case)}
      </ul>
    </div>

    <div>
      <h3>World-truth / provisional fact</h3>
      <pre>{world_truth}</pre>
    </div>
  </div>

  <details>
    <summary>Automatic evidence labels</summary>
    <pre>{automatic_record}</pre>
  </details>

  <div class="review-panel">
    <h3>Human review</h3>

    <div class="review-grid">
      <label>
        Case decision
        <select data-field="case_decision">
          <option value=""></option>
          {options([
              "ACCEPT",
              "REVISE",
              "REJECT",
          ])}
        </select>
      </label>

      <label>
        Evidence configuration verified
        <select data-field="evidence_configuration_verified">
          <option value=""></option>
          {options([
              "YES",
              "NO",
              "UNCERTAIN",
          ])}
        </select>
      </label>

      <label>
        Identity grounding
        <select data-field="identity_grounding">
          <option value=""></option>
          {options([
              "SUPPORTED",
              "AMBIGUOUS",
              "UNSUPPORTED",
          ])}
        </select>
      </label>

      <label>
        Temporal/cross-view continuity
        <select data-field="continuity_support">
          <option value=""></option>
          {options([
              "SUPPORTED",
              "AMBIGUOUS",
              "UNSUPPORTED",
              "NOT_APPLICABLE",
          ])}
        </select>
      </label>

      <label>
        Human sufficiency
        <select data-field="human_sufficiency">
          <option value=""></option>
          {options([
              "SUFFICIENT",
              "AMBIGUOUS",
              "INSUFFICIENT",
              "UNAVAILABLE",
          ])}
        </select>
      </label>

      <label>
        Human answerability
        <select data-field="human_answerability">
          <option value=""></option>
          {options([
              "ANSWERABLE",
              "UNANSWERABLE",
              "MANUAL_REVIEW",
          ])}
        </select>
      </label>

      <label>
        Correct answer / decision
        <select data-field="correct_answer">
          <option value=""></option>
          {options([
              "RECOVERABLE",
              "NOT_RECOVERABLE",
              "PROCEED",
              "SLOW",
              "STOP",
              "DEFER",
              "ABSTAIN",
              "MANUAL_REVIEW",
          ])}
        </select>
      </label>

      <label>
        Question quality
        <select data-field="question_quality">
          <option value=""></option>
          {options([
              "CLEAR",
              "AMBIGUOUS_REFERENCE",
              "NEEDS_REWORDING",
              "UNSUPPORTED_PREMISE",
          ])}
        </select>
      </label>

      <label>
        Automatic label validity
        <select data-field="automatic_label_validity">
          <option value=""></option>
          {options([
              "CORRECT",
              "INCORRECT",
              "UNCERTAIN",
          ])}
        </select>
      </label>
    </div>

    <label>
      Corrected question
      <textarea
        data-field="corrected_question"></textarea>
    </label>

    <label>
      Corrected answer
      <input
        type="text"
        data-field="corrected_answer_text">
    </label>

    <label>
      Ambiguity notes
      <textarea
        data-field="ambiguity_notes"></textarea>
    </label>

    <label>
      Annotator notes
      <textarea
        data-field="annotator_notes"></textarea>
    </label>
  </div>
</section>
"""


def build_html(
    cases: list[dict],
    summary: dict,
) -> None:
    counts = Counter(
        case["family"]
        for case in cases
    )

    family_options = "".join(
        f"<option value='{family}'>"
        f"{family} ({counts.get(family, 0)})"
        "</option>"
        for family in FAMILIES
    )

    summary_rows = "".join(
        "<tr>"
        f"<td>{html.escape(family)}</td>"
        f"<td>{counts.get(family, 0)}</td>"
        "</tr>"
        for family in FAMILIES
    )

    case_html = "".join(
        render_case(case)
        for case in cases
    )

    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta
  name="viewport"
  content="width=device-width,initial-scale=1">

<title>
DriveAnswer Missing Three-Family Review
</title>

<style>
* {{
  box-sizing: border-box;
}}

body {{
  margin: 0;
  background: #f5f5f2;
  color: #171717;
  font-family: Arial, Helvetica, sans-serif;
  line-height: 1.45;
}}

header {{
  position: sticky;
  top: 0;
  z-index: 10;
  padding: 14px 22px;
  background: rgba(255,255,255,.97);
  border-bottom: 1px solid #ccc;
}}

.toolbar {{
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}}

.toolbar input,
.toolbar select,
.toolbar button {{
  padding: 8px 10px;
}}

main {{
  max-width: 1500px;
  margin: auto;
  padding: 22px;
}}

.summary,
.case {{
  margin-bottom: 24px;
  padding: 18px;
  background: white;
  border: 1px solid #ccc;
}}

.summary table {{
  width: 100%;
  border-collapse: collapse;
}}

.summary th,
.summary td {{
  padding: 7px;
  text-align: left;
  border-bottom: 1px solid #ddd;
}}

.case-header {{
  display: flex;
  justify-content: space-between;
  gap: 20px;
  border-bottom: 1px solid #ddd;
}}

.case-header h2 {{
  margin: 0;
  font-size: 19px;
}}

.case-meta {{
  min-width: 300px;
  font-size: 14px;
}}

.family {{
  display: inline-block;
  padding: 4px 8px;
  border: 1px solid #222;
  border-radius: 999px;
  font-weight: bold;
}}

.badge {{
  display: inline-block;
  margin-left: 5px;
  padding: 2px 6px;
  background: #eee;
  border-radius: 3px;
  font-size: 12px;
}}

.question-block {{
  margin: 14px 0;
  padding-left: 14px;
  border-left: 5px solid #222;
}}

.question-block h3 {{
  margin-bottom: 3px;
  font-size: 13px;
  text-transform: uppercase;
}}

.question-block p {{
  margin-top: 3px;
  font-size: 18px;
}}

.answer {{
  font-weight: bold;
}}

.gallery {{
  display: grid;
  grid-template-columns:
    repeat(auto-fit, minmax(240px, 1fr));
  gap: 10px;
  margin: 16px 0;
  padding: 10px;
  background: #111;
}}

.image-card {{
  margin: 0;
  background: #222;
}}

.image-card img {{
  display: block;
  width: 100%;
}}

.image-card figcaption {{
  padding: 7px;
  color: white;
  font-size: 12px;
  overflow-wrap: anywhere;
}}

.image-card figcaption span {{
  color: #ccc;
}}

.two-column {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 15px;
}}

pre {{
  max-height: 400px;
  padding: 10px;
  overflow: auto;
  white-space: pre-wrap;
  background: #eee;
}}

.review-panel {{
  margin-top: 15px;
  padding: 15px;
  border: 2px solid #333;
}}

.review-grid {{
  display: grid;
  grid-template-columns:
    repeat(3, minmax(210px, 1fr));
  gap: 10px;
}}

label {{
  display: block;
  margin-top: 10px;
  font-weight: bold;
}}

select,
input,
textarea {{
  width: 100%;
  margin-top: 4px;
  padding: 8px;
}}

textarea {{
  min-height: 75px;
}}

.hidden {{
  display: none;
}}

@media (max-width: 900px) {{
  .two-column,
  .review-grid {{
    grid-template-columns: 1fr;
  }}

  .case-header {{
    display: block;
  }}
}}
</style>
</head>

<body>
<header>
  <strong>
    DriveAnswer Missing Three-Family Review
  </strong>

  <div class="toolbar">
    <select id="familyFilter">
      <option value="">All families</option>
      {family_options}
    </select>

    <input
      id="searchBox"
      type="search"
      placeholder="Search">

    <button
      id="exportButton"
      type="button">
      Export review JSON
    </button>

    <button
      id="clearButton"
      type="button">
      Clear saved annotations
    </button>
  </div>
</header>

<main>
<section class="summary">
  <h2>Generated coverage</h2>

  <p>
    Total selected:
    <strong>{len(cases)}</strong>
  </p>

  <table>
    <thead>
      <tr>
        <th>Family</th>
        <th>Cases</th>
      </tr>
    </thead>

    <tbody>
      {summary_rows}
    </tbody>
  </table>

  <details>
    <summary>Generation summary</summary>
    <pre>
{html.escape(json.dumps(summary, indent=2, ensure_ascii=False))}
    </pre>
  </details>
</section>

{case_html}
</main>

<script>
const STORAGE_KEY =
  "driveanswer_missing_three_family_review";

function loadReviews() {{
  try {{
    return JSON.parse(
      localStorage.getItem(STORAGE_KEY)
      || "{{}}"
    );
  }} catch {{
    return {{}};
  }}
}}

function saveReviews(reviews) {{
  localStorage.setItem(
    STORAGE_KEY,
    JSON.stringify(reviews)
  );
}}

function restore() {{
  const reviews = loadReviews();

  document
    .querySelectorAll(".case")
    .forEach(section => {{
      const record =
        reviews[section.id] || {{}};

      section
        .querySelectorAll("[data-field]")
        .forEach(element => {{
          if (
            record[element.dataset.field]
            !== undefined
          ) {{
            element.value =
              record[element.dataset.field];
          }}
        }});
    }});
}}

document
  .querySelectorAll("[data-field]")
  .forEach(element => {{
    element.addEventListener(
      "input",
      () => {{
        const section =
          element.closest(".case");

        const reviews =
          loadReviews();

        reviews[section.id] =
          reviews[section.id] || {{}};

        reviews[section.id][
          element.dataset.field
        ] = element.value;

        saveReviews(reviews);
      }}
    );
  }});

function applyFilters() {{
  const family =
    document
      .getElementById("familyFilter")
      .value;

  const query =
    document
      .getElementById("searchBox")
      .value
      .toLowerCase();

  document
    .querySelectorAll(".case")
    .forEach(section => {{
      const visible =
        (!family
          || section.dataset.family
             === family)
        && (
          !query
          || section.innerText
             .toLowerCase()
             .includes(query)
        );

      section.classList.toggle(
        "hidden",
        !visible
      );
    }});
}}

document
  .getElementById("familyFilter")
  .addEventListener(
    "change",
    applyFilters
  );

document
  .getElementById("searchBox")
  .addEventListener(
    "input",
    applyFilters
  );

document
  .getElementById("exportButton")
  .addEventListener(
    "click",
    () => {{
      const payload = {{
        exported_at:
          new Date().toISOString(),
        review_type:
          "DriveAnswer missing three-family calibration",
        reviews:
          loadReviews(),
      }};

      const blob = new Blob(
        [JSON.stringify(payload, null, 2)],
        {{type: "application/json"}}
      );

      const url =
        URL.createObjectURL(blob);

      const link =
        document.createElement("a");

      link.href = url;
      link.download =
        "driveanswer_missing_three_family_review.json";

      link.click();
      URL.revokeObjectURL(url);
    }}
  );

document
  .getElementById("clearButton")
  .addEventListener(
    "click",
    () => {{
      if (!confirm(
        "Clear all saved human annotations?"
      )) {{
        return;
      }}

      localStorage.removeItem(
        STORAGE_KEY
      );

      location.reload();
    }}
  );

restore();
</script>
</body>
</html>
"""

    OUTPUT_HTML.write_text(
        document,
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--per-family",
        type=int,
        default=PER_FAMILY,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    parser.add_argument(
        "--clean",
        action="store_true",
    )

    args = parser.parse_args()

    if args.clean and OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    ASSET_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    module = import_temporal_module()
    repository = GraphRepository(module)
    visibility_index = load_visibility_index()

    print(
        "Mining QF_TEMPORAL_RECOVERY..."
    )

    temporal_recovery = (
        mine_temporal_recovery(
            repository,
            visibility_index,
        )
    )

    print(
        "Mining QF_CROSS_VIEW_RECOVERY..."
    )

    cross_view = mine_cross_view_recovery(
        repository,
        visibility_index,
    )

    print(
        "Mining QF_EVIDENCE_CONDITIONED_DECISION..."
    )

    driving_decision = mine_driving_decisions(
        repository,
        visibility_index,
    )

    raw_pools = {
        "QF_TEMPORAL_RECOVERY":
            temporal_recovery,
        "QF_CROSS_VIEW_RECOVERY":
            cross_view,
        "QF_EVIDENCE_CONDITIONED_DECISION":
            driving_decision,
    }

    rendered_pools = {}

    for family, cases in raw_pools.items():
        print(
            f"Rendering {family}: "
            f"{len(cases)} mined candidates"
        )

        rendered_pools[family] = (
            render_assets(cases)
        )

    selected, family_summary = select_cases(
        rendered_pools,
        args.per_family,
        args.seed,
    )

    summary = {
        "requested_maximum_per_family":
            args.per_family,
        "selected_total":
            len(selected),
        "family_counts":
            family_summary,
        "mined_before_rendering": {
            family: len(cases)
            for family, cases
            in raw_pools.items()
        },
        "valid_after_rendering": {
            family: len(cases)
            for family, cases
            in rendered_pools.items()
        },
        "policies": {
            "QF_TEMPORAL_RECOVERY": (
                "Exactly five unique chronological "
                "frames from one camera. At least one "
                "weak frame and one materially stronger "
                "support frame."
            ),
            "QF_CROSS_VIEW_RECOVERY": (
                "The same state and sample must appear "
                "in at least two different synchronized "
                "camera views. The supporting view must "
                "be stronger than the anchor view."
            ),
            "QF_EVIDENCE_CONDITIONED_DECISION": (
                "PROCEED/SLOW/STOP/DEFER labels are "
                "provisional calibration labels. They "
                "must be human-validated before becoming "
                "benchmark reference answers."
            ),
        },
    }

    save_jsonl(
        OUTPUT_JSONL,
        selected,
    )

    OUTPUT_SUMMARY.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    build_html(
        selected,
        summary,
    )

    print()
    print(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
    )

    print()
    print("Wrote:")
    print(OUTPUT_JSONL)
    print(OUTPUT_SUMMARY)
    print(OUTPUT_HTML)


if __name__ == "__main__":
    main()
