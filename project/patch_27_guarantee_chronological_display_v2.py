#!/usr/bin/env python3

from pathlib import Path
import re


TARGET = Path(
    "27_build_temporal_sequence_review_html.py"
)

if not TARGET.exists():
    raise FileNotFoundError(TARGET)

text = TARGET.read_text(encoding="utf-8")
original = text


SINGLE_FUNCTION = r'''def choose_exact_five\(
.*?
(?=^def choose_exact_five_pair_steps\()'''

SINGLE_REPLACEMENT = '''def choose_exact_five(
    observations: list,
    anchor_sample_token: str | None = None,
) -> list:
    """
    Sort observations by numeric camera-frame timestamp and
    return exactly five frames in strictly chronological order.
    """

    valid = []

    for observation in observations:
        timestamp = observation.get("timestamp")

        if not isinstance(timestamp, (int, float)):
            continue

        valid.append(observation)

    valid.sort(
        key=lambda observation: (
            int(observation["timestamp"]),
            str(observation.get("frame_id") or ""),
        )
    )

    deduplicated = []
    seen_timestamps = set()

    for observation in valid:
        timestamp = int(observation["timestamp"])

        if timestamp in seen_timestamps:
            continue

        seen_timestamps.add(timestamp)
        deduplicated.append(observation)

    observations = deduplicated

    if len(observations) < EXACT_SEQUENCE_LENGTH:
        return []

    anchor_index = None

    if anchor_sample_token is not None:
        anchor_sample_token = str(anchor_sample_token)

        for index, observation in enumerate(observations):
            sample_token = (
                observation.get("state_sample_token")
                or observation.get("frame_sample_token")
                or observation.get("sample_token")
            )

            if (
                sample_token is not None
                and str(sample_token) == anchor_sample_token
            ):
                anchor_index = index
                break

    if anchor_index is not None:
        start = max(0, anchor_index - 2)
        start = min(
            start,
            len(observations) - EXACT_SEQUENCE_LENGTH,
        )
    else:
        start = (
            len(observations) - EXACT_SEQUENCE_LENGTH
        ) // 2

    selected = observations[
        start:start + EXACT_SEQUENCE_LENGTH
    ]

    timestamps = [
        int(observation["timestamp"])
        for observation in selected
    ]

    if len(selected) != EXACT_SEQUENCE_LENGTH:
        return []

    if timestamps != sorted(timestamps):
        raise RuntimeError(
            f"Single-target timestamps are not ordered: "
            f"{timestamps}"
        )

    if len(set(timestamps)) != EXACT_SEQUENCE_LENGTH:
        raise RuntimeError(
            f"Duplicate single-target timestamps: "
            f"{timestamps}"
        )

    return selected


'''


PAIR_FUNCTION = r'''def choose_exact_five_pair_steps\(
.*?
(?=^def resolve_image_path\()'''

PAIR_REPLACEMENT = '''def choose_exact_five_pair_steps(
    steps: list,
    anchor_sample_token: str | None = None,
) -> list:
    """
    Sort joint observations by camera-frame timestamp and
    return exactly five strictly chronological timesteps.
    """

    valid = []

    for step in steps:
        if len(step) < 5:
            continue

        observation_a = step[3]
        observation_b = step[4]

        timestamp_a = observation_a.get("timestamp")
        timestamp_b = observation_b.get("timestamp")

        if not isinstance(timestamp_a, (int, float)):
            continue

        if not isinstance(timestamp_b, (int, float)):
            continue

        if int(timestamp_a) != int(timestamp_b):
            continue

        valid.append(step)

    valid.sort(
        key=lambda step: (
            int(step[3]["timestamp"]),
            str(step[3].get("frame_id") or ""),
        )
    )

    deduplicated = []
    seen_timestamps = set()

    for step in valid:
        timestamp = int(step[3]["timestamp"])

        if timestamp in seen_timestamps:
            continue

        seen_timestamps.add(timestamp)
        deduplicated.append(step)

    steps = deduplicated

    if len(steps) < EXACT_SEQUENCE_LENGTH:
        return []

    anchor_index = None

    if anchor_sample_token is not None:
        anchor_sample_token = str(anchor_sample_token)

        for index, step in enumerate(steps):
            if str(step[2]) == anchor_sample_token:
                anchor_index = index
                break

    if anchor_index is not None:
        start = max(0, anchor_index - 2)
        start = min(
            start,
            len(steps) - EXACT_SEQUENCE_LENGTH,
        )
    else:
        start = (
            len(steps) - EXACT_SEQUENCE_LENGTH
        ) // 2

    selected = steps[
        start:start + EXACT_SEQUENCE_LENGTH
    ]

    timestamps = [
        int(step[3]["timestamp"])
        for step in selected
    ]

    if len(selected) != EXACT_SEQUENCE_LENGTH:
        return []

    if timestamps != sorted(timestamps):
        raise RuntimeError(
            f"Pair timestamps are not ordered: "
            f"{timestamps}"
        )

    if len(set(timestamps)) != EXACT_SEQUENCE_LENGTH:
        raise RuntimeError(
            f"Duplicate pair timestamps: {timestamps}"
        )

    return selected


'''


DISPLAY_FUNCTION = r'''def render_carousel\(row: dict\) -> str:
.*?
(?=^def render_case\(row: dict\) -> str:)'''

DISPLAY_REPLACEMENT = '''def render_carousel(row: dict) -> str:
    """
    Display all five frames simultaneously from earliest to
    latest. The legacy function name is retained so the rest of
    the HTML builder does not need to change.
    """

    frames = list(row.get("frames") or [])

    frames.sort(
        key=lambda frame: (
            int(frame["timestamp"]),
            int(frame.get("display_index") or 0),
        )
    )

    if len(frames) != EXACT_SEQUENCE_LENGTH:
        raise RuntimeError(
            f"{row['case_id']}: expected five frames, "
            f"found {len(frames)}"
        )

    timestamps = [
        int(frame["timestamp"])
        for frame in frames
    ]

    if timestamps != sorted(timestamps):
        raise RuntimeError(
            f"{row['case_id']}: unordered display "
            f"timestamps: {timestamps}"
        )

    if len(set(timestamps)) != EXACT_SEQUENCE_LENGTH:
        raise RuntimeError(
            f"{row['case_id']}: duplicate display "
            f"timestamps: {timestamps}"
        )

    panels = []

    for index, frame in enumerate(frames):
        image_path = html.escape(
            frame["overlay_relative_path"]
        )

        timestamp = html.escape(
            str(frame.get("timestamp"))
        )

        camera = html.escape(
            str(frame.get("camera"))
        )

        panels.append(
            f"""
            <figure class="timeline-frame">
              <div class="time-label">
                T{index + 1}
              </div>

              <a
                href="{image_path}"
                target="_blank">

                <img
                  src="{image_path}"
                  alt="Chronological frame T{index + 1}">
              </a>

              <figcaption>
                <strong>T{index + 1}</strong>
                <br>
                {timestamp}
                <br>
                {camera}
              </figcaption>
            </figure>
            """
        )

    return f"""
    <div class="chronological-sequence">
      <div class="sequence-heading">
        Earlier
        <span aria-hidden="true">→</span>
        Later
      </div>

      <div class="timeline-grid">
        {''.join(panels)}
      </div>
    </div>
    """


'''


def replace_one(
    source: str,
    pattern: str,
    replacement: str,
    label: str,
) -> str:
    updated, count = re.subn(
        pattern,
        replacement,
        source,
        count=1,
        flags=re.MULTILINE | re.DOTALL,
    )

    if count != 1:
        raise RuntimeError(
            f"Could not uniquely replace {label}; "
            f"matches found: {count}"
        )

    return updated


text = replace_one(
    text,
    SINGLE_FUNCTION,
    SINGLE_REPLACEMENT,
    "choose_exact_five",
)

text = replace_one(
    text,
    PAIR_FUNCTION,
    PAIR_REPLACEMENT,
    "choose_exact_five_pair_steps",
)

text = replace_one(
    text,
    DISPLAY_FUNCTION,
    DISPLAY_REPLACEMENT,
    "render_carousel",
)


TIMELINE_CSS = r'''
/* Chronological five-frame sequence display */
.chronological-sequence {
  border: 1px solid #bbb;
  padding: 12px;
  background: #111;
}

.sequence-heading {
  margin-bottom: 12px;
  color: white;
  text-align: center;
  font-size: 18px;
  font-weight: bold;
}

.sequence-heading span {
  margin: 0 18px;
}

.timeline-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 8px;
}

.timeline-frame {
  position: relative;
  margin: 0;
  border: 2px solid white;
  background: #222;
}

.timeline-frame img {
  display: block;
  width: 100%;
  height: auto;
}

.timeline-frame figcaption {
  padding: 7px;
  color: white;
  font-size: 11px;
  overflow-wrap: anywhere;
}

.time-label {
  position: absolute;
  top: 5px;
  left: 5px;
  z-index: 2;
  padding: 4px 7px;
  border: 1px solid white;
  background: black;
  color: white;
  font-weight: bold;
}

@media (max-width: 1000px) {
  .timeline-grid {
    grid-template-columns: 1fr;
  }
}
'''


style_close = text.find("</style>")

if style_close == -1:
    raise RuntimeError(
        "Could not locate closing </style> tag."
    )

text = (
    text[:style_close]
    + TIMELINE_CSS
    + "\n"
    + text[style_close:]
)


backup = TARGET.with_suffix(
    ".py.before_chronology_display_fix_v2"
)

backup.write_text(
    original,
    encoding="utf-8",
)

TARGET.write_text(
    text,
    encoding="utf-8",
)

print(f"Backup: {backup}")
print(f"Patched: {TARGET}")
