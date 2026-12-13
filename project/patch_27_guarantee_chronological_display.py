#!/usr/bin/env python3

from pathlib import Path


TARGET = Path(
    "27_build_temporal_sequence_review_html.py"
)

if not TARGET.exists():
    raise FileNotFoundError(TARGET)

text = TARGET.read_text(encoding="utf-8")
original = text


old_single = '''def choose_exact_five(
    observations: list,
    anchor_sample_token: str | None = None,
) -> list:
    """
    Select exactly five consecutive frames from an already
    selected longest same-camera run.

    Prefer a five-frame window containing the anchor sample.
    Otherwise use the centered five-frame window.
    """

    if len(observations) < EXACT_SEQUENCE_LENGTH:
        return []

    if len(observations) == EXACT_SEQUENCE_LENGTH:
        return list(observations)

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
                and str(sample_token)
                == anchor_sample_token
            ):
                anchor_index = index
                break

    if anchor_index is not None:
        start = anchor_index - 2
        start = max(0, start)
        start = min(
            start,
            len(observations)
            - EXACT_SEQUENCE_LENGTH,
        )
    else:
        start = (
            len(observations)
            - EXACT_SEQUENCE_LENGTH
        ) // 2

    return observations[
        start:start + EXACT_SEQUENCE_LENGTH
    ]
'''


new_single = '''def choose_exact_five(
    observations: list,
    anchor_sample_token: str | None = None,
) -> list:
    """
    Explicitly sort by numeric camera-frame timestamp and then
    select exactly five frames.

    The returned list is guaranteed to be strictly chronological.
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

    if timestamps != sorted(timestamps):
        raise RuntimeError(
            f"Single-target sequence is not chronological: "
            f"{timestamps}"
        )

    if len(set(timestamps)) != EXACT_SEQUENCE_LENGTH:
        raise RuntimeError(
            f"Single-target sequence contains duplicate "
            f"timestamps: {timestamps}"
        )

    return selected
'''


old_pair = '''def choose_exact_five_pair_steps(
    steps: list,
    anchor_sample_token: str | None = None,
) -> list:
    if len(steps) < EXACT_SEQUENCE_LENGTH:
        return []

    if len(steps) == EXACT_SEQUENCE_LENGTH:
        return list(steps)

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
            len(steps)
            - EXACT_SEQUENCE_LENGTH,
        )
    else:
        start = (
            len(steps)
            - EXACT_SEQUENCE_LENGTH
        ) // 2

    return steps[
        start:start + EXACT_SEQUENCE_LENGTH
    ]
'''


new_pair = '''def choose_exact_five_pair_steps(
    steps: list,
    anchor_sample_token: str | None = None,
) -> list:
    """
    Explicitly order joint observations by their camera-frame
    timestamps before selecting the five-frame window.
    """

    valid = []

    for step in steps:
        observation_a = step[3]
        timestamp = observation_a.get("timestamp")

        if not isinstance(timestamp, (int, float)):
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

    if timestamps != sorted(timestamps):
        raise RuntimeError(
            f"Pair sequence is not chronological: "
            f"{timestamps}"
        )

    if len(set(timestamps)) != EXACT_SEQUENCE_LENGTH:
        raise RuntimeError(
            f"Pair sequence contains duplicate timestamps: "
            f"{timestamps}"
        )

    return selected
'''


start_marker = "def render_carousel(row: dict) -> str:"
end_marker = "\n\ndef render_case(row: dict) -> str:"

start = text.find(start_marker)
end = text.find(end_marker)

if start == -1 or end == -1:
    raise RuntimeError(
        "Could not locate render_carousel function."
    )

new_display = '''def render_carousel(row: dict) -> str:
    """
    Render all five frames simultaneously in fixed chronological
    left-to-right order. Despite the legacy function name, this
    is no longer an interactive carousel.
    """

    frames = sorted(
        row.get("frames", []),
        key=lambda frame: int(frame["timestamp"]),
    )

    timestamps = [
        int(frame["timestamp"])
        for frame in frames
    ]

    if len(frames) != EXACT_SEQUENCE_LENGTH:
        raise RuntimeError(
            f"{row['case_id']}: expected five display frames, "
            f"found {len(frames)}"
        )

    if timestamps != sorted(timestamps):
        raise RuntimeError(
            f"{row['case_id']}: display timestamps are not "
            f"chronological: {timestamps}"
        )

    panels = []

    for index, frame in enumerate(frames):
        panels.append(
            f"""
            <figure class="timeline-frame">
              <div class="time-label">
                T{index + 1}
              </div>

              <a
                href="{html.escape(frame['overlay_relative_path'])}"
                target="_blank">

                <img
                  src="{html.escape(frame['overlay_relative_path'])}"
                  alt="Chronological frame T{index + 1}">
              </a>

              <figcaption>
                <strong>T{index + 1}</strong><br>
                timestamp:
                {html.escape(str(frame.get('timestamp')))}
                <br>
                camera:
                {html.escape(str(frame.get('camera')))}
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


if old_single not in text:
    raise RuntimeError(
        "Could not find original choose_exact_five function."
    )

if old_pair not in text:
    raise RuntimeError(
        "Could not find original pair-window function."
    )

text = text.replace(
    old_single,
    new_single,
)

text = text.replace(
    old_pair,
    new_pair,
)

text = (
    text[:start]
    + new_display
    + text[end:]
)


old_css = '''.carousel {
  border: 1px solid #bbb;
  padding: 12px;
  background: #111;
}

.carousel-stage {
  position: relative;
  min-height: 420px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.carousel-slide {
  display: none;
  margin: 0;
  width: 100%;
  text-align: center;
}

.carousel-slide.active {
  display: block;
}

.carousel-slide img {
  max-width: 100%;
  max-height: 720px;
}

.carousel-slide figcaption {
  color: white;
  padding: 8px;
}

.carousel-controls {
  display: flex;
  justify-content: center;
  align-items: center;
  gap: 12px;
  margin-top: 10px;
}

.carousel-controls button {
  padding: 7px 12px;
}

.carousel-dot.active {
  font-weight: bold;
  outline: 3px solid white;
}

.filmstrip {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 8px;
  margin-top: 12px;
}

.filmstrip-button {
  padding: 2px;
  background: #222;
  border: 2px solid transparent;
}

.filmstrip-button.active {
  border-color: white;
}

.filmstrip img {
  display: block;
  width: 100%;
}
'''


new_css = '''.chronological-sequence {
  border: 1px solid #bbb;
  padding: 12px;
  background: #111;
}

.sequence-heading {
  margin-bottom: 10px;
  color: white;
  text-align: center;
  font-size: 18px;
  font-weight: bold;
}

.sequence-heading span {
  margin: 0 16px;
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
  font-size: 12px;
  word-break: break-word;
}

.time-label {
  position: absolute;
  top: 5px;
  left: 5px;
  z-index: 2;
  padding: 4px 7px;
  background: black;
  color: white;
  border: 1px solid white;
  font-weight: bold;
}
'''


if old_css not in text:
    raise RuntimeError(
        "Could not locate the original carousel CSS."
    )

text = text.replace(
    old_css,
    new_css,
)


script_start = text.find(
    '''<script>
const reviews = {};'''
)

carousel_js_end = text.find(
    '''document
  .querySelectorAll("[data-review-field]")'''
)

if script_start == -1 or carousel_js_end == -1:
    raise RuntimeError(
        "Could not locate carousel JavaScript."
    )

review_js = text[carousel_js_end:]

replacement_script_start = '''<script>
const reviews = {};

'''

text = (
    text[:script_start]
    + replacement_script_start
    + review_js
)


backup = TARGET.with_suffix(
    ".py.before_chronology_display_fix"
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
