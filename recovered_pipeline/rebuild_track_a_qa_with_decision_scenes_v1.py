#!/usr/bin/env python3

import json
import html
import hashlib
from pathlib import Path
from collections import defaultdict

from PIL import Image


ROOT = Path(
    "/home/b845s937/Desktop/DriveAnswer/full_trainval_l1_l3"
)

INPUT = (
    ROOT
    / "track_a_questions_v1"
    / "track_a_questions_v1.jsonl"
)

OUTDIR = (
    ROOT
    / "track_a_questions_v1"
)

QA_HTML = (
    OUTDIR
    / "track_a_question_qa_v1.html"
)

DECISION_IMAGE_DIR = (
    OUTDIR
    / "decision_qa_images"
)

NUSCENES_ROOT = Path(
    "/home/b845s937/Desktop/nuscenes/full"
)

GRAPHS = (
    ROOT
    / "graphs_visibility_v1"
)

QA_SAMPLE_SIZE = 160


def stable_hash(text):

    return int(
        hashlib.sha256(
            str(text).encode("utf-8")
        ).hexdigest()[:16],
        16,
    )


def attrs(obj):

    out = {}

    for key in (
        "attributes",
        "properties",
        "metadata",
        "data",
    ):

        value = obj.get(key)

        if isinstance(value, dict):
            out.update(value)

    for key, value in obj.items():

        if key not in {
            "attributes",
            "properties",
            "metadata",
            "data",
        }:
            out.setdefault(
                key,
                value,
            )

    return out


def node_id(node):

    return (
        node.get("id")
        or node.get("node_id")
        or attrs(node).get("id")
    )


def node_type(node):

    a = attrs(node)

    return (
        node.get("node_type")
        or node.get("type")
        or a.get("node_type")
        or a.get("type")
    )


def nodes_of(graph):

    x = graph.get(
        "nodes",
        [],
    )

    if isinstance(x, dict):
        return list(
            x.values()
        )

    return x


def graph_frames(graph):

    result = {}

    for node in nodes_of(
        graph
    ):

        if (
            node_type(node)
            != "CameraFrame"
        ):
            continue

        nid = node_id(
            node
        )

        if nid:
            result[nid] = node

    return result


def evidence_frame_ids(record):

    configs = (
        record.get(
            "evidence_configurations",
            {}
        )
    )

    # Prefer strong configuration.
    for key in (
        "strong",
        "sufficient",
        "strong_configuration",
    ):

        cfg = configs.get(
            key
        )

        if isinstance(
            cfg,
            dict,
        ):

            for field in (
                "frame_ids",
                "frames",
                "camera_frame_ids",
            ):

                value = cfg.get(
                    field
                )

                if (
                    isinstance(
                        value,
                        list,
                    )
                    and value
                ):

                    return value

    # Fallback: recursively search record for likely strong frame list.
    candidates = []

    def walk(obj, path=""):

        if isinstance(
            obj,
            dict,
        ):

            for k, v in obj.items():

                p = (
                    path
                    + "."
                    + k
                )

                if (
                    isinstance(
                        v,
                        list,
                    )
                    and v
                    and "frame" in k.lower()
                ):

                    candidates.append(
                        (
                            p,
                            v,
                        )
                    )

                walk(
                    v,
                    p,
                )

        elif isinstance(
            obj,
            list,
        ):

            for i, v in enumerate(
                obj
            ):

                walk(
                    v,
                    path
                    + f"[{i}]",
                )

    walk(
        record
    )

    # Prefer lists whose path suggests strong evidence.
    candidates.sort(
        key=lambda x: (
            0
            if "strong" in x[0].lower()
            else 1,
            len(x[1]),
        )
    )

    for path, value in candidates:

        if all(
            isinstance(
                x,
                str,
            )
            for x in value
        ):
            return value

    return []


def copy_decision_images(
    record,
    graph_cache,
):

    qi = record[
        "question_instance"
    ]

    qid = qi[
        "id"
    ]

    graph_file = qi[
        "graph_file"
    ]

    if graph_file not in graph_cache:

        graph_path = (
            GRAPHS
            / graph_file
        )

        graph = json.loads(
            graph_path.read_text()
        )

        graph_cache[
            graph_file
        ] = graph_frames(
            graph
        )

    frames = graph_cache[
        graph_file
    ]

    frame_ids = evidence_frame_ids(
        record
    )

    outputs = []

    for idx, fid in enumerate(
        frame_ids
    ):

        frame = frames.get(
            fid
        )

        if not frame:
            continue

        filename = attrs(
            frame
        ).get(
            "filename"
        )

        if not filename:
            continue

        src = (
            NUSCENES_ROOT
            / filename
        )

        if not src.exists():
            continue

        out = (
            DECISION_IMAGE_DIR
            / (
                hashlib.sha256(
                    (
                        qid
                        + "|"
                        + fid
                    ).encode(
                        "utf-8"
                    )
                ).hexdigest()[:16]
                + ".jpg"
            )
        )

        if not out.exists():

            Image.open(
                src
            ).convert(
                "RGB"
            ).save(
                out,
                quality=90,
            )

        outputs.append({
            "frame_id":
                fid,

            "path":
                str(
                    out.relative_to(
                        OUTDIR
                    )
                ),

            "source_filename":
                filename,
        })

    return outputs


def make_qa_sample(
    records
):

    buckets = defaultdict(
        list
    )

    for record in records:

        qi = record[
            "question_instance"
        ]

        key = (
            qi[
                "question_family"
            ],
            qi.get(
                "location",
                "UNKNOWN",
            ),
        )

        buckets[
            key
        ].append(
            record
        )

    for key in buckets:

        buckets[key].sort(
            key=lambda r:
                stable_hash(
                    r[
                        "question_instance"
                    ][
                        "id"
                    ]
                )
        )

    keys = sorted(
        buckets
    )

    cursor = {
        k: 0
        for k in keys
    }

    sample = []

    while (
        len(sample)
        < QA_SAMPLE_SIZE
    ):

        moved = False

        for key in keys:

            i = cursor[
                key
            ]

            if (
                i
                >= len(
                    buckets[
                        key
                    ]
                )
            ):
                continue

            sample.append(
                buckets[
                    key
                ][i]
            )

            cursor[
                key
            ] += 1

            moved = True

            if (
                len(sample)
                >= QA_SAMPLE_SIZE
            ):
                break

        if not moved:
            break

    return sample


def render_target_html(
    target
):

    original = target.get(
        "construction_original_copy"
    )

    boxed = target.get(
        "construction_boxed_copy"
    )

    descriptors = ", ".join(
        target.get(
            "query_safe_graph_descriptors",
            [],
        )
    )

    return f"""
    <div class="target">

      <h3>
        Target {html.escape(target["role"])}
      </h3>

      <div class="images">

        <div>
          <b>Original benchmark image</b>
          <img src="{html.escape(original)}">
        </div>

        <div>
          <b>Construction-only box</b>
          <img src="{html.escape(boxed)}">
        </div>

      </div>

      <table>

        <tr>
          <th>Graph category</th>
          <td>
            {html.escape(str(target.get("graph_category")))}
          </td>
        </tr>

        <tr>
          <th>Same-type count</th>
          <td>
            {html.escape(str(target.get("same_type_count")))}
          </td>
        </tr>

        <tr>
          <th>VLM appearance</th>
          <td>
            <b>{html.escape(str(target.get("appearance_description")))}</b>
          </td>
        </tr>

        <tr>
          <th>Safe graph descriptors</th>
          <td>
            {html.escape(descriptors)}
          </td>
        </tr>

        <tr>
          <th>Final expression</th>
          <td>
            <b>{html.escape(str(target.get("referring_expression")))}</b>
          </td>
        </tr>

        <tr>
          <th>Uniqueness validator</th>
          <td>
            {html.escape(str(target.get("uniqueness_validation")))}
          </td>
        </tr>

      </table>

    </div>
    """


def render_decision_html(
    images
):

    if not images:

        return """
        <div class="warning">
          No decision evidence images could be resolved.
        </div>
        """

    image_blocks = []

    for i, item in enumerate(
        images,
        start=1,
    ):

        image_blocks.append(
            f"""
            <div>
              <b>Evidence frame {i}</b>
              <img src="{html.escape(item["path"])}">
              <div class="small">
                {html.escape(item["source_filename"])}
              </div>
            </div>
            """
        )

    return f"""
    <div class="decision-scene">

      <h3>
        Decision evidence — unboxed benchmark frames
      </h3>

      <div class="decision-images">
        {''.join(image_blocks)}
      </div>

    </div>
    """


def write_html(
    sample
):

    graph_cache = {}

    cards = []

    for i, record in enumerate(
        sample,
        start=1,
    ):

        qi = record[
            "question_instance"
        ]

        qmeta = record[
            "track_a_question"
        ]

        family = qi[
            "question_family"
        ]

        if (
            family
            == "QF_EVIDENCE_CONDITIONED_DECISION"
        ):

            decision_images = (
                copy_decision_images(
                    record,
                    graph_cache,
                )
            )

            evidence_html = (
                render_decision_html(
                    decision_images
                )
            )

        else:

            evidence_html = "".join(
                render_target_html(
                    target
                )
                for target
                in qmeta.get(
                    "targets",
                    []
                )
            )

        cards.append(
            f"""
            <section
              class="card"
              data-qid="{html.escape(qi["id"])}">

              <h2>
                #{i} —
                {html.escape(family)}
              </h2>

              <p>
                <b>
                  {html.escape(qi["id"])}
                </b>
                &nbsp;&nbsp;
                {html.escape(str(qi.get("location", "")))}
              </p>

              {evidence_html}

              <div class="question">
                <b>FINAL QUESTION</b><br>
                {html.escape(qmeta["question"])}
              </div>

              <div class="answer">
                <b>SEMANTIC REFERENCE</b><br>
                {html.escape(str(qmeta["semantic_reference_answer"]))}
              </div>

              <div class="review">

                <label>
                  <input type="checkbox" value="GOOD">
                  GOOD
                </label>

                <label>
                  <input type="checkbox" value="AMBIGUOUS_REFERENT">
                  AMBIGUOUS_REFERENT
                </label>

                <label>
                  <input type="checkbox" value="WRONG_APPEARANCE">
                  WRONG_APPEARANCE
                </label>

                <label>
                  <input type="checkbox" value="ANSWER_LEAK">
                  ANSWER_LEAK
                </label>

                <label>
                  <input type="checkbox" value="BAD_QUESTION">
                  BAD_QUESTION
                </label>

                <label>
                  <input type="checkbox" value="OTHER">
                  OTHER
                </label>

                <br><br>

                <textarea
                  rows="2"
                  placeholder="Optional note"></textarea>

              </div>

            </section>
            """
        )

    page = f"""
<!DOCTYPE html>

<html>

<head>

<meta charset="utf-8">

<title>
DriveAnswer Track A Question QA v1
</title>

<style>

body {{
  font-family: Arial, sans-serif;
  max-width: 1500px;
  margin: 20px auto;
  padding: 0 18px;
  background: #f5f5f5;
}}

.toolbar {{
  position: sticky;
  top: 0;
  z-index: 100;
  background: white;
  border: 1px solid #aaa;
  padding: 12px;
}}

.card {{
  background: white;
  padding: 20px;
  margin: 24px 0;
  border: 1px solid #ccc;
  border-radius: 8px;
}}

.target,
.decision-scene {{
  margin-top: 16px;
  border-top: 1px solid #ddd;
  padding-top: 14px;
}}

.images {{
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 14px;
}}

.decision-images {{
  display: grid;
  grid-template-columns:
    repeat(auto-fit, minmax(320px, 1fr));
  gap: 12px;
}}

img {{
  width: 100%;
  max-height: 460px;
  object-fit: contain;
  background: #111;
}}

table {{
  width: 100%;
  border-collapse: collapse;
  margin-top: 10px;
}}

th, td {{
  border: 1px solid #ddd;
  padding: 8px;
  text-align: left;
}}

th {{
  width: 250px;
  background: #eee;
}}

.question,
.answer {{
  margin-top: 16px;
  padding: 14px;
  background: #f2f2f2;
  font-size: 18px;
}}

.review {{
  margin-top: 16px;
  padding: 12px;
  border: 2px dashed #888;
}}

.review label {{
  margin-right: 12px;
}}

textarea {{
  width: 98%;
}}

button {{
  padding: 8px 14px;
  margin-right: 10px;
}}

.small {{
  font-size: 11px;
  color: #666;
}}

.warning {{
  padding: 12px;
  background: #fff3cd;
  border: 1px solid #d6b656;
}}

</style>


<script>

function collectReviews() {{

  const out = [];

  document.querySelectorAll(
    '.card'
  ).forEach(card => {{

    const labels = [];

    card.querySelectorAll(
      'input[type="checkbox"]:checked'
    ).forEach(cb => {{
      labels.push(cb.value);
    }});

    out.push({{
      question_id:
        card.dataset.qid,

      labels:
        labels,

      notes:
        card.querySelector(
          'textarea'
        ).value
    }});

  }});

  return out;
}}


function saveReviews() {{

  localStorage.setItem(
    'driveanswer_track_a_question_qa_v1',
    JSON.stringify(
      collectReviews()
    )
  );

  alert(
    'Reviews saved in browser.'
  );
}}


function loadReviews() {{

  const raw =
    localStorage.getItem(
      'driveanswer_track_a_question_qa_v1'
    );

  if (!raw) return;

  const records =
    JSON.parse(raw);

  const lookup = {{}};

  records.forEach(r => {{
    lookup[
      r.question_id
    ] = r;
  }});

  document.querySelectorAll(
    '.card'
  ).forEach(card => {{

    const r =
      lookup[
        card.dataset.qid
      ];

    if (!r) return;

    card.querySelectorAll(
      'input[type="checkbox"]'
    ).forEach(cb => {{

      cb.checked =
        r.labels.includes(
          cb.value
        );

    }});

    card.querySelector(
      'textarea'
    ).value =
      r.notes || '';

  }});
}}


function exportReviews() {{

  const blob =
    new Blob(
      [
        JSON.stringify(
          collectReviews(),
          null,
          2
        )
      ],
      {{
        type:
          'application/json'
      }}
    );

  const url =
    URL.createObjectURL(
      blob
    );

  const a =
    document.createElement(
      'a'
    );

  a.href = url;

  a.download =
    'driveanswer_track_a_question_qa_v1_reviews.json';

  a.click();

  URL.revokeObjectURL(
    url
  );
}}


window.onload =
  loadReviews;

</script>

</head>


<body>

<div class="toolbar">

  <b>
    DriveAnswer Track A — post-construction QA
  </b>

  &nbsp;&nbsp;

  <button onclick="saveReviews()">
    Save Reviews
  </button>

  <button onclick="exportReviews()">
    Export Reviews
  </button>

</div>

<h1>
DriveAnswer Track A Question QA v1
</h1>

<p>
Construction boxes are never shown to benchmark models.
Decision questions show their actual unboxed evidence frames.
</p>

{''.join(cards)}

</body>

</html>
"""

    QA_HTML.write_text(
        page
    )


def main():

    DECISION_IMAGE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []

    with INPUT.open() as f:

        for line in f:

            line = line.strip()

            if line:

                records.append(
                    json.loads(
                        line
                    )
                )

    sample = make_qa_sample(
        records
    )

    write_html(
        sample
    )

    print(
        "QA sample:",
        len(sample)
    )

    print(
        "Rebuilt:"
    )

    print(
        QA_HTML
    )


if __name__ == "__main__":
    main()
