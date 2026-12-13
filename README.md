# DriveAnswer

Benchmark for evidence sufficiency, visual grounding, and
selective answering in autonomous driving vision-language models.

## Authors

Nhat Ha Nguyen, Sudipta Chowdhury, Lokesh Das

## Data

- Canonical corpus: 20,151 questions, 40,302 instances.
- Restricted evaluation: 2,362 question pairs.
- Policy-conditioned Decision: 1,132 questions.
- Identity diagnostic: 400 training and 40 test questions.

## Repository

| Directory | Contents |
|---|---|
| data/track_a_v1 | Original frozen corpus |
| data/identity | Controlled identity diagnostic |
| graph_construction | Stage-1 graph construction |
| project | Dataset construction and validation |
| recovered_pipeline | Additional construction modules |
| v11_evaluation | Evaluation manifests and scripts |
| results | Model predictions and analysis |

## Setup

Obtain nuScenes from https://www.nuscenes.org/.

Install graph construction dependencies:

    pip install -r requirements-graph.txt

Extract the canonical question manifest:

    gzip -dk data/track_a_v1/track_a_questions_v1.jsonl.gz

Image references are relative to the nuScenes root.
Original camera images are not distributed.

## Intended use

Non-commercial research on visual reasoning, grounding,
and evidence sufficiency.

## License

Dataset redistribution is subject to the applicable
nuScenes license and Terms of Use.

## Contact

hxnguyen18@shockers.wichita.edu
