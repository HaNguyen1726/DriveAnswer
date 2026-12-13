# DriveAnswer

DriveAnswer is a benchmark for evaluating evidence sufficiency,
visual grounding, and selective answering in autonomous driving
vision-language models.

## Authors

- Nhat Ha Nguyen, Wichita State University
- Sudipta Chowdhury, Texas A&M University
- Lokesh Das, Wichita State University

## Dataset

DriveAnswer is constructed from nuScenes and contains:

- 20,151 paired questions (40,302 evaluation instances)
- Seven question families in the original corpus
- A restricted four-family test set of 2,362 paired questions
- A controlled identity diagnostic with 400 training and
  40 test questions, each evaluated under three conditions

## Repository structure

- graph_construction/: Original Stage-1 graph builder
- project/: Question construction and validation pipeline
- recovered_pipeline/: Additional construction scripts
- v11_evaluation/: Dataset manifests and evaluation code
- data/: Restricted test and identity diagnostic manifests
- results/: Identity diagnostic predictions and analysis

## Data access

Obtain the original nuScenes dataset from:
https://www.nuscenes.org/

Original camera images are not distributed in this repository.
Users must obtain nuScenes access under its applicable terms.

## Graph construction dependencies

pip install -r requirements-graph.txt

Additional model-specific dependencies are required for training
and inference. See environment_snapshot.txt for the captured
software environment.

## Intended use

DriveAnswer is intended for research on visual reasoning,
evidence sufficiency, grounding, and abstention. It is not
intended to certify autonomous driving system safety.

## Release status

This repository is currently a staging release.
Final policy-conditioned Decision artifacts, portable path
configuration, and reproduction instructions are being finalized.

## Licensing

The release remains subject to author approval and applicable
nuScenes licensing and redistribution terms.

## Dataset paths

Camera image references are relative to the nuScenes dataset root.
Configure the dataset root for your local installation before
running training or inference.
