# DRIVEANSWER Stage-I v2

This revision corrects the nine issues found in the first full-mini run.

## Corrections implemented

1. Sparse Layer-2A graph: all ego-agent links, but agent-agent links only within 15 m.
2. Dynamic agents are separated from cones, barriers, racks, and debris by `entity_role`.
3. Boundary clipping is measured by visible fraction rather than any border contact.
4. Temporal support requires actual visibility of the same track in another frame.
5. Cross-view support targets an `ObservationConfiguration`, not duplicate individual frames.
6. Negative `outside_view_in` edges are removed; absent cameras are stored as node attributes.
7. Audit buckets use unique anchor-time dynamic agents.
8. Diagnostics separate graph-local occurrences from unique source tokens.
9. Unused local map regions are pruned.

## Smoke test

```bash
source ~/venv/bin/activate
CODE="$HOME/Desktop/nuscenes/driveanswer_stage1_v2"
DATA="$HOME/Desktop/nuscenes/v1.0-mini"
OUT="$HOME/Desktop/nuscenes/driveanswer_stage1_v2_output"

python "$CODE/stage1_v2.py" build \
  --dataroot "$DATA" \
  --version v1.0-mini \
  --output "$OUT" \
  --history 2 \
  --future 2 \
  --agent-radius-m 45 \
  --agent-pair-radius-m 15 \
  --map-radius-m 45 \
  --max-samples 5
```

## Full build

```bash
python "$CODE/stage1_v2.py" build \
  --dataroot "$DATA" \
  --version v1.0-mini \
  --output "$OUT" \
  --history 2 \
  --future 2 \
  --agent-radius-m 45 \
  --agent-pair-radius-m 15 \
  --map-radius-m 45
```

## Diagnostics

```bash
python "$CODE/stage1_v2.py" diagnose \
  --graphs-dir "$OUT/graphs" \
  --output "$OUT/diagnostics_v2.json"
```

## Audit selection

```bash
python "$CODE/stage1_v2.py" sample-audit \
  --graphs-dir "$OUT/graphs" \
  --output "$OUT/audit" \
  --per-bucket 20
```

## Observation triage

```bash
python "$CODE/stage1_v2.py" triage \
  --graphs-dir "$OUT/graphs" \
  --output "$OUT/observation_triage_v2.jsonl" \
  --small-pixel-height 14 \
  --expert-visible-fraction 0.40
```
