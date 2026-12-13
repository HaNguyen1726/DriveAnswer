#!/usr/bin/env python3
"""Merge seven-family DriveAnswer grounding *candidates* for train/val.

Inputs are the already generated with_motion structured candidates and the
Decision projections. This script NEVER opens test data or turns projections
into verified visibility, evidence sufficiency, or reasoning explanations.

Produces validated train/val pair manifests, supervised-instance manifests,
coverage audit, and a small smoke selection. Strong boxes are used only if
coordinates and supplied-observation identity can be checked.
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

FAMILIES = (
    'QF_CROSS_VIEW_RECOVERY', 'QF_SPATIAL_RELATION',
    'QF_TEMPORAL_RECOVERY', 'QF_MAP_RELATION', 'QF_MOTION_STATE',
    'QF_TEMPORAL_RELATION', 'QF_EVIDENCE_CONDITIONED_DECISION',
)
DECISION = 'QF_EVIDENCE_CONDITIONED_DECISION'

def read_jsonl(path):
    with path.open(encoding='utf-8') as fin:
        for line in fin:
            if line.strip():
                yield json.loads(line)

def frame_key(frame):
    value = frame.get('filename') or frame.get('image_path')
    if not value:
        return None
    s = str(value).replace('\\', '/')
    start = s.find('samples/')
    return s[start:] if start >= 0 else s

def valid_box(box, frame):
    if not isinstance(box, (tuple, list)) or len(box) != 4:
        return False
    try:
        x1, y1, x2, y2 = [float(v) for v in box]
    except (ValueError, TypeError):
        return False
    if not all(math.isfinite(x) for x in (x1,y1,x2,y2)):
        return False
    if not (0 <= x1 < x2 and 0 <= y1 < y2):
        return False
    w, h = frame.get('width'), frame.get('height')
    # NuScenes camera original images are 1600x900; Decision frames may omit size.
    w, h = (int(w) if w else 1600), (int(h) if h else 900)
    return x2 <= w + 1 and y2 <= h + 1

def dedup_actors(actors):
    seen = set(); result = []
    for a in actors:
        key = (a.get('role'), a['observation_index'], tuple(a['bbox_xyxy']))
        if key not in seen:
            result.append(a); seen.add(key)
    return result

def make_instance(base, projection, cond):
    frames = base.get('frames') or []
    family = base['question_family']
    issues = list(base.get('grounding_issues') or [])
    actors = []
    source = 'matched_construction_frame'
    if family == DECISION:
        source = 'nuscenes_3d_projection_candidate'
        source_frames = projection['conditions'][cond]['frames']
        if len(frames) != len(source_frames):
            raise ValueError(f"Decision frame count mismatch: {base['question_id']} {cond}")
        for i, (frame, cand) in enumerate(zip(frames, source_frames), 1):
            if cand.get('observation_index') != i or frame_key(frame) != frame_key(cand):
                raise ValueError(f"Decision exact image mismatch: {base['question_id']} {cond} frame {i}")
            if frame.get('camera') != cand.get('camera'):
                raise ValueError(f"Decision camera mismatch: {base['question_id']} {cond} frame {i}")
            box = cand.get('bbox_xyxy')
            if box is not None:
                if not valid_box(box, frame):
                    raise ValueError(f"Invalid Decision projected box: {base['question_id']} {cond} frame {i}")
                actors.append({
                    'role':'TARGET', 'observation_index':i,
                    'bbox_xyxy':[round(float(x), 3) for x in box],
                    'coordinate_system':'original_image_pixels',
                    'source':source,
                    'instance_token':projection['target_instance_token'],
                })
        if not actors:
            issues.append('NO_DECISION_PROJECTION')
        issues.append('DECISION_GEOMETRIC_VISIBILITY_UNVERIFIED')
        if cond == 'weak':
            issues.append('WEAK_ANNOTATION_ABSENCE_NOT_INVISIBILITY')
        complete = bool(actors) if cond == 'strong' else False
        n_targets = 1
    else:
        for a in base.get('actors_gold') or []:
            idx = a.get('observation_index')
            if not isinstance(idx, int) or not 1 <= idx <= len(frames):
                raise ValueError(f"Invalid observation index: {base['question_id']} {cond}")
            if not valid_box(a.get('bbox_xyxy'), frames[idx-1]):
                raise ValueError(f"Invalid construction box: {base['question_id']} {cond}")
            actors.append(a)
        complete = bool(base.get('full_actor_grounding_available'))
        n_targets = base.get('actor_target_count')
        if complete and (n_targets != len(actors) or n_targets < 1):
            raise ValueError(f"Invalid full actor coverage flag: {base['question_id']} {cond}")
    actors = dedup_actors(actors)
    if cond == 'weak':
        # Keep weak actors if actually annotated, but absence is UNKNOWN, not negative.
        complete = False
    evidence = sorted({a['observation_index'] for a in actors})
    answer = base.get('answer_target')
    if cond == 'strong' and answer in (None, 'ABSTAIN'):
        raise ValueError(f"Missing strong semantic target: {base['question_id']}")
    if cond == 'weak' and answer != 'ABSTAIN':
        raise ValueError(f"Weak answer not ABSTAIN: {base['question_id']}")
    return {
        'eval_instance_id': f"{base['question_id']}::{cond}",
        'question_id': base['question_id'],
        'question_family': family,
        'scene_token': base.get('scene_token'),
        'split': base.get('split'),
        'condition': cond,
        'question': base['question'],
        'frames': frames,
        'answer_target': answer,
        'actors_gold_candidate': actors,
        'actor_target_count': n_targets,
        'strong_actor_candidate_complete': bool(complete),
        'observation_indices_with_boxes': evidence,
        'box_annotation_status': ('GEOMETRIC_CANDIDATE_NOT_VISUALLY_VERIFIED'
            if family == DECISION else 'CONSTRUCTION_CANDIDATE_NOT_VISUALLY_VERIFIED'),
        'evidence_reasoning_status': 'UNVERIFIED',
        'sufficiency_from_benchmark_condition': cond == 'strong',
        'sufficiency_visual_verification_status': 'NOT_ESTABLISHED_BY_THIS_MERGE',
        'grounding_loss_mask': bool(cond == 'strong' and complete),
        'answer_loss_mask': True,
        'evidence_reasoning_loss_mask': False,
        'grounding_issues': sorted(set(issues)),
        'model_input_policy': 'IMAGE_AND_QUESTION_ONLY_NO_GOLD_BOXES',
    }

def unique_index(path, split, kind):
    index = {}
    for row in read_jsonl(path):
        if row.get('split') != split:
            raise ValueError(f'{kind} split mismatch: {row.get("question_id")}')
        key = row['question_id']
        if key in index:
            raise ValueError(f'{kind} duplicate ID: {key}')
        index[key] = row
    return index

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--six', type=Path,
        default=Path('v11_evaluation/decision_v12/grounded_supervision/with_motion'))
    ap.add_argument('--decision', type=Path,
        default=Path('v11_evaluation/decision_v12/grounded_supervision/decision_full'))
    ap.add_argument('--scene-splits', type=Path,
        default=Path('v11_integration/resplit_v11/scene_split.json'))
    ap.add_argument('--out', type=Path,
        default=Path('v11_evaluation/decision_v12/grounded_supervision/seven_family_v12'))
    ap.add_argument('--smoke-per-family', type=int, default=2)
    args = ap.parse_args()
    planned = [args.out / f'{split}_{suffix}.jsonl'
        for split in ('train','val') for suffix in ('instances','pairs')]
    planned += [args.out/'coverage_audit.json', args.out/'train_smoke_pairs.jsonl']
    if any(x.exists() for x in planned):
        raise SystemExit('Refusing to overwrite existing outputs; choose a new --out directory')
    for split in ('train','val'):
        for path in (args.six/f'{split}_structured_candidates.jsonl',
                     args.decision/f'{split}_decision_candidate_boxes.jsonl'):
            if not path.exists():
                raise SystemExit(f'Missing source: {path}')
    scene_splits = json.loads(args.scene_splits.read_text())
    if not isinstance(scene_splits, dict):
        raise ValueError('Scene-split file must map scene token to split')
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    smoke = defaultdict(list)
    seen_scenes = {}
    for split in ('train','val'):
        sixpath = args.six / f'{split}_structured_candidates.jsonl'
        decpath = args.decision / f'{split}_decision_candidate_boxes.jsonl'
        decisions = unique_index(decpath, split, 'Decision projections')
        pairs = defaultdict(dict)
        for obj in read_jsonl(sixpath):
            if obj.get('split') != split or obj['question_family'] not in FAMILIES:
                raise ValueError('Wrong split or unknown family')
            qid = obj['question_id']; cond = obj['condition']
            if cond not in ('strong','weak') or cond in pairs[qid]:
                raise ValueError(f'Duplicate or unknown condition: {qid} {cond}')
            pairs[qid][cond] = obj
        if any(len(x)!=2 for x in pairs.values()):
            raise ValueError('Missing strong/weak instance in source')
        decision_ids = {qid for qid, rows in pairs.items()
                        if rows['strong']['question_family'] == DECISION}
        if set(decisions) != decision_ids:
            raise ValueError(f'Decision pair ID mismatch in {split}: '
                             f'missing {len(decision_ids-set(decisions))} '
                             f'extra {len(set(decisions)-decision_ids)}')
        counts = Counter(); families = defaultdict(Counter)
        with (args.out/f'{split}_instances.jsonl').open('w') as instances_out, \
             (args.out/f'{split}_pairs.jsonl').open('w') as pairs_out:
            for qid, raw in pairs.items():
                strong, weak = raw['strong'], raw['weak']
                if strong['question_family'] != weak['question_family'] or \
                   strong['scene_token'] != weak['scene_token']:
                    raise ValueError(f'Pair mismatch: {qid}')
                scene = strong['scene_token']
                if scene_splits.get(scene) != split:
                    raise ValueError(f'Scene split leak: {qid}, {scene}')
                if scene in seen_scenes and seen_scenes[scene] != split:
                    raise ValueError(f'Scene overlaps train/val: {scene}')
                seen_scenes[scene] = split
                family = strong['question_family']; projection = decisions.get(qid)
                if projection and (projection['scene_token'] != scene or
                                   projection['question_family'] != family):
                    raise ValueError(f'Decision identity mismatch {qid}')
                a = make_instance(strong, projection, 'strong')
                b = make_instance(weak, projection, 'weak')
                for instance in (a,b):
                    instances_out.write(json.dumps(instance,ensure_ascii=False)+'\n')
                    counts['instances'] += 1
                pair = {'question_id':qid, 'question_family':family,
                        'scene_token':scene, 'split':split,
                        'strong':a,'weak':b,
                        'grounding_candidate_complete':a['grounding_loss_mask'],
                        'reasoning_supervision_ready':False}
                pairs_out.write(json.dumps(pair,ensure_ascii=False)+'\n')
                counts['pairs']+=1; families[family]['pairs']+=1
                if a['grounding_loss_mask']:
                    counts['strong_grounding_candidates']+=1
                    families[family]['strong_grounding_candidates']+=1
                else:
                    counts['strong_grounding_missing']+=1
                    families[family]['strong_grounding_missing']+=1
                counts['strong_projected_or_annotated_boxes']+=len(a['actors_gold_candidate'])
                counts['weak_box_candidates']+=len(b['actors_gold_candidate'])
                if len(smoke[family]) < args.smoke_per_family and split=='train':
                    smoke[family].append(pair)
        summary[split] = {
            'counts':dict(counts),
            'families':{k:dict(v) for k,v in sorted(families.items())},
            'unique_scenes':len({s for s,label in seen_scenes.items() if label == split}),
        }
        print(split, dict(counts),flush=True)
        for fam in FAMILIES:
            ct=families[fam]
            print(f'  {fam:38} pairs={ct["pairs"]:5} grounding={ct["strong_grounding_candidates"]:5} missing={ct["strong_grounding_missing"]:4}',flush=True)
    with (args.out/'train_smoke_pairs.jsonl').open('w') as f:
        for fam in FAMILIES:
            for p in smoke[fam]:
                f.write(json.dumps(p,ensure_ascii=False)+'\n')
    (args.out/'coverage_audit.json').write_text(json.dumps({
        'status':'CANDIDATE_MERGE_ONLY_NOT_FULL_REASONING_SUPERVISION',
        'model_inputs_must_exclude_ground_truth':True,
        'reasoning_and_weak_observability_not_verified':True,
        'coverage':summary,
    },indent=2)+'\n')
    print('AUDIT:',args.out/'coverage_audit.json')
    print('SMOKE:',args.out/'train_smoke_pairs.jsonl')
    print('NEXT: review supervision quality before training a full reasoning model.')

if __name__ == '__main__':
    main()
