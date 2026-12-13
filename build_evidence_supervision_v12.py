#!/usr/bin/env python3
"""DriveAnswer v1.2: auditable evidence-candidate supervision for seven families.

Uses only already-merged TRAIN/VAL grounded pairs. Never opens the frozen test set.
It DOES NOT claim camera projections prove visibility or reasoning. It separates:
  * candidate observations containing projected/constructed actor boxes
  * candidate evidence groups which meet minimal temporal/cross-view coverage
  * verified answer sufficiency (not established by this script)
No free-text reasoning or missing-evidence rationale is invented.
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

FAMILIES = {
    'QF_CROSS_VIEW_RECOVERY': ('cross_view', 2),
    'QF_SPATIAL_RELATION': ('single_frame', 1),
    'QF_TEMPORAL_RECOVERY': ('temporal', 2),
    'QF_MAP_RELATION': ('single_frame', 1),
    'QF_MOTION_STATE': ('temporal', 2),
    'QF_TEMPORAL_RELATION': ('temporal', 2),
    'QF_EVIDENCE_CONDITIONED_DECISION': ('temporal', 2),
}

def read_jsonl(path):
    with path.open(encoding='utf8') as f:
        for ln, line in enumerate(f, 1):
            if line.strip():
                try: yield json.loads(line)
                except Exception as e: raise ValueError(f'{path}:{ln}: {e}') from e

def image_key(f):
    s = str(f.get('filename') or f.get('image_path') or '').replace('\\', '/')
    k = s.find('samples/')
    return s[k:] if k >= 0 else s

def time_key(f):
    # frame-level data use time_index; Decision frames use step.
    if f.get('time_index') is not None: return f['time_index']
    return f.get('step')

def good_box(b, f):
    if not isinstance(b, list) or len(b) != 4: return False
    try: x1,y1,x2,y2 = [float(v) for v in b]
    except (ValueError,TypeError): return False
    w, h = int(f.get('width') or 1600), int(f.get('height') or 900)
    return all(math.isfinite(v) for v in (x1,y1,x2,y2)) and 0 <= x1 < x2 <= w+1 and 0 <= y1 < y2 <= h+1

def build_instance(row):
    frames = row['frames']
    family = row['question_family']
    kind, minimum = FAMILIES[family]
    cond = row['condition']
    if cond not in ('strong', 'weak'): raise ValueError('Bad condition')
    if row.get('model_input_policy') != 'IMAGE_AND_QUESTION_ONLY_NO_GOLD_BOXES':
        raise ValueError(f'Input-leak risk {row["eval_instance_id"]}')
    by_observation = defaultdict(list)
    for a in row.get('actors_gold_candidate') or []:
        idx = a.get('observation_index')
        if not isinstance(idx, int) or idx < 1 or idx > len(frames):
            raise ValueError(f'Invalid observation index {row["eval_instance_id"]}')
        if not good_box(a.get('bbox_xyxy'), frames[idx-1]):
            raise ValueError(f'Invalid bounding box {row["eval_instance_id"]}')
        by_observation[idx].append(a)
    observed = sorted(by_observation)
    role_idx = defaultdict(set)
    for idx, actors in by_observation.items():
        for a in actors: role_idx[a.get('role', 'TARGET')].add(idx)
    # For multi-actor questions, both roles must be localized in at least one
    # image; merely having one box somewhere is not enough.
    expected_roles = {'A', 'B'} if family in ('QF_SPATIAL_RELATION','QF_TEMPORAL_RELATION') and row.get('actor_target_count') == 2 else set(role_idx)
    role_coverage = bool(expected_roles) and expected_roles.issubset(role_idx)
    if kind == 'cross_view':
        # Need same target role in >=2 different cameras (not two unrelated objects).
        coverage = any(len({frames[i-1].get('camera') for i in ix}) >= minimum for ix in role_idx.values())
    elif kind == 'temporal':
        # Need same target role in >=2 distinct times. For two-actor temporal
        # relations, require *both* roles to satisfy the temporal condition.
        coverage = bool(expected_roles) and all(
            len({time_key(frames[i-1]) for i in role_idx[role]}) >= minimum
            for role in expected_roles
        )
        if family == 'QF_EVIDENCE_CONDITIONED_DECISION':
            coverage = any(len({time_key(frames[i-1]) for i in ix}) >= minimum for ix in role_idx.values())
    else:
        coverage = role_coverage and any(expected_roles.issubset({a.get('role', 'TARGET') for a in actors})
                                         for actors in by_observation.values())
    # Even when coverage meets a minimal structural condition, geometric
    # projections are not visually verified and do NOT establish causal support.
    candidates = []
    for idx in observed:
        f = frames[idx-1]
        candidates.append({
            'observation_index': idx,
            'camera': f.get('camera'),
            'time_index_or_step': time_key(f),
            'image_key': image_key(f),
            'actor_roles': sorted({str(a.get('role','TARGET')) for a in by_observation[idx]}),
            'box_candidate_count': len(by_observation[idx]),
        })
    return {
        'eval_instance_id': row['eval_instance_id'],
        'question_id': row['question_id'],
        'question_family': family,
        'scene_token': row['scene_token'],
        'split': row['split'],
        'condition': cond,
        'answer_target': row['answer_target'],
        'actor_observation_candidates': candidates,
        'evidence_requirement': kind,
        'minimal_evidence_coverage_candidate': bool(coverage),
        'causal_evidence_verified': False,
        'evidence_loss_mask': False,
        'reasoning_loss_mask': False,
        'visual_sufficiency_verified': False,
        'weak_observability_label': 'UNKNOWN' if cond == 'weak' else None,
        'warning': 'ACTOR_PROJECTION_IS_NOT_CAUSAL_EVIDENCE',
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in-dir', type=Path, default=Path('v11_evaluation/decision_v12/grounded_supervision/seven_family_v12'))
    ap.add_argument('--out-dir', type=Path, default=Path('v11_evaluation/decision_v12/grounded_supervision/evidence_audit_v12'))
    ap.add_argument('--scene-splits', type=Path, default=Path('v11_integration/resplit_v11/scene_split.json'))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = [args.out_dir/f'{s}_evidence_candidates.jsonl' for s in ('train','val')] + [args.out_dir/'evidence_coverage.json']
    if any(p.exists() for p in paths): raise SystemExit('Output exists. Use a fresh --out-dir; refusing to overwrite.')
    scene_map = json.loads(args.scene_splits.read_text())
    report = {}
    scene_seen = {}
    for split in ('train', 'val'):
        total = Counter(); fams = defaultdict(Counter); seen = set()
        with (args.out_dir/f'{split}_evidence_candidates.jsonl').open('w', encoding='utf8') as out:
            for pair in read_jsonl(args.in_dir/f'{split}_pairs.jsonl'):
                qid, fam, scene = pair['question_id'], pair['question_family'], pair['scene_token']
                if fam not in FAMILIES or qid in seen or pair['split'] != split or scene_map.get(scene) != split:
                    raise ValueError(f'Family, duplication or split error: {qid}')
                if scene in scene_seen and scene_seen[scene] != split: raise ValueError(f'Scene leakage: {scene}')
                scene_seen[scene] = split
                seen.add(qid)
                total['pairs'] += 1; fams[fam]['pairs'] += 1
                for cond in ('strong','weak'):
                    inst = pair[cond]
                    if inst['question_id'] != qid or inst['question_family'] != fam or inst['condition'] != cond:
                        raise ValueError(f'Pair instance mismatch: {qid}')
                    result = build_instance(inst)
                    out.write(json.dumps(result, ensure_ascii=False) + '\n')
                    total[f'{cond}_with_box_candidate'] += bool(result['actor_observation_candidates'])
                    total[f'{cond}_meets_minimum_structural_coverage'] += result['minimal_evidence_coverage_candidate']
                    fams[fam][f'{cond}_meets_minimum_structural_coverage'] += result['minimal_evidence_coverage_candidate']
                    if cond == 'strong' and not result['actor_observation_candidates']: fams[fam]['no_actor_box'] += 1
        report[split] = {'counts':dict(total), 'families':{f:dict(fams[f]) for f in FAMILIES}}
        print(split,dict(total),flush=True)
        for f in FAMILIES:
            print(f'  {f:38} {dict(fams[f])}',flush=True)
    report['interpretation'] = {
        'minimum_structural_coverage_is_not_verified_causal_evidence': True,
        'all_evidence_and_reasoning_losses_remain_masked': True,
        'weak_no_annotation_does_not_mean_target_invisible': True,
        'next_step': 'Review stratified candidates to establish actual supporting observations; do not train evidence reasoning yet.',
    }
    (args.out_dir/'evidence_coverage.json').write_text(json.dumps(report, indent=2) + '\n')
    print('AUDIT:',args.out_dir/'evidence_coverage.json',flush=True)

if __name__ == '__main__': main()
