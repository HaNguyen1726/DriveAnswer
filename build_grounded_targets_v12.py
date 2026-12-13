#!/usr/bin/env python3
"""Conservative DriveAnswer train/val grounding target extraction.

Uses construction boxes only if their source frame exactly matches an
observation provided to the model. Never reads frozen test or test gold.
Does not invent temporal support, weak visible targets or reasoning chains.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

FAMILIES = [
    'QF_CROSS_VIEW_RECOVERY', 'QF_SPATIAL_RELATION',
    'QF_TEMPORAL_RECOVERY', 'QF_MAP_RELATION',
    'QF_MOTION_STATE', 'QF_TEMPORAL_RELATION',
    'QF_EVIDENCE_CONDITIONED_DECISION'
]

def read_jsonl(p):
    with p.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def match_frame(target, frames):
    # Require exact frame ID or normalized image path identity.
    cfid = target.get('construction_frame_id')
    cfile = target.get('construction_filename')
    for i, frame in enumerate(frames, start=1):
        f_id = frame.get('frame_id')
        f_file = frame.get('filename') or frame.get('image_path')
        if (cfid and f_id and f_id == cfid) or (
            cfile and f_file and (f_file == cfile or str(f_file).endswith('/' + cfile))
        ):
            return i, frame
    return None, None

def box_valid(box, frame):
    if not isinstance(box, (list,tuple)) or len(box) != 4:
        return False
    try:
        x1,y1,x2,y2 = map(float,box)
    except (TypeError, ValueError):
        return False
    if not (0 <= x1 < x2 and 0 <= y1 < y2):
        return False
    w,h = frame.get('width'),frame.get('height')
    if w and h and (x2 > float(w)+1 or y2 > float(h)+1):
        return False
    return True

def extract(row, condition):
    payload = row.get(condition) or {}
    frames = payload.get('frames') or []
    meta = row.get('track_a_question_metadata') or {}
    targets = meta.get('targets') or []
    actors=[]
    issues=[]
    if not targets:
        issues.append('NO_TARGET_METADATA')
    for target in targets:
        idx, frame = match_frame(target, frames)
        if idx is None:
            issues.append('CONSTRUCTION_FRAME_NOT_SUPPLIED')
            continue
        b=target.get('bbox_xyxy')
        if not box_valid(b,frame):
            issues.append('INVALID_CONSTRUCTION_BOX')
            continue
        actors.append({
            'role':target.get('role'),
            'observation_index':idx,
            'bbox_xyxy':[round(float(v),3) for v in b],
            'coordinate_system':'original_image_pixels',
            'source':'matched_construction_frame',
            'referring_expression':target.get('referring_expression')
        })
    # The example may involve two actors. A partial list cannot serve as full
    # multi-actor supervision. Mark it as partial, do not assume completeness.
    completeness=bool(targets) and len(actors)==len(targets)
    if targets and not completeness:
        issues.append('INCOMPLETE_ACTOR_COVERAGE')
    return actors, sorted(set(issues)), completeness, len(targets)

def build_row(row,cond):
    source=row.get(cond) or {}
    actors, issues, complete, n_targets = extract(row,cond)
    answer = source.get('reference_answer')
    if answer is None and cond=='strong':
        answer=row.get('world_answer')
    # Grounding annotation is for supervision only, never a model input.
    return {
        'question_id':row['question_id'],
        'question_family':row['question_family'],
        'scene_token':row.get('scene_token'),
        'split':row.get('split'),
        'condition':cond,
        'question':row['question'],
        'frames':source.get('frames') or [],
        'answer_target':answer if cond=='strong' else 'ABSTAIN',
        'sufficient_evidence':cond=='strong',
        'actors_gold': actors,
        'actor_target_count': n_targets,
        'full_actor_grounding_available':complete,
        'evidence_indices_gold':[a['observation_index'] for a in actors] if complete else [],
        'evidence_annotation_scope':'construction-frame localization only; not verified causal reasoning',
        'missing_evidence_target':None if cond=='strong' else 'Insufficient observations to establish the answer',
        'grounding_issues':issues,
        'eligible_for_full_grounded_training': cond=='strong' and complete,
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--train',required=True,type=Path)
    ap.add_argument('--val',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    summary={}
    for split,path in [('train',args.train),('val',args.val)]:
        count=Counter()
        by_family=defaultdict(Counter)
        out=args.out/(split+'_structured_candidates.jsonl')
        with out.open('w') as f:
            for row in read_jsonl(path):
                family=row.get('question_family','UNKNOWN')
                assert row.get('split')==split, f'Split mismatch {row.get("question_id")}'
                for cond in ('strong','weak'):
                    if not row.get(cond):
                        raise ValueError(f'Missing {cond} for {row.get("question_id")}')
                    obj=build_row(row,cond)
                    f.write(json.dumps(obj,ensure_ascii=False)+'\n')
                    count['instances']+=1
                    by_family[family]['instances']+=1
                    if obj['full_actor_grounding_available']:
                        count['matched_actor_grounding']+=1
                        by_family[family]['matched_actor_grounding']+=1
                    if obj['eligible_for_full_grounded_training']:
                        count['strong_grounded_candidates']+=1
                        by_family[family]['strong_grounded_candidates']+=1
                    for issue in obj['grounding_issues']:
                        by_family[family][issue]+=1
        summary[split]={'counts':dict(count),'by_family':{k:dict(v) for k,v in sorted(by_family.items())}, 'output':str(out)}
        print('\n',split, 'total instances',count['instances'],'matched actor groundings',count['matched_actor_grounding'])
        for fam,ct in sorted(by_family.items()):
            print(f'{fam:38s} instances={ct["instances"]:6d} full-actor={ct["matched_actor_grounding"]:6d} strong-eligible={ct["strong_grounded_candidates"]:6d}')
    (args.out/'coverage_audit.json').write_text(json.dumps(summary,indent=2))
    print('\nAUDIT:',args.out/'coverage_audit.json')
    print('IMPORTANT: This is a conservative candidate extraction, not validated full reasoning supervision.')

if __name__=='__main__':
    main()
