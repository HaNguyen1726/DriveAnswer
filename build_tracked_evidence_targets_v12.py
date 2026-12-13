#!/usr/bin/env python3
"""Join tracked geometry to seven-family TRAIN/VAL pairs, with explicit evidence masks.

Actor boxes/indices are GEOMETRIC CANDIDATES, not verified causal evidence.
The sole supervised observation set is named actor_observation_candidates; no
causal evidence or free-text reasoning is supervised. Never reads frozen test.
"""
import argparse, json, math, copy
from pathlib import Path
from collections import Counter, defaultdict

FAMS=('QF_CROSS_VIEW_RECOVERY','QF_SPATIAL_RELATION','QF_TEMPORAL_RECOVERY','QF_MAP_RELATION','QF_MOTION_STATE','QF_TEMPORAL_RELATION','QF_EVIDENCE_CONDITIONED_DECISION')
TEMP={'QF_TEMPORAL_RECOVERY','QF_MOTION_STATE','QF_TEMPORAL_RELATION','QF_EVIDENCE_CONDITIONED_DECISION'}

def read(p):
    with p.open() as f:
        for i,s in enumerate(f,1):
            if s.strip():
                try: yield json.loads(s)
                except Exception as e: raise ValueError(f'{p}:{i}: {e}') from e

def valid(a,frames):
    i=a.get('observation_index'); b=a.get('bbox_xyxy'); role=a.get('role')
    if not isinstance(i,int) or not 1<=i<=len(frames) or not role or not isinstance(b,list) or len(b)!=4:return False
    try: x1,y1,x2,y2=map(float,b)
    except (ValueError,TypeError):return False
    w=frames[i-1].get('width') or 1600;h=frames[i-1].get('height') or 900
    return all(map(math.isfinite,(x1,y1,x2,y2))) and 0<=x1<x2<=int(w)+1 and 0<=y1<y2<=int(h)+1

def coverage(family,frames,boxes,actor_count):
    by_role=defaultdict(set)
    for a in boxes:by_role[str(a['role'])].add(a['observation_index'])
    if family=='QF_CROSS_VIEW_RECOVERY':
        return any(len({frames[i-1].get('camera') for i in ix})>=2 for ix in by_role.values())
    if family in TEMP:
        roles={'A','B'} if family=='QF_TEMPORAL_RELATION' and actor_count==2 else set(by_role)
        return bool(roles) and all(len({frames[i-1].get('time_index') if frames[i-1].get('time_index') is not None else frames[i-1].get('step') for i in by_role.get(r,set())})>=2 for r in roles)
    if family=='QF_SPATIAL_RELATION' and actor_count==2:
        return any({'A','B'}.issubset({a['role'] for a in boxes if a['observation_index']==i}) for i in range(1,len(frames)+1))
    return bool(boxes)

def merge_condition(base,track,matched,cond):
    row=copy.deepcopy(base)
    if row.get('model_input_policy')!='IMAGE_AND_QUESTION_ONLY_NO_GOLD_BOXES':raise ValueError('Input label leakage policy mismatch')
    orig=row.get('actors_gold_candidate') or []
    tracked=track.get('actors_gold_candidate') or []
    if len(tracked)<len(orig):raise ValueError('Tracker dropped original boxes')
    keys={(a['role'],a['observation_index'],tuple(a['bbox_xyxy'])) for a in orig}
    for a in tracked:
        if not valid(a,row['frames']):raise ValueError('Invalid projected box')
    if not keys.issubset({(a['role'],a['observation_index'],tuple(a['bbox_xyxy'])) for a in tracked}):raise ValueError('Tracker altered original boxes')
    # Projected boxes may overlap; use exact role/image/coords deduplication.
    seen=set();boxes=[]
    for a in tracked:
        k=(a['role'],a['observation_index'],tuple(a['bbox_xyxy']))
        if k not in seen: boxes.append(a);seen.add(k)
    boxes.sort(key=lambda a:(a['observation_index'],a['role']))
    row['actors_gold_candidate']=boxes
    row['observation_indices_with_boxes']=sorted({a['observation_index'] for a in boxes})
    row['actor_observation_candidates']=[{'role':r,'observation_indices':sorted({a['observation_index'] for a in boxes if a['role']==r})} for r in sorted({a['role'] for a in boxes})]
    row['minimal_structural_evidence_coverage_candidate']=coverage(row['question_family'],row['frames'],boxes,row.get('actor_target_count'))
    row['causal_evidence_verified']=False
    row['evidence_reasoning_loss_mask']=False
    row['evidence_loss_mask']=False
    row['reasoning_loss_mask']=False
    row['visual_sufficiency_verified']=False
    row['box_annotation_status']='TRACKED_GEOMETRIC_CANDIDATE_NOT_VISUALLY_VERIFIED'
    row['weak_observability_label']='UNKNOWN' if cond=='weak' else None
    row['identity_match_available']=bool(matched)
    row['identity_issues']=[]
    # Only the original verified construction-completeness boolean licenses the
    # box-output CE mask; tracking does not upgrade unknown supervision.
    row['grounding_loss_mask']=bool(base.get('grounding_loss_mask')) if cond=='strong' else False
    return row

def main():
    p=argparse.ArgumentParser()
    root=Path('v11_evaluation/decision_v12/grounded_supervision')
    p.add_argument('--pairs',type=Path,default=root/'seven_family_v12')
    p.add_argument('--tracks',type=Path,default=root/'actor_tracks_v12')
    p.add_argument('--out',type=Path,default=root/'evidence_targets_v12')
    p.add_argument('--per-family-smoke',type=int,default=2)
    args=p.parse_args()
    outputs=[args.out/f'{s}_pairs.jsonl' for s in ('train','val')]+[args.out/'train_smoke_pairs.jsonl',args.out/'evidence_coverage.json']
    if any(x.exists() for x in outputs):raise SystemExit('Outputs exist; choose a fresh --out (non-destructive)')
    args.out.mkdir(parents=True,exist_ok=True)
    report={};smoke=defaultdict(list);splits_seen={}
    for split in ('train','val'):
        counts=Counter();families=defaultdict(Counter)
        track_iter=iter(read(args.tracks/f'{split}_tracked_candidates.jsonl'))
        with (args.out/f'{split}_pairs.jsonl').open('w') as dst:
            for pair in read(args.pairs/f'{split}_pairs.jsonl'):
                tr=next(track_iter,None)
                if tr is None:raise ValueError(f'Tracker missing pair {pair["question_id"]}')
                for key in ('question_id','question_family','scene_token','split'):
                    if pair[key]!=tr[key]:raise ValueError(f'Wrong tracking join {key}: {pair["question_id"]}')
                if pair['split']!=split or pair['question_family'] not in FAMS:raise ValueError('Bad split or family')
                scene=pair['scene_token']
                if scene in splits_seen and splits_seen[scene]!=split:raise ValueError('Scene leakage')
                splits_seen[scene]=split
                out={k:pair[k] for k in ('question_id','question_family','scene_token','split')}
                fam=pair['question_family']; families[fam]['pairs']+=1;counts['pairs']+=1
                for cond in ('strong','weak'):
                    row=merge_condition(pair[cond],tr['conditions'][cond],tr.get('matched_instance_tokens_by_role'),cond)
                    out[cond]=row
                    families[fam][f'{cond}_structural_covered']+=int(row['minimal_structural_evidence_coverage_candidate'])
                    counts[f'{cond}_structural_covered']+=int(row['minimal_structural_evidence_coverage_candidate'])
                    counts[f'{cond}_boxes']+=len(row['actors_gold_candidate'])
                    counts[f'{cond}_box_supervision_eligible']+=int(row['grounding_loss_mask'])
                out['grounding_candidate_complete']=pair.get('grounding_candidate_complete',False)
                out['reasoning_supervision_ready']=False
                dst.write(json.dumps(out,ensure_ascii=False)+'\n')
                if split=='train' and len(smoke[fam])<args.per_family_smoke and out['strong']['grounding_loss_mask']:
                    smoke[fam].append(out)
            if next(track_iter,None) is not None:raise ValueError('Unmatched extra tracking records')
        report[split]={'counts':dict(counts),'families':{fam:dict(families[fam]) for fam in FAMS}}
        print(split,dict(counts),flush=True)
        for fam in FAMS:print(' ',fam,dict(families[fam]),flush=True)
    if any(len(smoke[f])!=args.per_family_smoke for f in FAMS):raise ValueError('Insufficient eligible smoke pairs per family')
    with (args.out/'train_smoke_pairs.jsonl').open('w') as dst:
        for fam in FAMS:
            for row in smoke[fam]:dst.write(json.dumps(row,ensure_ascii=False)+'\n')
    report['training_policy']={'actor_box_ce':'strong only, only original grounding_loss_mask=true','actor_observation_indices':'geometric supervision only','evidence_ce':False,'reasoning_ce':False,'weak_actor_absence_is_negative_label':False,'test_access':False,'visual_validation':'required before scientific claim'}
    (args.out/'evidence_coverage.json').write_text(json.dumps(report,indent=2)+'\n')
    print('AUDIT:',args.out/'evidence_coverage.json')
    print('SMOKE:',args.out/'train_smoke_pairs.jsonl')
if __name__=='__main__':main()
