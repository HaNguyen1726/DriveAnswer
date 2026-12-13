#!/usr/bin/env python3
"""DriveAnswer v1.2: extend TRAIN/VAL actor box candidates through supplied nuScenes frames.

No test access. Matches construction boxes to nuScenes instance IDs by exact-image
2D projected-box IoU, requires unambiguous matches; projects only into images
already present in the strong/weak pair. Existing labels are not overwritten.
All outputs are *geometric candidates*, NOT verified visibility/causal evidence.

Run: python track_actors_all_families_v12.py --limit 10 --out .../tracking_preview
Then run without --limit with a fresh --out.
"""
import argparse
import json
import math
from collections import Counter, defaultdict, OrderedDict
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes

DECISION = 'QF_EVIDENCE_CONDITIONED_DECISION'

def rows(p):
    with Path(p).open(encoding='utf8') as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try: yield json.loads(line)
                except Exception as exc: raise ValueError(f'{p}:{n}: {exc}') from exc

def image_key(f):
    s = str(f.get('filename') or f.get('image_path') or '').replace('\\','/')
    k = s.find('samples/')
    return s[k:] if k >= 0 else s

def valid_box(b, w, h):
    try:
        x1,y1,x2,y2=map(float,b)
        return (all(math.isfinite(x) for x in (x1,y1,x2,y2)) and
                0 <= x1 < x2 <= w + 1 and 0 <= y1 < y2 <= h + 1)
    except (TypeError, ValueError):
        return False

def iou(a,b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
    intersection=max(0,x2-x1)*max(0,y2-y1)
    area_a=(a[2]-a[0])*(a[3]-a[1]); area_b=(b[2]-b[0])*(b[3]-b[1])
    return intersection / max(1e-8,area_a+area_b-intersection)

def projected_bbox(box, intrinsic, width, height):
    corners=box.corners()
    if not np.all(np.isfinite(corners)) or np.any(corners[2,:] <= 0.1):
        return None
    p=np.asarray(intrinsic,dtype=float) @ corners
    xy=p[:2,:] / p[2:3,:]
    if not np.all(np.isfinite(xy)):
        return None
    x1,y1=xy.min(axis=1); x2,y2=xy.max(axis=1)
    if x2<=0 or y2<=0 or x1>=width or y1>=height:
        return None
    b=[max(0.,float(x1)),max(0.,float(y1)),min(float(width),float(x2)),min(float(height),float(y2))]
    if b[2]-b[0]<2 or b[3]-b[1]<2: return None
    return [round(v,3) for v in b]

class Projector:
    def __init__(self,nusc,cache_limit):
        self.nusc=nusc
        self.sd_by_filename={image_key({'filename':s['filename']}):s for s in nusc.sample_data
                             if s.get('sensor_modality')=='camera'}
        self.ann_to_instance={a['token']:a['instance_token'] for a in nusc.sample_annotation}
        self.cache=OrderedDict(); self.cache_limit=cache_limit

    def detections(self, frame, expected_scene):
        key=image_key(frame)
        if key in self.cache:
            val=self.cache.pop(key); self.cache[key]=val
            return val
        sd=self.sd_by_filename.get(key)
        if sd is None:
            return None,'image_not_found_in_nuscenes'
        if self.nusc.get('sample',sd['sample_token'])['scene_token'] != expected_scene:
            return None,'scene_mismatch'
        calib=self.nusc.get('calibrated_sensor',sd['calibrated_sensor_token'])
        intrinsic=calib.get('camera_intrinsic')
        if not intrinsic: return None,'camera_intrinsic_missing'
        pose=self.nusc.get('ego_pose',sd['ego_pose_token'])
        width=int(sd.get('width') or 1600); height=int(sd.get('height') or 900)
        out=[]
        # get_boxes interpolates non-keyframe boxes, using nuScenes annotations.
        for b in self.nusc.get_boxes(sd['token']):
            inst=self.ann_to_instance.get(b.token)
            if not inst: continue
            b=b.copy()
            b.translate(-np.asarray(pose['translation']))
            b.rotate(Quaternion(pose['rotation']).inverse)
            b.translate(-np.asarray(calib['translation']))
            b.rotate(Quaternion(calib['rotation']).inverse)
            rect=projected_bbox(b,intrinsic,width,height)
            if rect is not None:
                out.append((inst,rect))
        val=(out,'ok')
        self.cache[key]=val
        if len(self.cache)>self.cache_limit:
            self.cache.popitem(last=False)
        return val

def identity_matches(pair,proj,min_iou,min_margin,stats):
    """Returns role->instance tokens using ONLY unambiguous exact-image anchors."""
    candidates=defaultdict(list)
    existing=defaultdict(set)
    family=pair['question_family']; scene=pair['scene_token']
    for cond in ('strong','weak'):
        inst=pair[cond]; frames=inst['frames']
        for a in inst.get('actors_gold_candidate') or []:
            role=str(a.get('role') or 'TARGET')
            if a.get('instance_token'):
                existing[role].add(a['instance_token'])
                continue
            idx=a.get('observation_index')
            if not isinstance(idx,int) or not 1<=idx<=len(frames):
                stats['bad_anchor_index']+=1; continue
            f=frames[idx-1]
            entries,status=proj.detections(f,scene)
            if entries is None:
                stats['anchor_'+status]+=1; continue
            width=int(f.get('width') or 1600); height=int(f.get('height') or 900)
            box=a.get('bbox_xyxy')
            if not valid_box(box,width,height):
                stats['bad_anchor_box']+=1;continue
            # Aggregate repeated instance candidate projections by max IoU.
            scores=defaultdict(float)
            for token,rect in entries:
                scores[token]=max(scores[token],iou(box,rect))
            ranked=sorted(scores.items(),key=lambda x:x[1],reverse=True)
            if not ranked or ranked[0][1]<min_iou:
                stats['anchor_unmatched']+=1;continue
            runnerup=ranked[1][1] if len(ranked)>1 else 0.
            if ranked[0][1]-runnerup < min_margin:
                stats['anchor_ambiguous']+=1;continue
            candidates[role].append((ranked[0][0],ranked[0][1]))
            stats['anchor_unambiguous']+=1
    result={}; issues=[]
    roles=set(candidates)|set(existing)
    if family==DECISION and not roles:
        stats['decision_missing_token']+=1
    for role in roles:
        hard=existing.get(role,set())
        if len(hard)>1:
            issues.append(f'{role}:conflicting_existing_instance_tokens');continue
        if hard:
            token=next(iter(hard))
            if candidates[role] and any(x!=token for x,_ in candidates[role]):
                issues.append(f'{role}:anchor_disagrees_with_known_token');continue
            result[role]=token;continue
        matched={tok for tok,_ in candidates[role]}
        if len(matched)==1:
            result[role]=next(iter(matched))
        elif len(matched)>1:
            issues.append(f'{role}:conflicting_anchor_matches')
    if len(set(result.values())) < len(result):
        issues.append('different_roles_matched_to_same_instance')
        result={}
    return result,issues

def extend(pair,proj,args,stats):
    family=pair['question_family'];scene=pair['scene_token'];qid=pair['question_id']
    ids,identity_issues=identity_matches(pair,proj,args.min_iou,args.min_margin,stats)
    if not ids: stats['pairs_unmatched']+=1
    else: stats['pairs_with_identity']+=1
    result={'question_id':qid,'question_family':family,'scene_token':scene,'split':pair['split'],
            'matched_instance_tokens_by_role':ids,'identity_issues':identity_issues,
            'conditions':{},'verification':'GEOMETRIC_CANDIDATES_ONLY_NOT_CAUSAL_EVIDENCE'}
    for cond in ('strong','weak'):
        base=pair[cond];frames=base['frames']
        orig=base.get('actors_gold_candidate') or []
        existing_keys={(str(a.get('role') or 'TARGET'),a['observation_index']) for a in orig}
        additions=[]; seen=set()
        for idx,frame in enumerate(frames,1):
            if family==DECISION and not args.reproject_decision:
                continue
            detections,status=proj.detections(frame,scene)
            if detections is None:
                stats[f'{cond}_{status}']+=1;continue
            for role,token in ids.items():
                if (role,idx) in existing_keys:continue
                matching=[box for inst,box in detections if inst==token]
                if len(matching)!=1:
                    continue
                key=(role,idx)
                if key in seen:continue
                seen.add(key)
                additions.append({'role':role,'observation_index':idx,'bbox_xyxy':matching[0],
                                  'coordinate_system':'original_image_pixels',
                                  'source':'nuscenes_projection_by_unambiguous_anchor_match',
                                  'instance_token':token})
        all_boxes=orig+additions
        obs=sorted({a['observation_index'] for a in all_boxes})
        stats[f'{cond}_added_boxes']+=len(additions)
        stats[f'{cond}_pairs_with_new_boxes']+=bool(additions)
        result['conditions'][cond]={
            'actors_original':orig, 'actors_added':additions,
            'actors_gold_candidate':all_boxes,
            'observation_indices_with_boxes':obs,
            'candidate_only':True,
            'weak_actor_absence_is_unknown':cond=='weak',
            'evidence_loss_mask':False,'reasoning_loss_mask':False,
        }
    return result

def structural_coverage(pair, tracked, cond='strong'):
    """Minimum candidate geometry coverage; never labels causal evidence."""
    fam=pair['question_family']
    frames=pair[cond]['frames']
    observed=defaultdict(set)
    for actor in tracked['conditions'][cond]['actors_gold_candidate']:
        i=actor['observation_index']
        if not 1<=i<=len(frames):continue
        observed[str(actor.get('role') or 'TARGET')].add(i)
    if fam == 'QF_CROSS_VIEW_RECOVERY':
        return any(len({frames[i-1].get('camera') for i in ix})>=2 for ix in observed.values())
    if fam in ('QF_TEMPORAL_RECOVERY','QF_MOTION_STATE','QF_TEMPORAL_RELATION',DECISION):
        def timevalue(f):
            return f.get('time_index') if f.get('time_index') is not None else f.get('step')
        needed=({'A','B'} if fam=='QF_TEMPORAL_RELATION' and pair[cond].get('actor_target_count')==2
                else set(observed))
        return bool(needed) and all(len({timevalue(frames[i-1]) for i in observed.get(role,set())})>=2 for role in needed)
    if fam == 'QF_SPATIAL_RELATION' and pair[cond].get('actor_target_count')==2:
        return any({'A','B'}.issubset({str(a.get('role')) for a in tracked['conditions'][cond]['actors_gold_candidate']
                                      if a['observation_index']==i}) for i in range(1,len(frames)+1))
    return bool(observed)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--in-dir',type=Path,default=Path('v11_evaluation/decision_v12/grounded_supervision/seven_family_v12'))
    ap.add_argument('--out',type=Path,default=Path('v11_evaluation/decision_v12/grounded_supervision/actor_tracks_v12'))
    ap.add_argument('--dataroot',type=Path,default=Path.home()/'datasets/nuscenes')
    ap.add_argument('--min-iou',type=float,default=0.50,
                    help='Minimum IoU between existing construction box and a projected nuScenes box')
    ap.add_argument('--min-margin',type=float,default=0.12,
                    help='Minimum difference between best and second IoU')
    ap.add_argument('--cache-limit',type=int,default=512)
    ap.add_argument('--reproject-decision',action='store_true',
                    help='Redo Decision projections (default preserves prior Decision work)')
    ap.add_argument('--limit',type=int,default=0,help='First N pairs per split; zero means all')
    ap.add_argument('--limit-per-family',type=int,default=0,help='At most N pairs per family in each split; zero means all')
    args=ap.parse_args()
    if not (0<args.min_iou<=1 and 0<=args.min_margin<1):ap.error('bad match thresholds')
    outs=[args.out/f'{split}_tracked_candidates.jsonl' for split in ('train','val')]
    audit_path=args.out/'tracking_coverage.json'
    if any(p.exists() for p in outs+[audit_path]):
        raise SystemExit('Refusing to overwrite output; choose fresh --out path')
    for split in ('train','val'):
        if not (args.in_dir/f'{split}_pairs.jsonl').is_file():
            raise SystemExit(f'Missing {split} pairs under {args.in_dir}')
    args.out.mkdir(parents=True,exist_ok=True)
    nusc=NuScenes(version='v1.0-trainval',dataroot=str(args.dataroot),verbose=False)
    proj=Projector(nusc,args.cache_limit)
    audit={}
    for split,out in zip(('train','val'),outs):
        stats=Counter();famstats=defaultdict(Counter)
        with out.open('w',encoding='utf8') as f:
            for pair in rows(args.in_dir/f'{split}_pairs.jsonl'):
                if args.limit and stats['pairs']>=args.limit:break
                if args.limit_per_family and famstats[pair['question_family']]['pairs']>=args.limit_per_family:continue
                if pair.get('split')!=split:raise ValueError(f'Split mismatch: {pair.get("question_id")}')
                result=extend(pair,proj,args,stats)
                f.write(json.dumps(result,ensure_ascii=False)+'\n')
                stats['pairs']+=1
                fam=pair['question_family'];fs=famstats[fam];fs['pairs']+=1
                fs['identity_matched']+=bool(result['matched_instance_tokens_by_role'])
                for cond in ('strong','weak'):
                    added=result['conditions'][cond]['actors_added']; all_=result['conditions'][cond]['actors_gold_candidate']
                    fs[f'{cond}_pairs_with_new_boxes']+=bool(added)
                    fs[f'{cond}_extra_boxes']+=len(added)
                    if cond=='strong':
                        fs['strong_two_plus_observations']+=len(result['conditions'][cond]['observation_indices_with_boxes'])>=2
                        fs['strong_meets_minimum_structural_coverage']+=structural_coverage(pair,result,'strong')
                if stats['pairs']%250==0:
                    print(f'{split} {stats["pairs"]} tracked | matched={stats["pairs_with_identity"]} '
                          f'new_strong={stats["strong_added_boxes"]}',flush=True)
        audit[split]={'counts':dict(stats),'families':{k:dict(v) for k,v in sorted(famstats.items())}}
        print(split,dict(stats),flush=True)
        for fam,v in sorted(famstats.items()):print(' ',fam,dict(v),flush=True)
    audit_path.write_text(json.dumps({
        'description':'Only exact supplied nuScenes frames and TRAIN/VAL; matches are unverified geometric identities, NOT evidence/visibility certification',
        'matching':{'min_iou':args.min_iou,'min_margin':args.min_margin},'coverage':audit},indent=2)+'\n')
    print('AUDIT:',audit_path)
    print('FILES:',*outs,sep='\n')

if __name__=='__main__':main()
