#!/usr/bin/env python3
"""DriveAnswer six-family metadata-only shortcut test.

Fits Random Forest classifiers on the PREDEFINED train split and evaluates on
PREDEFINED validation scenes. Never reads images, answers, actor boxes, gold
reasoning, condition labels as features, or frozen test data.

This detects potential metadata shortcuts, NOT whether Gemma actually uses them.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

FAMILIES = [
    'QF_CROSS_VIEW_RECOVERY','QF_SPATIAL_RELATION','QF_TEMPORAL_RECOVERY',
    'QF_MAP_RELATION','QF_MOTION_STATE','QF_TEMPORAL_RELATION',
]
CAMERAS = ['CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK',
           'CAM_BACK_LEFT','CAM_BACK_RIGHT']


def load_pairs(path):
    rows = []
    with path.open(encoding='utf8') as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                if p.get('question_family') not in FAMILIES:
                    continue
                if not all(c in p for c in ('strong','weak')):
                    raise ValueError('Missing strong/weak for '+str(p.get('question_id')))
                rows.append(p)
    if not rows: raise ValueError('No six-family pairs in '+str(path))
    return rows


def frame_key(frame):
    return str(frame.get('filename') or frame.get('image_path') or '')


def timestamp(frame):
    # Numeric timestamp from metadata, if present, or original nuScenes filename.
    # Only RELATIVE timing differences enter RF; absolute dates/scene IDs are excluded.
    for k in ('timestamp','sample_timestamp'):
        v = frame.get(k)
        if v is not None:
            try: return int(v)
            except (ValueError,TypeError): pass
    match = re.search(r'__(\d{15,17})(?:\.|$)',frame_key(frame))
    return int(match.group(1)) if match else None


def time_step(frame):
    for k in ('time_index','step'):
        v = frame.get(k)
        if v is not None:
            try: return float(v)
            except (ValueError,TypeError): pass
    return None


def get_camera(frame):
    name = str(frame.get('camera') or '')
    if name in CAMERAS: return name
    path = frame_key(frame)
    for cam in CAMERAS:
        if '/'+cam+'/' in path: return cam
    return ''


def extract(instance, family, mode):
    frames=instance.get('frames') or []
    n=len(frames)
    if n==0: raise ValueError('No frames in '+str(instance.get('eval_instance_id')))
    cams=[get_camera(f) for f in frames]
    keys=[frame_key(f) for f in frames]
    out={'frame_count':float(n)}
    if mode=='count': return out
    out['unique_camera_count']=float(len(set(cams)-{''}))
    out['unknown_camera_count']=float(sum(not c for c in cams))
    out['unique_image_count']=float(len(set(keys)))
    out['repeated_image_count']=float(n-len(set(keys)))
    out['unique_camera_step_transitions']=float(sum(a!=b for a,b in zip(cams,cams[1:])))
    for cam in CAMERAS:
        out['cam_n_'+cam]=float(cams.count(cam))
        out['first_cam_'+cam]=float(cams[0]==cam)
        out['last_cam_'+cam]=float(cams[-1]==cam)
    if mode=='camera': return out
    steps=[time_step(f) for f in frames]
    known_steps=[x for x in steps if x is not None]
    out['known_step_count']=float(len(known_steps))
    out['unique_step_count']=float(len(set(known_steps)))
    out['step_span']=float(max(known_steps)-min(known_steps)) if known_steps else 0.
    out['step_first_last_delta']=float(known_steps[-1]-known_steps[0]) if len(known_steps)>1 else 0.
    ts=[timestamp(f) for f in frames]
    known_ts=[x for x in ts if x is not None]
    out['known_timestamp_count']=float(len(known_ts))
    out['unique_timestamp_count']=float(len(set(known_ts)))
    out['timestamp_span_s']=float(max(known_ts)-min(known_ts))/1e6 if known_ts else 0.
    out['timestamp_first_last_delta_s']=float(known_ts[-1]-known_ts[0])/1e6 if len(known_ts)>1 else 0.
    # No gold/annotations/question/answer/condition/tokens/image pixels.
    return out


def make_data(pairs, mode):
    records=[]
    for p in pairs:
        fam=p['question_family']
        for cond in ('strong','weak'):
            inst=p[cond]
            records.append({'question_id':p['question_id'],'scene_token':p.get('scene_token'),
                            'family':fam,'condition':cond,'y':int(cond=='strong'),
                            'feat':extract(inst,fam,mode), 'n_frames':len(inst['frames'])})
    return records


def evaluate(records, pred, prob):
    by_pair=defaultdict(dict)
    family=defaultdict(lambda:Counter())
    count=Counter()
    for r,yp,pr in zip(records,pred,prob):
        count['instances']+=1
        count['correct_instances']+=int(yp==r['y'])
        fam=r['family']
        family[fam]['instances']+=1
        family[fam]['correct_instances']+=int(yp==r['y'])
        family[fam][r['condition']+'_n']+=1
        family[fam][r['condition']+'_correct']+=int(yp==r['y'])
        key=(r['question_id'],fam)
        if r['condition'] in by_pair[key]: raise ValueError('Duplicate pair condition '+str(key))
        by_pair[key][r['condition']]=(int(yp),float(pr),r['n_frames'])
    for (qid,fam), pair in by_pair.items():
        if set(pair)!={'strong','weak'}: raise ValueError('Incomplete pair '+qid)
        sc,wc=pair['strong'],pair['weak']
        matched=int(sc[0]==1 and wc[0]==0)
        equal=int(sc[2]==wc[2])
        family[fam]['pairs']+=1
        family[fam]['pair_correct']+=matched
        count['pairs']+=1
        count['pair_correct']+=matched
        count['equal_frame_pairs']+=equal
        count['equal_frame_pair_correct']+=matched*equal
        count['unequal_frame_pairs']+=1-equal
        count['unequal_frame_pair_correct']+=matched*(1-equal)
        # Separation is a diagnostic, NOT a benchmark answer/sufficiency metric.
        count['pair_score_orders_correct']+=int(sc[1]>wc[1])
    for f in family:
        family[f]['instance_accuracy']=round(family[f]['correct_instances']/family[f]['instances'],5)
        family[f]['pair_success']=round(family[f]['pair_correct']/family[f]['pairs'],5)
    return dict(count),{f:dict(v) for f,v in sorted(family.items())}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('v11_evaluation/decision_v12/grounded_supervision/seven_family_v12'))
    ap.add_argument('--out',type=Path,default=Path('v11_evaluation/decision_v12/rf_metadata_shortcut_v12'))
    ap.add_argument('--trees',type=int,default=300)
    args=ap.parse_args()
    train=load_pairs(args.root/'train_pairs.jsonl')
    val=load_pairs(args.root/'val_pairs.jsonl')
    trainids={p['question_id'] for p in train}
    validids={p['question_id'] for p in val}
    if trainids & validids: raise ValueError('Train/val question ID overlap')
    train_scene={p.get('scene_token') for p in train if p.get('scene_token')}
    val_scene={p.get('scene_token') for p in val if p.get('scene_token')}
    if train_scene & val_scene: raise ValueError('Train/val scene overlap')
    if len(train)!=12734 or len(val)!=2732:
        print('WARNING unexpected six-family pair counts:',len(train),len(val))
    args.out.mkdir(parents=True,exist_ok=True)
    result={'experiment':'metadata-only strong/weak Random Forest shortcut audit',
            'interpretation':'Predicts benchmark condition from supplied image metadata, not actual causal evidence; not Gemma diagnostic attribution',
            'train_pairs':len(train),'val_pairs':len(val),'train_scene_overlap':0,
            'features_excluded':['question text','answer labels','grounding boxes','actor identities','gold evidence','absolute filenames','absolute timestamps','image pixels','condition label']}
    for mode in ('count','camera','metadata'):
        tr=make_data(train,mode)
        va=make_data(val,mode)
        names=sorted(tr[0]['feat'])
        if any(set(r['feat'])!=set(names) for r in tr+va):raise ValueError('Inconsistent features')
        X=np.array([[r['feat'][k] for k in names] for r in tr],dtype=np.float32)
        y=np.array([r['y'] for r in tr],dtype=int)
        V=np.array([[r['feat'][k] for k in names] for r in va],dtype=np.float32)
        clf=RandomForestClassifier(n_estimators=args.trees,min_samples_leaf=5,
                                   max_features='sqrt',class_weight='balanced',
                                   random_state=42,n_jobs=-1)
        clf.fit(X,y)
        pred=clf.predict(V)
        prob=clf.predict_proba(V)[:,list(clf.classes_).index(1)]
        overall,by_family=evaluate(va,pred,prob)
        overall['instance_accuracy']=round(overall['correct_instances']/overall['instances'],5)
        overall['pair_success']=round(overall['pair_correct']/overall['pairs'],5)
        overall['equal_frame_pair_success']=round(overall['equal_frame_pair_correct']/overall['equal_frame_pairs'],5)
        overall['unequal_frame_pair_success']=round(overall['unequal_frame_pair_correct']/overall['unequal_frame_pairs'],5)
        result[mode]={'overall':overall,'by_family':by_family,
                      'feature_importance':sorted(zip(names,map(float,clf.feature_importances_)),key=lambda z:-z[1])}
        print('\n',mode.upper(), 'train',len(tr),'val',len(va))
        print('  instance_accuracy:',f"{overall['instance_accuracy']:.2%}",
              'matched_pair_success:',f"{overall['pair_success']:.2%}")
        print('  equal_frames_pair_success:',f"{overall['equal_frame_pair_success']:.2%}",
              'unequal_frames_pair_success:',f"{overall['unequal_frame_pair_success']:.2%}")
        for fam,d in by_family.items():
            print(' ',fam,'strong',f"{d['strong_correct']}/{d['strong_n']}",
                  'weak',f"{d['weak_correct']}/{d['weak_n']}",
                  'pair',f"{d['pair_success']:.2%}")
        print('  top_features:',result[mode]['feature_importance'][:8])
    (args.out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print('\nREPORT:',args.out/'report.json')

if __name__=='__main__':main()
