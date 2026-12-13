#!/usr/bin/env python3
"""Score existing Qwen frozen-test structured outputs without claiming unverified causal evidence.

Box IoU is evaluated ONLY against exactly aligned provisional gold boxes. Unscorable
rows are reported separately; missing gold is never counted as failure or success.
"""
import argparse, json, math
from collections import Counter, defaultdict
from pathlib import Path

def rows(path):
    with path.open(encoding='utf8') as f:
        for n,line in enumerate(f,1):
            if line.strip():
                try:yield json.loads(line)
                except Exception as ex:raise ValueError(f'{path}:{n}: {ex}')

def xyxy(v):
    try:
        if isinstance(v,dict):v=v.get('bbox_xyxy',v.get('bbox',v.get('box')))
        if len(v)!=4:return None
        v=[float(x) for x in v]
        if not all(math.isfinite(x) for x in v) or v[2]<=v[0] or v[3]<=v[1]:return None
        return v
    except (ValueError,TypeError,KeyError):return None

def iou(a,b):
    x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    area=lambda c:(c[2]-c[0])*(c[3]-c[1])
    return inter/(area(a)+area(b)-inter) if area(a)+area(b)-inter>0 else 0.

def filename(f):
    raw=str(f.get('filename') or f.get('image_path') or '').replace('\\','/')
    i=raw.find('samples/')
    return raw[i:] if i>=0 else raw

def parse(p):
    x=p.get('parsed_output')
    if isinstance(x,dict):return x
    for v in (x,p.get('raw_output')):
        if isinstance(v,str):
            try:
                q=json.loads(v)
                if isinstance(q,dict):return q
            except ValueError:pass
    return None

def pred_actors(parsed):
    x=parsed.get('actors',parsed.get('grounding',parsed.get('objects',[])))
    if isinstance(x,dict):x=x.get('actors',x.get('objects',[]))
    return x if isinstance(x,list) else []

def gold_boxes(gold,condition,instance):
    frames=[filename(x) for x in instance.get('frames',[])]
    found=[]
    for target in gold.get('targets',[]):
        for z in target.get(f'{condition}_gold',{}).get('candidate_boxes',[]):
            fn=filename(z)
            if fn not in frames:continue
            b=xyxy(z.get('bbox_xyxy'))
            if b is None:continue
            found.append({'role':target.get('role'),'index':frames.index(fn)+1,'box':b})
    return found

def best_match(golds,preds,threshold):
    # Conservative unique match per gold box in exact observation, optionally role.
    eligible=[]
    for j,g in enumerate(golds):
        for k,p in enumerate(preds):
            if p['index']!=g['index']:continue
            if g['role'] and p['role'] and g['role']!=p['role']:continue
            eligible.append((iou(g['box'],p['box']),j,k))
    eligible.sort(reverse=True)
    used_g=set();used_p=set();matched=[]
    for score,j,k in eligible:
        if j not in used_g and k not in used_p:
            matched.append(score);used_g.add(j);used_p.add(k)
    return {'matched_pairs':len(matched),'gold_boxes':len(golds),'pred_boxes':len(preds),
            'iou_sum':sum(matched),'iou_ge_50':sum(x>=threshold for x in matched),
            'all_gold_iou_ge_50':len(golds)>0 and len(matched)==len(golds) and all(x>=threshold for x in matched)}

def main():
    ap=argparse.ArgumentParser()
    root=Path('v11_evaluation')
    ap.add_argument('--pred',type=Path,default=root/'decision_v12/qwen_grounding_full_v11.jsonl')
    ap.add_argument('--test',type=Path,default=root/'test_eval_instances_v11.jsonl')
    ap.add_argument('--gold',type=Path,default=root/'grounding_v11/grounding_gold_v11_provisional.jsonl')
    ap.add_argument('--out',type=Path,default=root/'decision_v12/qwen_grounding_score_v12')
    args=ap.parse_args()
    for path in [args.pred,args.test,args.gold]:
        if not path.is_file():raise SystemExit(f'Missing required input: {path}')
    if args.out.exists() and any(args.out.iterdir()):raise SystemExit(f'Refusing to overwrite {args.out}')
    args.out.mkdir(parents=True,exist_ok=True)
    tests={r['eval_instance_id']:r for r in rows(args.test)}
    gold={r['question_id']:r for r in rows(args.gold)}
    if len(tests)!=5814:raise RuntimeError(f'Expected 5814 frozen instances, found {len(tests)}')
    stats=defaultdict(Counter);details=[];seen=set();unknown=[]
    with (args.out/'per_instance.jsonl').open('w',encoding='utf8') as sink:
        for pred in rows(args.pred):
            eid=pred.get('eval_instance_id')
            if eid in seen:raise RuntimeError(f'Duplicate prediction: {eid}')
            seen.add(eid)
            inst=tests.get(eid)
            if inst is None:unknown.append(eid);continue
            fam=inst['question_family'];st=stats[fam];st['instances']+=1
            parsed=parse(pred)
            valid=parsed is not None
            st['json_valid']+=int(valid)
            answer=parsed.get('answer',parsed.get('final_answer')) if valid else None
            expected=inst.get('reference_answer')
            if expected is not None:
                st['answer_scored']+=1;st['answer_correct']+=int(answer==expected)
            else:st['answer_gold_missing']+=1
            x=gold.get(inst['question_id'])
            result={'eval_instance_id':eid,'question_id':inst['question_id'],'family':fam,
                    'condition':inst['condition'],'json_valid':valid,'expected_answer':expected,
                    'predicted_answer':answer,'answer_correct':answer==expected if expected is not None else None,
                    'provisional_gold_available':x is not None,'grounding_scored':False}
            if x is None:st['no_grounding_gold']+=1
            else:
                gb=gold_boxes(x,inst['condition'],inst)
                if not gb:st['gold_boxes_not_aligned_or_missing']+=1
                elif not valid:st['grounding_unscorable_invalid_json']+=1
                else:
                    pp=[];bad=0
                    for item in pred_actors(parsed):
                        if not isinstance(item,dict):bad+=1;continue
                        idx=item.get('observation_index')
                        box=xyxy(item.get('bbox_xyxy',item.get('bbox')))
                        try:idx=int(idx)
                        except (TypeError,ValueError):idx=0
                        if box is None or idx<1 or idx>len(inst.get('frames',[])):bad+=1;continue
                        pp.append({'role':item.get('role'),'index':idx,'box':box})
                    m=best_match(gb,pp,.5)
                    st['grounding_scored']+=1
                    st['gold_boxes_scored']+=m['gold_boxes']
                    st['pred_boxes_scored']+=m['pred_boxes']
                    st['matched_boxes']+=m['matched_pairs']
                    st['iou_ge_50_boxes']+=m['iou_ge_50']
                    st['invalid_pred_boxes']+=bad
                    st['gold_complete_at_50']+=int(m['all_gold_iou_ge_50'])
                    st['joint_answer_and_grounding']+=int(m['all_gold_iou_ge_50'] and answer==expected)
                    result.update({'grounding_scored':True,'bad_prediction_box_count':bad,**m})
            sink.write(json.dumps(result)+'\n');details.append(result)
    missing=set(tests)-seen
    if missing or unknown:print('WARNING missing predictions',len(missing),'unknown predictions',len(unknown))
    overall=Counter()
    for v in stats.values():overall.update(v)
    def show(label,s):
        print(label,dict(s))
        if s['answer_scored']:print('  answer_accuracy',round(s['answer_correct']/s['answer_scored'],4))
        if s['grounding_scored']:
            print('  provisional_gold_complete_IoU@.50',round(s['gold_complete_at_50']/s['grounding_scored'],4),
                  'joint_answer_grounding',round(s['joint_answer_and_grounding']/s['grounding_scored'],4))
    show('OVERALL',overall)
    for k in sorted(stats):show(k,stats[k])
    report={'warning':'IoU is measured against PROVISIONAL (not visually verified) box gold; not causal-evidence accuracy.',
            'predictions_missing':len(missing),'unrecognized_prediction_ids':len(unknown),
            'overall':dict(overall),'by_family':{k:dict(v) for k,v in stats.items()}}
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('REPORT',args.out/'report.json')
if __name__=='__main__':main()
