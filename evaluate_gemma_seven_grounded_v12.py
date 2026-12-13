#!/usr/bin/env python3
"""Frozen seven-family Gemma grounded-answer evaluator, inference-only.

Run from ~/DriveAnswer, with train_tracked_gemma_smoke_v12.py and the original
Gemma six-family trainer available. Saves predictions for re-scoring; does not
train or modify the adapter. Reference labels are used strictly AFTER inference.
Provisional actor IoU is NOT a measure of causal evidence accuracy.
"""
import argparse, json, os, math
from pathlib import Path
from collections import Counter, defaultdict

root=Path('/tmp')/os.environ.get('USER','driveanswer')/'gemma_seven_frozen_v12'
for key,sub in [('CUDA_CACHE_PATH','nv'),('TORCHINDUCTOR_CACHE_DIR','torch'),('TRITON_CACHE_DIR','triton'),('HF_HOME','hf')]:
    p=Path(os.environ.get(key,str(root/sub)));p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)

FAMILIES={
 'QF_CROSS_VIEW_RECOVERY','QF_SPATIAL_RELATION','QF_TEMPORAL_RECOVERY',
 'QF_MAP_RELATION','QF_MOTION_STATE','QF_TEMPORAL_RELATION',
 'QF_EVIDENCE_CONDITIONED_DECISION'}

def read(path):
    with path.open(encoding='utf8') as f:
        for i,l in enumerate(f,1):
            if l.strip():
                try:yield json.loads(l)
                except Exception as e:raise ValueError(f'{path}:{i}: {e}') from e

def filename(row):
    s=str(row.get('filename') or row.get('image_path') or '').replace('\\','/')
    pos=s.find('samples/')
    return s[pos:] if pos>=0 else s

def box(x):
    try:
        if isinstance(x,dict):x=x.get('bbox_xyxy',x.get('bbox',x.get('box')))
        if not isinstance(x,(list,tuple)) or len(x)!=4:return None
        a=list(map(float,x))
        if not all(map(math.isfinite,a)) or a[0]>=a[2] or a[1]>=a[3]:return None
        return a
    except (TypeError,ValueError):return None

def iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda z:(z[2]-z[0])*(z[3]-z[1])
    union=area(a)+area(b)-x*y
    return x*y/union if union>0 else 0.

def gold_for(g,inst):
    names=[filename(f) for f in inst['frames']]
    found=[]
    for target in g.get('targets',[]):
        for item in target.get(f"{inst['condition']}_gold",{}).get('candidate_boxes',[]):
            key=filename(item)
            if key not in names:continue
            b=box(item.get('bbox_xyxy'))
            if b is not None:found.append((target.get('role'),names.index(key)+1,b))
    return found

def match_boxes(parsed,gold,frame_count):
    items=parsed.get('actors',[]) if isinstance(parsed,dict) else []
    if not isinstance(items,list):items=[]
    pred=[];invalid=0
    for item in items:
        if not isinstance(item,dict):invalid+=1;continue
        try:idx=int(item.get('observation_index'))
        except (ValueError,TypeError):idx=-1
        b=box(item.get('bbox_xyxy',item.get('bbox')))
        if idx<1 or idx>frame_count or b is None:invalid+=1;continue
        pred.append((item.get('role'),idx,b))
    candidates=[]
    for i,(gr,gi,gb) in enumerate(gold):
        for j,(pr,pi,pb) in enumerate(pred):
            if gi==pi and (gr is None or pr is None or gr==pr):
                candidates.append((iou(gb,pb),i,j))
    seen_g=set();seen_p=set();hits=0;matches=0
    for score,i,j in sorted(candidates,reverse=True):
        if i in seen_g or j in seen_p:continue
        seen_g.add(i);seen_p.add(j);matches+=1;hits+=int(score>=.50)
    return {'gold_boxes':len(gold),'pred_boxes':len(pred),'matched_boxes':matches,
            'boxes_iou50':hits,'complete_iou50':bool(gold) and hits==len(gold),
            'invalid_pred_boxes':invalid}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--test',type=Path,default=Path('v11_evaluation/test_eval_instances_v11.jsonl'))
    ap.add_argument('--adapter',type=Path,default=Path('v11_evaluation/decision_v12/grounded_supervision/gemma_tracked_full_v12/final_adapter'))
    ap.add_argument('--gold',type=Path,default=Path('v11_evaluation/grounding_v11/grounding_gold_v11_provisional.jsonl'))
    ap.add_argument('--output',type=Path,default=Path('v11_evaluation/decision_v12/grounded_supervision/gemma_seven_frozen_test_v12'))
    ap.add_argument('--limit-pairs',type=int,default=0,help='Small smoke test; use separate output directory')
    ap.add_argument('--max-new-tokens',type=int,default=300)
    ap.add_argument('--log-every',type=int,default=25)
    ap.add_argument('--max-side',type=int,default=224)
    args=ap.parse_args()
    for p in (args.test,args.adapter):
        if not p.exists():raise SystemExit(f'Missing required input {p}')
    if args.output.exists() and any(args.output.iterdir()):raise SystemExit(f'Refusing to overwrite {args.output}')
    if args.max_side!=224:raise SystemExit('Only max-side=224 was used in training. Keep preprocessing identical.')
    pairs=defaultdict(dict)
    for row in read(args.test):
        if row['question_family'] not in FAMILIES:raise RuntimeError('Unexpected test family')
        q=row['question_id'];c=row['condition']
        if c not in ('strong','weak') or c in pairs[q]:raise RuntimeError(f'Bad/duplicate pair {q} {c}')
        pairs[q][c]=row
    if len(pairs)!=2907 or any(set(v)!={'strong','weak'} for v in pairs.values()):
        raise RuntimeError(f'Expected 2907 complete seven-family pairs, got {len(pairs)}')
    keys=sorted(pairs)
    if args.limit_pairs:keys=keys[:args.limit_pairs]
    args.output.mkdir(parents=True,exist_ok=True)
    print('TEST_PAIRS',len(keys),'EXPECTED_FULL',2907,'ADAPTER',args.adapter,flush=True)
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor,AutoModelForImageTextToText
    import train_tracked_gemma_smoke_v12 as helper
    base=helper.load_base_module()
    base.MAX_SIDE=224
    base.load_images=lambda row:helper.load_images(row,224)
    # Prompt parity with seven-family training, NOT with six-family answer-only SFT.
    processor=AutoProcessor.from_pretrained(helper.MODEL_DIR,local_files_only=True)
    model=AutoModelForImageTextToText.from_pretrained(helper.MODEL_DIR,dtype=torch.bfloat16,low_cpu_mem_usage=True,local_files_only=True)
    model=PeftModel.from_pretrained(model,args.adapter,is_trainable=False).to('cuda').eval()
    model.config.use_cache=True
    gold={r['question_id']:r for r in read(args.gold)} if args.gold.exists() else {}
    overall=Counter();byfam=defaultdict(Counter);pair_count=Counter()
    output=args.output/'predictions.jsonl'
    with output.open('w',encoding='utf8') as f:
        for n,q in enumerate(keys,1):
            pair_ok=True
            for cond in ('strong','weak'):
                src=pairs[q][cond]
                # Strip test reference label from model input, and use only question/frames.
                instance={k:src[k] for k in ('eval_instance_id','question_id','question_family','condition','question','frames') if k in src}
                raw,parsed=helper.infer_one(model,processor,base,instance,args.max_new_tokens)
                expected=src['reference_answer']
                answer=parsed.get('answer') if isinstance(parsed,dict) else None
                # JSON answer exactly as trained; semantic normalization is a separate report.
                correct=answer==expected
                pair_ok &= correct
                row={'eval_instance_id':src['eval_instance_id'],'question_id':q,
                    'question_family':src['question_family'],'condition':cond,
                    'raw_output':raw,'parsed_output':parsed,'reference_answer':expected,
                    'answer_correct_strict':correct}
                st=byfam[src['question_family']]
                for c in (overall,st):
                    c['instances']+=1;c[f'{cond}_n']+=1;c[f'{cond}_correct']+=int(correct)
                    c['valid_json']+=int(isinstance(parsed,dict))
                g=gold.get(q)
                if g is not None:
                    gb=gold_for(g,src)
                    if gb and isinstance(parsed,dict):
                        m=match_boxes(parsed,gb,len(src['frames']))
                        row['provisional_grounding']=m
                        for c in (overall,st):
                            c['grounding_scored']+=1;c['gold_boxes']+=m['gold_boxes'];c['boxes_iou50']+=m['boxes_iou50']
                            c['complete_iou50']+=int(m['complete_iou50'])
                            c['joint_strict_iou50']+=int(m['complete_iou50'] and correct)
                    else:row['provisional_grounding_status']='NO_ALIGNED_GOLD_OR_INVALID_JSON'
                else:row['provisional_grounding_status']='NO_GOLD'
                f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
            overall['pairs']+=1;overall['pairs_correct']+=int(pair_ok)
            byfam[src['question_family']]['pairs']+=1
            byfam[src['question_family']]['pairs_correct']+=int(pair_ok)
            if n%args.log_every==0 or n==len(keys):
                print(f'[{n}/{len(keys)}] paired={overall["pairs_correct"]} peakGiB={torch.cuda.max_memory_allocated()/1024**3:.2f}',flush=True)
    report={'experiment':'Gemma seven-family grounded-answer SFT, frozen test',
      'prompt_protocol':'same seven-family structured prompt as training; exact answer field scoring',
      'provisional_gold_warning':'IoU is computed only on provisional aligned boxes; not human-verified or causal-evidence accuracy',
      'overall':dict(overall),'by_family':{k:dict(v) for k,v in byfam.items()},
      'adapter':str(args.adapter),'test':str(args.test)}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('OVERALL',dict(overall),'REPORT',args.output/'report.json',flush=True)
if __name__=='__main__':main()
