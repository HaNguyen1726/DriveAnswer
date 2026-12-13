#!/usr/bin/env python3
"""Frozen seven-family Qwen tracked-grounding evaluation for the trained adapter.
Use identical Qwen chat prompt/processor to seven-family Qwen training.
Outputs immutable raw JSON predictions and strict answer/abstention scores;
no evidence-fidelity claims from provisional actor boxes.
"""
import argparse,json,os
from pathlib import Path
from collections import defaultdict,Counter
cache=Path('/tmp')/os.environ.get('USER','driveanswer')/'qwen_seven_eval_v12'
for key,sub in [('CUDA_CACHE_PATH','nv'),('TORCHINDUCTOR_CACHE_DIR','torch'),('TRITON_CACHE_DIR','triton'),('HF_HOME','hf')]:
    p=Path(os.environ.get(key,str(cache/sub)));p.mkdir(exist_ok=True,parents=True);os.environ[key]=str(p)

import torch
from transformers import AutoProcessor,AutoModelForImageTextToText
from peft import PeftModel
import train_qwen_seven_grounded_v12 as trainer
import train_tracked_gemma_smoke_v12 as common

def read(path):
    with path.open(encoding='utf8') as f:
        for line in f:
            if line.strip():yield json.loads(line)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--test',type=Path,default=Path('v11_evaluation/test_eval_instances_v11.jsonl'))
    ap.add_argument('--adapter',type=Path,default=Path('v11_evaluation/decision_v12/grounded_supervision/qwen_tracked_full_v12/final_adapter'))
    ap.add_argument('--model',type=Path,default=Path.home()/'models/Qwen3-VL-8B-Instruct')
    ap.add_argument('--output',type=Path,default=Path('v11_evaluation/decision_v12/grounded_supervision/qwen_seven_frozen_test_v12'))
    ap.add_argument('--limit-pairs',type=int,default=0)
    ap.add_argument('--max-new-tokens',type=int,default=300)
    ap.add_argument('--log-every',type=int,default=25)
    args=ap.parse_args()
    if not args.test.is_file() or not args.adapter.is_dir() or not args.model.is_dir():
        raise SystemExit('Missing frozen test, adapter or base model')
    if args.output.exists() and any(args.output.iterdir()):raise SystemExit('Refusing to overwrite output directory')
    pairs=defaultdict(dict)
    for row in read(args.test):
        if row['question_family'] not in trainer.FAMILIES:raise RuntimeError('Unknown family')
        q=row['question_id'];c=row['condition']
        if c in pairs[q]:raise RuntimeError('Duplicate test instance')
        pairs[q][c]=row
    if len(pairs)!=2907 or any(set(x)!={'strong','weak'} for x in pairs.values()):raise RuntimeError('Expected 2907 frozen test pairs')
    keys=sorted(pairs)
    if args.limit_pairs:keys=keys[:args.limit_pairs]
    args.output.mkdir(parents=True,exist_ok=True)
    processor=AutoProcessor.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForImageTextToText.from_pretrained(args.model,dtype=torch.bfloat16,low_cpu_mem_usage=True,local_files_only=True)
    model=PeftModel.from_pretrained(model,args.adapter,is_trainable=False).to('cuda').eval()
    model.config.use_cache=True
    stats=Counter();families=defaultdict(Counter)
    with (args.output/'predictions.jsonl').open('w',encoding='utf8') as fout:
        for n,q in enumerate(keys,1):
            success=True
            for cond in ('strong','weak'):
                src=pairs[q][cond]
                row={k:src[k] for k in ('eval_instance_id','question_id','question_family','condition','question','frames') if k in src}
                imgs=common.load_images(row,224)
                prompt=processor.apply_chat_template(trainer.messages(row),tokenize=False,add_generation_prompt=True)
                batch=processor(text=[prompt],images=imgs,return_tensors='pt')
                batch={k:(v.to('cuda') if torch.is_tensor(v) else v) for k,v in batch.items()}
                with torch.inference_mode():
                    output=model.generate(**batch,max_new_tokens=args.max_new_tokens,do_sample=False)
                tokens=output[:,batch['input_ids'].shape[1]:]
                raw=processor.batch_decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0].strip()
                try:parsed=json.loads(raw)
                except (ValueError,TypeError):parsed=None
                expected=src['reference_answer']
                answer=parsed.get('answer') if isinstance(parsed,dict) else None
                right=answer==expected;success &= right
                rec={'eval_instance_id':src['eval_instance_id'],'question_id':q,'question_family':src['question_family'],
                     'condition':cond,'raw_output':raw,'parsed_output':parsed,'reference_answer':expected,
                     'answer_correct_strict':right}
                fout.write(json.dumps(rec,ensure_ascii=False)+'\n');fout.flush()
                for st in (stats,families[src['question_family']]):
                    st[f'{cond}_n']+=1;st[f'{cond}_correct']+=int(right);st['valid_json']+=int(isinstance(parsed,dict))
                del imgs,batch,output,tokens
            stats['pairs']+=1;stats['pair_correct']+=int(success)
            families[src['question_family']]['pairs']+=1
            families[src['question_family']]['pair_correct']+=int(success)
            if n%args.log_every==0 or n==len(keys):print(f'[{n}/{len(keys)}] paired={stats["pair_correct"]}',flush=True)
    report={'protocol':'Qwen seven-family tracked-grounding prompt; same Qwen training processor; strict JSON answer accuracy',
            'scope':'answer/sufficiency ONLY; provisional grounding scorer must be run separately; no verified causal reasoning gold',
            'overall':dict(stats),'by_family':{k:dict(v) for k,v in families.items()}}
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print('OVERALL',dict(stats),'REPORT',args.output/'report.json',flush=True)
if __name__=='__main__':main()
