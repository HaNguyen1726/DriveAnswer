#!/usr/bin/env python3
"""Seven-family DriveAnswer v1.2 matched-pair full *grounded-answer* Gemma LoRA.

Train only on merged TRAIN pairs. Grounding boxes are geometric candidates,
not visually verified evidence; no causal evidence/rationale supervision.
Resumable checkpoints at optimizer-step boundaries. No frozen-test access.
This script imports the successfully smoked helper functions and the original
Gemma batching module, preserving image preprocessing and prompt masking.
"""
import argparse
import json
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

# Set local cache BEFORE import of transformer/model modules.
cache_root=Path('/tmp')/os.environ.get('USER','driveanswer')/'gemma_tracked_full_v12'
for name,sub in [('CUDA_CACHE_PATH','nv'),('TORCHINDUCTOR_CACHE_DIR','torch'),
                 ('TRITON_CACHE_DIR','triton'),('HF_HOME','hf')]:
    path=Path(os.environ.get(name,str(cache_root/sub)))
    path.mkdir(parents=True,exist_ok=True)
    os.environ[name]=str(path)

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

import train_tracked_gemma_smoke_v12 as smoke

FAMILIES={
 'QF_CROSS_VIEW_RECOVERY','QF_SPATIAL_RELATION','QF_TEMPORAL_RECOVERY',
 'QF_MAP_RELATION','QF_MOTION_STATE','QF_TEMPORAL_RELATION',
 'QF_EVIDENCE_CONDITIONED_DECISION'
}

def load_jsonl(path):
    with path.open(encoding='utf-8') as f:
        for ln,line in enumerate(f,1):
            if line.strip():
                try: yield json.loads(line)
                except Exception as e: raise ValueError(f'{path}:{ln}: {e}') from e

def write_json_atomic(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,default=str)+'\n',encoding='utf-8')
    tmp.replace(path)

def checkpoint(model,optimizer,output,next_pair,optimizer_steps,order,seed,losses,keep):
    # Invoked ONLY after optimizer.step()/zero_grad().
    checkpoints=output/'checkpoints'
    checkpoints.mkdir(parents=True,exist_ok=True)
    dest=checkpoints/f'pair_{next_pair:05d}'
    tmp=checkpoints/f'.pair_{next_pair:05d}.tmp'
    if dest.exists():
        raise RuntimeError(f'Refusing to overwrite checkpoint: {dest}')
    if tmp.exists(): shutil.rmtree(tmp)
    tmp.mkdir()
    model.save_pretrained(tmp/'adapter',safe_serialization=True)
    state={
        'next_pair':next_pair,'optimizer_steps':optimizer_steps,
        'optimizer':optimizer.state_dict(), 'train_order':order,'seed':seed,
        'torch_rng':torch.get_rng_state(),
        'cuda_rng':torch.cuda.get_rng_state_all(),
        'python_rng':random.getstate(),
        'losses':losses,
    }
    torch.save(state,tmp/'state.pt')
    tmp.rename(dest)
    write_json_atomic(output/'latest_checkpoint.json',{'checkpoint':str(dest.resolve()),'next_pair':next_pair,'optimizer_steps':optimizer_steps})
    old=sorted([p for p in checkpoints.glob('pair_*') if p.is_dir()])
    for d in old[:-keep]: shutil.rmtree(d)
    print(f'CHECKPOINT next_pair={next_pair} optimizer_steps={optimizer_steps} path={dest}',flush=True)
    return dest

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    root=Path('v11_evaluation/decision_v12/grounded_supervision')
    ap.add_argument('--train',type=Path,default=root/'evidence_targets_v12/train_pairs.jsonl')
    ap.add_argument('--val',type=Path,default=root/'evidence_targets_v12/val_pairs.jsonl')
    ap.add_argument('--output',type=Path,default=root/'gemma_tracked_full_v12')
    ap.add_argument('--resume',type=Path,default=None,help='Existing checkpoint directory (pair_NNNNN)')
    ap.add_argument('--epochs',type=int,default=1,help='1 epoch recommended; resume supported within this order')
    ap.add_argument('--accumulate-pairs',type=int,default=2)
    ap.add_argument('--save-every-pairs',type=int,default=500)
    ap.add_argument('--keep-checkpoints',type=int,default=2)
    ap.add_argument('--seed',type=int,default=898)
    ap.add_argument('--lr',type=float,default=3e-5)
    ap.add_argument('--max-side',type=int,default=224)
    ap.add_argument('--val-per-family',type=int,default=20,help='0 to skip generation validation')
    ap.add_argument('--max-new-tokens',type=int,default=300)
    ap.add_argument('--log-every',type=int,default=25)
    args=ap.parse_args()
    if args.epochs!=1:ap.error('Currently supports exactly one epoch to ensure deterministic resume')
    if args.accumulate_pairs<1 or args.save_every_pairs<1 or args.keep_checkpoints<1:ap.error('Invalid positive setting')
    if args.max_side>224:
        print('WARNING: only 224px was smoke-tested at peak 60.53 GiB; larger resolution may OOM.',flush=True)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA not available: run inside GPU 3288 Slurm allocation')
    if not args.train.is_file() or not args.val.is_file():raise RuntimeError('Missing evidence_targets_v12 full train/val pairs; run builder first')
    if args.resume is None and args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f'Output not empty: {args.output}. Choose a new --output or --resume.')
    if args.resume is not None and not (args.resume/'state.pt').is_file():
        raise SystemExit(f'Missing checkpoint state: {args.resume}/state.pt')
    args.output.mkdir(parents=True,exist_ok=True)
    pairs=list(load_jsonl(args.train))
    vals=list(load_jsonl(args.val))
    if len(pairs)!=13575 or len(vals)!=2912:raise RuntimeError(f'Unexpected split lengths: train={len(pairs)} val={len(vals)}')
    if {p['question_family'] for p in pairs}!=FAMILIES or {p['question_family'] for p in vals}!=FAMILIES:raise RuntimeError('Must include all seven families')
    ids=set();train_scenes=set();val_scenes=set()
    for split,data,scenes in [('train',pairs,train_scenes),('val',vals,val_scenes)]:
        for p in data:
            k=(split,p['question_id']);
            if k in ids: raise RuntimeError(f'Duplicate {k}')
            ids.add(k)
            if p['split']!=split:raise RuntimeError('Split mismatch')
            scenes.add(p['scene_token'])
            for cond in ('strong','weak'):
                r=p[cond]
                if r['condition']!=cond:raise RuntimeError('Condition mismatch')
                if r.get('evidence_reasoning_loss_mask') or r.get('reasoning_loss_mask') or r.get('evidence_loss_mask'):
                    raise RuntimeError('Unverified reasoning/evidence label enabled; refusing')
                if r.get('model_input_policy')!='IMAGE_AND_QUESTION_ONLY_NO_GOLD_BOXES':raise RuntimeError('Gold label leakage policy mismatch')
                if not r.get('answer_loss_mask'): raise RuntimeError('Missing answer supervision')
    if train_scenes & val_scenes:raise RuntimeError('Train/val scene leakage')
    print('DATASET train_pairs=',len(pairs),'val_pairs=',len(vals),'families=',len(FAMILIES),flush=True)
    print('TRAIN_FAMILIES',dict(Counter(p['question_family'] for p in pairs)),flush=True)
    random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    rng=random.Random(args.seed)
    order=list(range(len(pairs)))
    rng.shuffle(order)
    state=None
    if args.resume:
        # Checkpoints are generated locally by this trainer and considered trusted.
        state=torch.load(args.resume/'state.pt',map_location='cpu',weights_only=False)
        if state['seed']!=args.seed or state['train_order']!=order:raise RuntimeError('Checkpoint train order or seed differs')
        print('RESUME',args.resume,'next_pair',state['next_pair'],flush=True)
    base=smoke.load_base_module()
    base.MAX_SIDE=args.max_side
    base.load_images=lambda row:smoke.load_images(row,args.max_side)
    base.make_training_messages=smoke.make_training_messages
    processor=AutoProcessor.from_pretrained(smoke.MODEL_DIR,local_files_only=True)
    print('Loading Gemma-4-12B fresh base...',flush=True)
    model=AutoModelForImageTextToText.from_pretrained(smoke.MODEL_DIR,dtype=torch.bfloat16,low_cpu_mem_usage=True,local_files_only=True)
    lora=LoraConfig(r=8,lora_alpha=16,lora_dropout=0,bias='none',target_modules=['q_proj','v_proj'])
    model=PeftModel.from_pretrained(model,args.resume/'adapter',is_trainable=True) if args.resume else get_peft_model(model,lora)
    model.config.use_cache=False
    try:model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    except TypeError:model.gradient_checkpointing_enable()
    if hasattr(model,'enable_input_require_grads'):model.enable_input_require_grads()
    model=model.to('cuda').train()
    model.print_trainable_parameters()
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr,weight_decay=.01)
    next_pair=0;optimizer_steps=0;losses=[]
    if state:
        opt.load_state_dict(state['optimizer'])
        next_pair=int(state['next_pair']);optimizer_steps=int(state['optimizer_steps'])
        losses=state['losses']
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        random.setstate(state['python_rng'])
    if next_pair<0 or next_pair>len(pairs):raise RuntimeError('Invalid resume position')
    if next_pair%args.accumulate_pairs and next_pair!=len(pairs):raise RuntimeError('Checkpoint not at optimizer boundary')
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    total=len(pairs); t0=time.monotonic();rolling=[]
    print(f'TRAIN START {next_pair}/{total}; matched pairs, accumulation={args.accumulate_pairs}; CE only; max_side={args.max_side}',flush=True)
    for ix in range(next_pair,total):
        pair=pairs[order[ix]]
        remaining=min(args.accumulate_pairs,total-(ix//args.accumulate_pairs)*args.accumulate_pairs)
        pair_losses=[]
        for cond in ('strong','weak'):
            row=pair[cond];target=smoke.construct_target(row)
            batch,images,info=base.build_supervised_batch(processor,row,target)
            batch=base.move_batch_to_cuda(batch)
            result=model(**batch)
            loss=result.loss
            if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss at {ix} / {cond} / {pair["question_id"]}')
            pair_losses.append(float(loss.detach().cpu()))
            (loss/(2*remaining)).backward()
            del result,loss,batch,images,info
        losses.append({'train_index':ix,'question_id':pair['question_id'],'family':pair['question_family'],
                       'strong_loss':pair_losses[0],'weak_loss':pair_losses[1]})
        rolling.append(sum(pair_losses)/2)
        completed=ix+1
        boundary=(completed%args.accumulate_pairs==0 or completed==total)
        if boundary:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
            opt.step();opt.zero_grad(set_to_none=True);optimizer_steps+=1
            if completed%args.save_every_pairs==0 or completed==total:
                checkpoint(model,opt,args.output,completed,optimizer_steps,order,args.seed,losses,args.keep_checkpoints)
        if completed%args.log_every==0 or completed==total:
            elapsed=time.monotonic()-t0
            print(f'[{completed}/{total}] loss_avg={sum(rolling)/len(rolling):.4f} '
                  f'peakGiB={torch.cuda.max_memory_allocated()/1024**3:.2f} '
                  f'elapsed_min={elapsed/60:.1f} optimizer_steps={optimizer_steps}',flush=True)
            rolling=[]
    adapter=args.output/'final_adapter'
    if adapter.exists():raise RuntimeError(f'Final adapter exists, refusing overwrite: {adapter}')
    model.save_pretrained(adapter,safe_serialization=True)
    print('FINAL ADAPTER',adapter,flush=True)
    # Stratified deterministic validation sample, no training on validation examples.
    evaluations=[]
    if args.val_per_family:
        rng_val=random.Random(args.seed+1)
        family_groups=defaultdict(list)
        for p in vals:family_groups[p['question_family']].append(p)
        selected=[]
        for family in sorted(FAMILIES):
            group=family_groups[family][:]
            rng_val.shuffle(group)
            selected.extend(group[:args.val_per_family])
        model.eval();model.config.use_cache=True
        print('VAL START',len(selected),'pairs',flush=True)
        with (args.output/'val_predictions.jsonl').open('w',encoding='utf8') as fout:
            for i,p in enumerate(selected,1):
                record={'question_id':p['question_id'],'question_family':p['question_family']}
                for cond in ('strong','weak'):
                    raw,parsed=smoke.infer_one(model,processor,base,p[cond],args.max_new_tokens)
                    record[cond]={'raw':raw,'parsed':parsed,'answer_correct':isinstance(parsed,dict) and parsed.get('answer')==p[cond]['answer_target'],
                                  'sufficiency_correct':isinstance(parsed,dict) and parsed.get('sufficient_evidence')==(cond=='strong')}
                record['pair_correct']=record['strong']['answer_correct'] and record['weak']['answer_correct']
                fout.write(json.dumps(record,ensure_ascii=False)+'\n');fout.flush()
                evaluations.append(record)
                if i%10==0 or i==len(selected):print(f'VAL [{i}/{len(selected)}] pairs_correct={sum(x["pair_correct"] for x in evaluations)}',flush=True)
    metrics={
      'experiment':'full seven-family matched-pair grounded-answer SFT; no verified causal evidence or reasoning losses',
      'train_pairs':len(pairs),'val_pool_pairs':len(vals),'val_evaluated_pairs':len(evaluations),
      'optimizer_steps':optimizer_steps,'max_side':args.max_side,'accumulate_pairs':args.accumulate_pairs,
      'peak_vram_gib':round(torch.cuda.max_memory_allocated()/1024**3,3),
      'val_pair_success_rate':sum(x['pair_correct'] for x in evaluations)/len(evaluations) if evaluations else None,
      'by_family':{},
      'limitations':['Geometric candidate boxes are unverified','No verified causal evidence/rationale supervision','Weak visibility is unknown','No test examples used']
    }
    for f in sorted(FAMILIES):
        subset=[x for x in evaluations if x['question_family']==f]
        metrics['by_family'][f]={'n':len(subset),'strong_answer_acc':sum(x['strong']['answer_correct'] for x in subset)/len(subset) if subset else None,
               'weak_abstain_acc':sum(x['weak']['answer_correct'] for x in subset)/len(subset) if subset else None,
               'paired_acc':sum(x['pair_correct'] for x in subset)/len(subset) if subset else None}
    write_json_atomic(args.output/'full_report.json',metrics)
    print('FULL COMPLETE',adapter,'report=',args.output/'full_report.json',flush=True)

if __name__=='__main__':main()
