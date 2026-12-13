#!/usr/bin/env python3
"""Qwen3-VL-8B seven-family grounded-answer LoRA training.

Runs either a 14-pair smoke or full 13,575-pair train epoch. No test access.
Uses same tracked target JSON as Gemma; boxes are provisional geometry, causal
reasoning/evidence never supervised. Output directories non-overwriting.
The Qwen multimodal batching path MUST pass the smoke test before full use.
"""
import os, argparse, json, random, time, shutil
from pathlib import Path
from collections import defaultdict,Counter

CACHE=Path('/tmp')/os.environ.get('USER','driveanswer')/'qwen_seven_grounded_v12'
for key,sub in [('CUDA_CACHE_PATH','nv'),('TORCHINDUCTOR_CACHE_DIR','torch'),('TRITON_CACHE_DIR','triton'),('HF_HOME','hf')]:
    p=Path(os.environ.get(key,str(CACHE/sub)));p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)

import torch
from transformers import AutoProcessor,AutoModelForImageTextToText
from peft import LoraConfig,get_peft_model,PeftModel
import train_tracked_gemma_smoke_v12 as common

FAMILIES={
 'QF_CROSS_VIEW_RECOVERY','QF_SPATIAL_RELATION','QF_TEMPORAL_RECOVERY',
 'QF_MAP_RELATION','QF_MOTION_STATE','QF_TEMPORAL_RELATION',
 'QF_EVIDENCE_CONDITIONED_DECISION'}

def jsonl(path):
    with path.open(encoding='utf8') as f:
        for n,s in enumerate(f,1):
            if s.strip():
                try:yield json.loads(s)
                except Exception as e:raise ValueError(f'{path}:{n}: {e}') from e

def atomic(path,obj):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2)+'\n')
    temp.replace(path)

def messages(row,answer=None):
    content=common.user_content(row)
    msgs=[{'role':'user','content':content}]
    if answer is not None:msgs.append({'role':'assistant','content':[{'type':'text','text':answer}]})
    return msgs

def batch_one(processor,row,answer,max_side):
    imgs=common.load_images(row,max_side)
    # The Qwen native processor accepts image placeholders from its chat template
    # and a parallel list of image tensors. No gold labels in the user message.
    prefix=processor.apply_chat_template(messages(row),tokenize=False,add_generation_prompt=True)
    full=processor.apply_chat_template(messages(row,answer),tokenize=False,add_generation_prompt=False)
    p=processor(text=[prefix],images=imgs,return_tensors='pt')
    z=processor(text=[full],images=imgs,return_tensors='pt')
    ids=p['input_ids'][0];allids=z['input_ids'][0]
    start=len(ids)
    if len(allids)<=start or not torch.equal(allids[:start],ids):
        # Tokenization around the assistant boundary may vary by tokenizer.
        # Refuse unsafe masking; do not train against image/prompt tokens.
        raise RuntimeError('Qwen prefix token IDs are not a strict prefix of full supervised batch; do not continue')
    labels=allids.clone();labels[:start]=-100
    if not (labels!=-100).any():raise RuntimeError('No supervised tokens')
    z['labels']=labels.unsqueeze(0)
    return {k:(v.to('cuda') if torch.is_tensor(v) else v) for k,v in z.items()}

def save(model,opt,out,idx,steps,order,seed,keep):
    parent=out/'checkpoints';parent.mkdir(exist_ok=True,parents=True)
    dest=parent/f'pair_{idx:05d}'
    tmp=parent/f'.pair_{idx:05d}.tmp'
    if dest.exists():raise RuntimeError('Checkpoint exists: '+str(dest))
    if tmp.exists():shutil.rmtree(tmp)
    tmp.mkdir()
    model.save_pretrained(tmp/'adapter',safe_serialization=True)
    torch.save({'next_pair':idx,'steps':steps,'order':order,'seed':seed,
      'optimizer':opt.state_dict(),'torch_rng':torch.get_rng_state(),
      'cuda_rng':torch.cuda.get_rng_state_all(),'python_rng':random.getstate()},tmp/'state.pt')
    tmp.rename(dest)
    atomic(out/'latest_checkpoint.json',{'checkpoint':str(dest.resolve()),'next_pair':idx,'optimizer_steps':steps})
    dirs=sorted(p for p in parent.glob('pair_*') if p.is_dir())
    for d in dirs[:-keep]:shutil.rmtree(d)
    print('CHECKPOINT',idx,dest,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    root=Path('v11_evaluation/decision_v12/grounded_supervision')
    ap.add_argument('--train',type=Path,default=root/'evidence_targets_v12/train_pairs.jsonl')
    ap.add_argument('--smoke-file',type=Path,default=root/'evidence_targets_v12/train_smoke_pairs.jsonl')
    ap.add_argument('--model',type=Path,default=Path.home()/'models/Qwen3-VL-8B-Instruct')
    ap.add_argument('--output',type=Path,default=root/'qwen_tracked_full_v12')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--resume',type=Path)
    ap.add_argument('--accumulate-pairs',type=int,default=2)
    ap.add_argument('--save-every',type=int,default=500)
    ap.add_argument('--keep',type=int,default=2)
    ap.add_argument('--max-side',type=int,default=224)
    ap.add_argument('--lr',type=float,default=3e-5)
    ap.add_argument('--seed',type=int,default=898)
    ap.add_argument('--log-every',type=int,default=25)
    args=ap.parse_args()
    if not torch.cuda.is_available():raise SystemExit('Must run inside a GPU allocation')
    if args.accumulate_pairs<1 or args.save_every<1:raise SystemExit('Invalid accumulation/save settings')
    source=args.smoke_file if args.smoke else args.train
    if not source.is_file() or not args.model.is_dir():raise SystemExit(f'Missing data/model: {source}, {args.model}')
    if args.resume and args.smoke:raise SystemExit('Resume only supported for full run')
    if args.smoke and args.output==root/'qwen_tracked_full_v12':args.output=root/'qwen_tracked_smoke_v12'
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise SystemExit('Refusing to overwrite nonempty output: '+str(args.output))
    pairs=list(jsonl(source))
    expected=14 if args.smoke else 13575
    if len(pairs)!=expected or {x['question_family'] for x in pairs}!=FAMILIES:
        raise RuntimeError(f'Expected {expected} seven-family pairs, got {len(pairs)}')
    for p in pairs:
        if p['split']!='train':raise RuntimeError('Only train split permitted')
        for cond in ('strong','weak'):
            r=p[cond]
            if r['condition']!=cond or r.get('model_input_policy')!='IMAGE_AND_QUESTION_ONLY_NO_GOLD_BOXES':
                raise RuntimeError('Invalid input/condition policy')
            if any(r.get(k) for k in ('evidence_reasoning_loss_mask','evidence_loss_mask','reasoning_loss_mask')):
                raise RuntimeError('Unverified causal evidence supervision is forbidden')
    args.output.mkdir(parents=True,exist_ok=True)
    random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
    order=list(range(len(pairs)));random.Random(args.seed).shuffle(order)
    state=None
    if args.resume:
        state=torch.load(args.resume/'state.pt',map_location='cpu',weights_only=False)
        if state['order']!=order or state['seed']!=args.seed:raise RuntimeError('Resume order mismatch')
    processor=AutoProcessor.from_pretrained(args.model,local_files_only=True)
    model=AutoModelForImageTextToText.from_pretrained(args.model,dtype=torch.bfloat16,low_cpu_mem_usage=True,local_files_only=True)
    if state:
        model=PeftModel.from_pretrained(model,args.resume/'adapter',is_trainable=True)
    else:
        model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0,bias='none',target_modules=['q_proj','v_proj']))
    model.config.use_cache=False
    try:model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    except TypeError:model.gradient_checkpointing_enable()
    if hasattr(model,'enable_input_require_grads'):model.enable_input_require_grads()
    model=model.to('cuda').train()
    model.print_trainable_parameters()
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr,weight_decay=.01)
    step=0;start=0
    if state:
        opt.load_state_dict(state['optimizer']);start=state['next_pair'];step=state['steps']
        torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng']);random.setstate(state['python_rng'])
    if start%args.accumulate_pairs and start!=len(pairs):raise RuntimeError('Resume not on optimizer boundary')
    print('START','smoke' if args.smoke else 'full','pairs',len(pairs),'resume',start,flush=True)
    opt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();start_t=time.monotonic();recent=[]
    for i in range(start,len(pairs)):
        pair=pairs[order[i]];denom=min(args.accumulate_pairs,len(pairs)-(i//args.accumulate_pairs)*args.accumulate_pairs)
        for cond in ('strong','weak'):
            row=pair[cond];target=common.construct_target(row)
            b=batch_one(processor,row,target,args.max_side)
            o=model(**b)
            if not torch.isfinite(o.loss):raise RuntimeError(f'Nonfinite loss at pair {i}, {cond}')
            recent.append(float(o.loss.detach().cpu()))
            (o.loss/(2*denom)).backward()
            del b,o
        done=i+1
        if done%args.accumulate_pairs==0 or done==len(pairs):
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
            opt.step();opt.zero_grad(set_to_none=True);step+=1
            if not args.smoke and (done%args.save_every==0 or done==len(pairs)):
                save(model,opt,args.output,done,step,order,args.seed,args.keep)
        if done%args.log_every==0 or done==len(pairs):
            print(f'[{done}/{len(pairs)}] loss={sum(recent)/len(recent):.4f} '
                  f'peakGiB={torch.cuda.max_memory_allocated()/1024**3:.2f} '
                  f'min={(time.monotonic()-start_t)/60:.1f}',flush=True)
            recent=[]
    adapter=args.output/'final_adapter'
    if adapter.exists():raise RuntimeError('Final adapter already exists')
    model.save_pretrained(adapter,safe_serialization=True)
    atomic(args.output/'training_report.json',{'train_pairs':len(pairs),'optimizer_steps':step,
      'max_side':args.max_side,'train_objective':'structured answer, sufficiency, eligible provisional actor geometry; no causal evidence/rationale loss',
      'smoke':args.smoke,'peak_vram_gib':round(torch.cuda.max_memory_allocated()/1024**3,3)})
    print('COMPLETE',adapter,flush=True)
if __name__=='__main__':main()
