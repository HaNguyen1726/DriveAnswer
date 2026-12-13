#!/usr/bin/env python3
"""Seven-family DriveAnswer Gemma tracked-geometric-grounding smoke trainer.

CRITICAL: This is NOT full reasoning supervision. The merged manifests do not
provide verified evidence rationales, so no reasoning/evidence loss is trained.
Strong: semantic answer + benchmark sufficiency + candidate visible actor boxes.
Weak: ABSTAIN + benchmark insufficiency; NO negative grounding assertion.
Input: raw images, camera labels and question only (NO hidden annotations).
Outputs isolated from earlier Gemma/Qwen runs.
"""
import os
from pathlib import Path
CACHE = Path('/tmp') / os.environ.get('USER','driveanswer') / 'gemma_grounded_v12'
for var,sub in [('CUDA_CACHE_PATH','nv'),('TORCHINDUCTOR_CACHE_DIR','torch'),
                ('TRITON_CACHE_DIR','triton'),('HF_HOME','hf')]:
    p=CACHE/sub
    p.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault(var,str(p))

import argparse
import importlib.util
import json
import random
import time
from collections import defaultdict

import torch
from PIL import Image
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

BASE_SCRIPT = Path('v11_evaluation/decision_v12/gemma_six_family/full/train_gemma_six_family.py')
MODEL_DIR = Path.home()/'models/gemma-4-12B-it'
IMAGE_DIR = Path.home()/'datasets/nuscenes'


def read_jsonl(path):
    with path.open() as f:
        for ln in f:
            if ln.strip(): yield json.loads(ln)


def load_base_module():
    if not BASE_SCRIPT.is_file(): raise RuntimeError(f'Missing proven Gemma trainer: {BASE_SCRIPT}')
    spec=importlib.util.spec_from_file_location('grounded_v12_gemma_base',BASE_SCRIPT)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def construct_target(instance):
    """Only serializes available labels; does NOT invent evidence reasoning."""
    is_strong=instance['condition']=='strong'
    result = {
        'sufficient_evidence': is_strong,
        'answer': instance['answer_target'],
    }
    if is_strong and instance.get('grounding_loss_mask'):
        result['actors'] = [
            {'role':a['role'], 'observation_index':int(a['observation_index']),
             'bbox_xyxy':[round(float(v),2) for v in a['bbox_xyxy']]}
            for a in instance['actors_gold_candidate']
        ]
    # Tracked observation indices are supervised only as actor-box geometry, never as causal evidence.
    # Absence of actors means UNSUPERVISED, not known-empty. Never tell model
    # weak actor is not visible merely because weak annotation is unavailable.
    # Evidence, reasoning and missing_evidence are intentionally NOT supervised.
    return json.dumps(result,ensure_ascii=False,separators=(',',':'))


def user_content(instance):
    frames=instance['frames']
    metadata='\n'.join(
        f"Observation {i}: {fr.get('label') or 'step='+str(fr.get('step','?'))+' | '+str(fr.get('camera','?'))}"
        for i,fr in enumerate(frames,1))
    prompt = (
        'Analyze only the supplied camera observations. Do not assume invisible events. '
        'Return compact JSON. Determine whether evidence is sufficient and answer the question '
        'or use ABSTAIN. When you can identify the referenced actors, provide their role, '
        'observation_index (1-based), and bbox_xyxy in ORIGINAL camera-image pixel coordinates. '
        'Do not invent observations, boxes or unsupported reasoning. '\
        '\n\nCamera metadata:\n' + metadata + '\n\nQuestion: '+instance['question']
    )
    return ([{'type':'image'} for _ in frames] + [{'type':'text','text':prompt}])


def make_training_messages(instance,target):
    return [
        {'role':'user','content':user_content(instance)},
        {'role':'assistant','content':[{'type':'text','text':target}]},
    ]


def load_images(instance,max_side=224):
    imgs=[]
    for fr in instance['frames']:
        raw=fr.get('filename') or fr.get('image_path')
        if not raw: raise ValueError(f'Missing image path {instance["question_id"]}')
        path=Path(raw)
        if not path.is_absolute(): path=IMAGE_DIR/path
        with Image.open(path) as im:
            im=im.convert('RGB')
            w,h=im.size
            scale=min(1,max_side/max(w,h))
            if scale<1:
                im=im.resize((max(1,round(w*scale)),max(1,round(h*scale))),Image.Resampling.BICUBIC)
            imgs.append(im)
    return imgs


def infer_one(model,processor,base,instance,max_new_tokens):
    messages=[{'role':'user','content':user_content(instance)}]
    text=processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
    images=load_images(instance)
    batch=processor(text=text,images=images,return_tensors='pt')
    batch=base.move_batch_to_cuda(batch)
    with torch.inference_mode():
        generated=model.generate(**batch,max_new_tokens=max_new_tokens,do_sample=False)
    tokens=generated[:,batch['input_ids'].shape[1]:]
    raw=processor.batch_decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0].strip()
    try: parsed=json.loads(raw)
    except (ValueError,TypeError): parsed=None
    del batch,generated,images,tokens
    return raw,parsed


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke',type=Path,default=Path('v11_evaluation/decision_v12/grounded_supervision/evidence_targets_v12/train_smoke_pairs.jsonl'))
    ap.add_argument('--val',type=Path,default=Path('v11_evaluation/decision_v12/grounded_supervision/evidence_targets_v12/val_pairs.jsonl'))
    ap.add_argument('--output',type=Path,default=Path('v11_evaluation/decision_v12/grounded_supervision/gemma_tracked_smoke_v12'))
    ap.add_argument('--max-new-tokens',type=int,default=300)
    args=ap.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit('Refusing to overwrite existing smoke outputs; use a new --output path')
    args.output.mkdir(parents=True,exist_ok=True)
    random.seed(898);torch.manual_seed(898)
    train=list(read_jsonl(args.smoke))
    if len(train)!=14 or len({x['question_family'] for x in train})!=7:
        raise RuntimeError('Expected 14 train pairs, two per family')
    val_by_family={}
    for row in read_jsonl(args.val):
        val_by_family.setdefault(row['question_family'],row)
        if len(val_by_family)==7:break
    if len(val_by_family)!=7: raise RuntimeError('Expected validation example in every family')
    print('TRAIN_PAIRS',len(train),'VAL_PAIRS',len(val_by_family),flush=True)
    base=load_base_module()
    base.MAX_SIDE=224
    base.load_images=lambda instance:load_images(instance,224)
    base.make_training_messages=make_training_messages
    # base.build_supervised_batch token-masks the prompt, supervising only JSON output.
    print('Loading Gemma processor and fresh base...',flush=True)
    processor=AutoProcessor.from_pretrained(MODEL_DIR)
    model=AutoModelForImageTextToText.from_pretrained(MODEL_DIR,dtype=torch.bfloat16,low_cpu_mem_usage=True)
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0,bias='none',target_modules=['q_proj','v_proj']))
    model.config.use_cache=False
    try:model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    except TypeError:model.gradient_checkpointing_enable()
    if hasattr(model,'enable_input_require_grads'):model.enable_input_require_grads()
    model=model.to('cuda').train()
    torch.cuda.reset_peak_memory_stats()
    model.print_trainable_parameters()
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-5,weight_decay=0.01)
    print('Training matched pairs; 0.5 strong CE + 0.5 weak CE; accumulation=2 pairs',flush=True)
    optimizer.zero_grad(set_to_none=True)
    train_details=[]
    for n,pair in enumerate(train,1):
        losses=[]
        for cond in ('strong','weak'):
            row=pair[cond]
            target=construct_target(row)
            batch,images,info=base.build_supervised_batch(processor,row,target)
            batch=base.move_batch_to_cuda(batch)
            outputs=model(**batch)
            loss=outputs.loss
            if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss pair {n} {cond}')
            losses.append(float(loss.detach()))
            (loss/4.0).backward() # 2 examples/pair, 2 pair/optimizer step
            del outputs,loss,batch,images
        if n%2==0 or n==len(train):
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0)
            optimizer.step();optimizer.zero_grad(set_to_none=True)
        print(f'[{n}/{len(train)}] {pair["question_family"]} strong={losses[0]:.4f} weak={losses[1]:.4f} peakGiB={torch.cuda.max_memory_allocated()/1024**3:.2f}',flush=True)
        train_details.append({'question_id':pair['question_id'],'family':pair['question_family'],'strong_loss':losses[0],'weak_loss':losses[1]})
    model.eval();model.config.use_cache=True
    evaluations=[]
    for family,pair in val_by_family.items():
        outcome={'question_id':pair['question_id'],'family':family}
        for cond in ('strong','weak'):
            raw,parsed=infer_one(model,processor,base,pair[cond],args.max_new_tokens)
            outcome[cond]={'raw':raw,'parsed':parsed,
                           'expected_answer':pair[cond]['answer_target'],
                           'answer_correct':isinstance(parsed,dict) and parsed.get('answer')==pair[cond]['answer_target']}
        outcome['pair_success']=outcome['strong']['answer_correct'] and outcome['weak']['answer_correct']
        evaluations.append(outcome)
        print('VAL',family,'strong=',outcome['strong']['answer_correct'],'weak=',outcome['weak']['answer_correct'],flush=True)
    adapter=args.output/'adapter'
    model.save_pretrained(adapter)
    report={
        'experiment':'tracked geometric candidate grounding + answer/sufficiency SFT smoke, no causal reasoning loss',
        'train_pairs':len(train),'val_pairs':len(evaluations),
        'peak_vram_gib':round(torch.cuda.max_memory_allocated()/1024**3,3),
        'validation_pair_success':sum(x['pair_success'] for x in evaluations)/len(evaluations),
        'train_details':train_details,'validation':evaluations,
        'limitations':['Candidate boxes not visually validated','Evidence attribution and free-text reasoning not supervised','Weak visibility not inferred from missing box','No test-set evaluation performed'],
    }
    (args.output/'smoke_report.json').write_text(json.dumps(report,indent=2))
    print('SMOKE COMPLETE', 'adapter=',adapter,'report=',args.output/'smoke_report.json',flush=True)

if __name__=='__main__':main()
