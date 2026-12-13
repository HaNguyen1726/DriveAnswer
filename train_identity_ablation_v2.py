#!/usr/bin/env python3
"""Exploratory identity decision-only LoRA. Candidate labels are not human gold."""
import argparse, hashlib, json, os, random, shutil, time, zipfile
from pathlib import Path
from collections import Counter, defaultdict

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def read_archive(path, split, dest=None):
    with zipfile.ZipFile(path) as z:
        rows=[json.loads(l) for l in z.read('candidates_NOT_GOLD.jsonl').splitlines() if l.strip()]
        names=set(z.namelist()); groups=defaultdict(dict)
        for r in rows:
            assert r['split']==split and r['condition'] in ('strong','control','weak')
            assert r['condition'] not in groups[r['question_id']]
            groups[r['question_id']][r['condition']]=r
            for f in r['frames']:
                name=f['filename']; assert name in names and name.startswith('images/') and '..' not in Path(name).parts
                if dest is not None:
                    p=dest/name; p.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(name) as src,p.open('wb') as dst: shutil.copyfileobj(src,dst)
        assert len({r['eval_instance_id'] for r in rows})==len(rows)
        assert len(rows)==(1200 if split=='train' else 120)
        for g in groups.values():
            assert set(g)=={'strong','control','weak'}
            s,c,w=(g[k] for k in ('strong','control','weak'))
            answer='SAME' if s['actor_a']['instance']==s['actor_b']['instance'] else 'DIFFERENT'
            assert s['candidate_answer']==c['candidate_answer']==answer and w['candidate_answer']=='ABSTAIN'
            for r in (c,w):
                assert r['scene_token']==s['scene_token'] and r['question_family']==s['question_family']
                assert [(f['source_filename'],f['camera'],f['timestamp']) for f in r['frames']]==[(f['source_filename'],f['camera'],f['timestamp']) for f in s['frames']]
        counts=Counter((g['strong']['question_family'],g['strong']['candidate_answer']) for g in groups.values())
        assert len(counts)==4 and set(counts.values())=={100 if split=='train' else 10},counts
        return rows,groups

def main():
    p=argparse.ArgumentParser(); root=Path('six_family_v12_work')
    p.add_argument('--model',choices=['gemma','qwen'],required=True); p.add_argument('--regime',choices=['full','strong-control'],required=True)
    p.add_argument('--train',type=Path,default=root/'identity_diagnostic_v2_train.zip'); p.add_argument('--test',type=Path,default=root/'identity_diagnostic_v2_test.zip')
    p.add_argument('--checkpoint',type=Path,default=None); p.add_argument('--output',type=Path,default=None)
    p.add_argument('--local',type=Path,default=None); p.add_argument('--resume',action='store_true'); p.add_argument('--audit-only',action='store_true'); p.add_argument('--accept-unverified-candidates',action='store_true')
    p.add_argument('--lr',type=float,default=2e-5); p.add_argument('--seed',type=int,default=898); p.add_argument('--accumulate-questions',type=int,default=3); p.add_argument('--save-every-steps',type=int,default=10)
    a=p.parse_args()
    a.checkpoint=a.checkpoint or Path('/tmp/da_'+a.model+'_identity/model')
    a.output=a.output or root/(a.model+'_identity_'+a.regime.replace('-','_')+'_v2')
    a.local=a.local or Path('/tmp/da_'+a.model+'_identity/train')
    conditions=('strong','control','weak') if a.regime=='full' else ('strong','control')
    assert a.accumulate_questions>0 and a.save_every_steps>0
    train_sha,test_sha=digest(a.train),digest(a.test)
    data=a.local/train_sha[:16]; data.mkdir(parents=True,exist_ok=True)
    train,groups=read_archive(a.train,'train',None if a.audit_only else data); test,_=read_archive(a.test,'test')
    scenes=lambda rows:{r['scene_token'] for r in rows}; sources=lambda rows:{f['source_filename'] for r in rows for f in r['frames']}
    assert not scenes(train)&scenes(test),'Scene leakage'; assert not sources(train)&sources(test),'Image leakage'
    baseline=root/'identity_diagnostic_v2_results/gemma_predictions.jsonl'
    b=[json.loads(l) for l in baseline.read_text().splitlines() if l.strip()]
    assert len(b)==120 and {r['eval_instance_id'] for r in b}=={r['eval_instance_id'] for r in test}
    assert {r['archive_sha256'] for r in b}=={test_sha},'Frozen test archive differs from zero-shot archive; resolve before training'
    print('AUDIT PASSED',len(train),len(test),'scenes',len(scenes(train)),len(scenes(test)),'zero overlap','test SHA256',test_sha,flush=True)
    if a.audit_only:return
    if not a.accept_unverified_candidates:p.error('Explicit --accept-unverified-candidates required for exploratory training')
    assert (a.checkpoint/'config.json').is_file()
    for idx in a.checkpoint.glob('*.safetensors.index.json'):
        assert all((a.checkpoint/f).is_file() for f in json.loads(idx.read_text())['weight_map'].values())
    for key,sub in [('CUDA_CACHE_PATH','cuda'),('XDG_CACHE_HOME','xdg'),('HF_HOME','hf'),('TORCHINDUCTOR_CACHE_DIR','torch'),('TRITON_CACHE_DIR','triton')]:
        path=a.local/'cache'/sub; path.mkdir(parents=True,exist_ok=True); os.environ[key]=str(path)
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch
    from peft import LoraConfig,PeftModel,get_peft_model
    from transformers import AutoModelForImageTextToText,AutoProcessor
    import structured_zeroshot_shared_v12 as shared
    from run_identity_diagnostic import PROMPT
    assert torch.cuda.is_available()
    random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    order=sorted(groups); random.Random(a.seed).shuffle(order)
    # Include both families in first optimizer group; then retain all questions once.
    first=[]
    for fam in sorted({g['strong']['question_family'] for g in groups.values()}):
        first.append(next(k for k in order if groups[k]['strong']['question_family']==fam))
    order=first+[k for k in order if k not in first]
    meta=dict(train_sha=train_sha,test_sha=test_sha,seed=a.seed,lr=a.lr,accumulate_questions=a.accumulate_questions,order=order,rank=16,alpha=32,model=a.model,regime=a.regime,conditions=list(conditions),supervision='candidate decision only; no rationale or EOS supervision')
    a.output.mkdir(parents=True,exist_ok=True); latest=a.output/'latest.json'; state=None
    if a.resume:
        pointer=json.loads(latest.read_text()); saved=a.output/pointer['directory']; state=torch.load(saved/'state.pt',map_location='cpu',weights_only=False); assert state['meta']==meta
    elif any(a.output.iterdir()): raise RuntimeError('Output is not empty; use --resume or a new --output')
    if a.model=='gemma':
        base=shared.load_module('gemma'); base.MODEL=a.checkpoint; shared.NUSC=data
        proc=AutoProcessor.from_pretrained(a.checkpoint,trust_remote_code=True,local_files_only=True)
        model=AutoModelForImageTextToText.from_pretrained(a.checkpoint,dtype=torch.bfloat16,low_cpu_mem_usage=True,local_files_only=True)
    else:
        import sys
        sys.path.insert(0,str(Path('v11_evaluation/decision_v12').resolve()))
        import run_qwen_prompt_v3 as v3
        from qwen_vl_utils import process_vision_info
        base=v3.base; base.qwen.MODEL_PATH=a.checkpoint; base.qwen.NUSC_ROOT=data
        model,proc=base.qwen.load_model()
        # Use the zero-shot loader and its processor configuration.
        if getattr(model,'is_loaded_in_4bit',False) or getattr(model,'is_loaded_in_8bit',False):
            raise RuntimeError('Quantized loader not supported by this matched LoRA experiment')
    targets=[n for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and n.endswith(('.q_proj','.v_proj')) and ('language_model' in n or 'text_model' in n)]
    if not targets: raise RuntimeError('No explicit language-model q/v projections found; inspect model.named_modules()')
    print('REGIME',a.regime,'supervised instances',len(order)*len(conditions),flush=True)
    print('TEXT LORA TARGETS',len(targets),targets[:3],flush=True)
    model=PeftModel.from_pretrained(model,saved/'adapter',is_trainable=True) if state else get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0,bias='none',target_modules=targets))
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    if hasattr(model,'enable_input_require_grads'):model.enable_input_require_grads()
    model=model.cuda().train(); model.print_trainable_parameters()
    params=[v for v in model.parameters() if v.requires_grad]; opt=torch.optim.AdamW(params,lr=a.lr,weight_decay=.01)
    start=steps=0
    if state:
        opt.load_state_dict(state['optimizer']); start=state['next']; steps=state['steps']; torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng']);random.setstate(state['python_rng'])
    def save(next_ix):
        name=f'checkpoint_{steps:04d}'; dest=a.output/name; tmp=a.output/(name+'.tmp')
        if tmp.exists():shutil.rmtree(tmp)
        tmp.mkdir(); model.save_pretrained(tmp/'adapter',safe_serialization=True)
        torch.save(dict(meta=meta,next=next_ix,steps=steps,optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),python_rng=random.getstate()),tmp/'state.pt')
        tmp.rename(dest); t=latest.with_suffix('.tmp');t.write_text(json.dumps({'directory':name,'next':next_ix}));t.replace(latest)
        for old in sorted(a.output.glob('checkpoint_[0-9]*'))[:-2]:
            if old.is_dir():shutil.rmtree(old)
        print('CHECKPOINT',dest,flush=True)
    def batch(row):
        content=[{'type':'text','text':PROMPT}]
        for i,f in enumerate(row['frames'],1):
            public={k:f[k] for k in ('filename','camera','timestamp','width','height') if k in f}
            if a.model=='gemma':
                content.extend([{'type':'text','text':shared.frame_line(i,public)},{'type':'image','image':base.resize_image(data/f['filename'])}])
            else:
                content.extend([{'type':'text','text':f'Observation {i}'},{'type':'image','image':str(data/f['filename'])}])
        messages=[{'role':'user','content':content}]
        if a.model=='gemma':
            x=proc.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt')
        else:
            text=proc.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            images,videos=process_vision_info(messages)
            x=proc(text=[text],images=images,videos=videos,return_tensors='pt')
        ids=x['input_ids']; n=ids.shape[-1]
        target='Answer: '+row['candidate_answer']+';'
        suffix=proc.tokenizer(target,add_special_tokens=False,return_tensors='pt')['input_ids']
        x['input_ids']=torch.cat([ids,suffix],dim=1)
        for k in ('attention_mask','token_type_ids','mm_token_type_ids'):
            if k in x:
                v=x[k]; assert v.ndim==2 and v.shape[-1]==n,(k,v.shape,n)
                extra=torch.ones_like(suffix,dtype=v.dtype) if k=='attention_mask' else torch.zeros_like(suffix,dtype=v.dtype)
                x[k]=torch.cat([v,extra],dim=1)
        if 'position_ids' in x:raise RuntimeError('Unexpected processor position_ids; inspect before training')
        x['labels']=torch.cat([torch.full_like(ids,-100),suffix],dim=1)
        assert (x['labels']!=-100).sum()==suffix.numel()
        return {k:v.cuda() if torch.is_tensor(v) else v for k,v in x.items()}
    opt.zero_grad(set_to_none=True); t0=time.monotonic()
    for ix in range(start,len(order),a.accumulate_questions):
        keys=order[ix:ix+a.accumulate_questions]; losses=[]
        for key in keys:
            for cond in conditions:
                row=groups[key][cond]; x=batch(row); result=model(**x); loss=result.loss
                if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss {key} {cond}')
                losses.append(loss.detach().item()); (loss/(len(conditions)*len(keys))).backward(); del x,result,loss
        grad=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True); opt.step(); opt.zero_grad(set_to_none=True);steps+=1
        completed=ix+len(keys)
        print(f'[{completed}/{len(order)}] step={steps} loss={sum(losses)/len(losses):.4f} grad={float(grad):.3f} peakGiB={torch.cuda.max_memory_allocated()/2**30:.2f} elapsed_min={(time.monotonic()-t0)/60:.1f}',flush=True)
        if steps==1 or steps%a.save_every_steps==0 or completed==len(order):save(completed)
    final=a.output/'final_adapter'
    if not final.exists():model.save_pretrained(final,safe_serialization=True)
    (a.output/'training_manifest.json').write_text(json.dumps({**meta,'steps':steps,'review_status':'UNVERIFIED_CANDIDATES'},indent=2))
    print('TRAIN COMPLETE',final,flush=True)

if __name__=='__main__':main()
