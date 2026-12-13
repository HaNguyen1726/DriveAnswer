#!/usr/bin/env python3
import argparse, hashlib, json, os, shutil, sys, time, zipfile
from pathlib import Path

PROMPT = ('Compare the two marked actors A and B using the supplied images only. '
          'Answer SAME if visual evidence establishes that they are the same physical vehicle, '
          'DIFFERENT if visual evidence establishes they are different physical vehicles, '
          'or ABSTAIN if identity cannot be established. Give your decision followed by a brief '
          'free-form explanation citing observable evidence. Do not assume identity from the question. '
          'Do not infer a decision solely from the presence of a mask. '
          'Use the format: Answer: SAME, DIFFERENT, or ABSTAIN; Explanation: your reasoning.')

def load_rows(p):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True,choices=['internvl','qwen','gemma','llava','molmo'])
    ap.add_argument('--checkpoint',required=True,type=Path)
    ap.add_argument('--adapter',required=True,type=Path)
    ap.add_argument('--archive',type=Path,default=Path('six_family_v12_work/identity_diagnostic_v2_test.zip'))
    ap.add_argument('--root',type=Path,default=Path.home()/'DriveAnswer')
    ap.add_argument('--local',type=Path,default=Path('/tmp/da_identity_v2'))
    ap.add_argument('--smoke-only',action='store_true')
    ap.add_argument('--max-new-tokens',type=int,default=384)
    args=ap.parse_args()
    root=args.root.resolve(); checkpoint=args.checkpoint.resolve(); archive=args.archive.resolve()
    if args.model not in ('gemma','qwen'): ap.error('Supports Gemma and Qwen only')
    adapter=args.adapter.resolve()
    assert (adapter/'adapter_config.json').is_file()
    adapter_sha=hashlib.sha256((adapter/'adapter_model.safetensors').read_bytes()).hexdigest()
    model_tag=args.model+'_identity_'+adapter.parent.name+'_'+adapter_sha[:12]
    if not (checkpoint/'config.json').is_file(): raise FileNotFoundError(checkpoint/'config.json')
    if not str(checkpoint).startswith('/tmp/'):
        raise ValueError('Stage the complete checkpoint on this node under /tmp first.')
    for idx in checkpoint.glob('*.safetensors.index.json'):
        missing=[p for p in set(json.loads(idx.read_text())['weight_map'].values()) if not (checkpoint/p).is_file()]
        if missing: raise FileNotFoundError(f'Missing shards: {missing}')
    args.local.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    work=args.local/digest[:16]; work.mkdir(exist_ok=True)
    for key,sub in [('CUDA_CACHE_PATH','cuda'),('XDG_CACHE_HOME','xdg'),('HF_HOME','hf')]:
        p=work/args.model/'cache'/sub; p.mkdir(parents=True,exist_ok=True); os.environ[key]=str(p)
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
    data=work/'data'; data.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            dest=(data/info.filename).resolve()
            if not dest.is_relative_to(data.resolve()): raise ValueError('Unsafe archive path')
            if info.is_dir(): continue
            if info.filename.endswith('.jsonl') or info.filename.startswith('images/'):
                dest.parent.mkdir(parents=True,exist_ok=True)
                with z.open(info) as src,dest.open('wb') as out: shutil.copyfileobj(src,out)
    rows=load_rows(data/'candidates_NOT_GOLD.jsonl')
    ids={r['eval_instance_id'] for r in rows}
    assert len(rows)==len(ids)==120
    groups={}
    for r in rows:
        groups.setdefault(r['question_id'],[]).append(r)
        for f in r['frames']: assert (data/f['filename']).is_file(),f['filename']
    assert len(groups)==40 and all({r['condition'] for r in g}=={'strong','control','weak'} for g in groups.values())
    # First complete three-condition question in each family, then all remaining rows.
    pilot=[]; seen=set()
    for group in groups.values():
        fam=group[0]['question_family']
        if fam not in seen: pilot.extend(group); seen.add(fam)
    pilot_ids={r['eval_instance_id'] for r in pilot}
    rows=pilot if args.smoke_only else pilot+[r for r in rows if r['eval_instance_id'] not in pilot_ids]
    dest=root/'six_family_v12_work/identity_diagnostic_v2_results'; dest.mkdir(parents=True,exist_ok=True)
    out=work/f'{model_tag}.jsonl'; saved=dest/f'{model_tag}_predictions.jsonl'
    if saved.exists() and not out.exists(): shutil.copy2(saved,out)
    done={}
    if out.exists():
        for r in load_rows(out):
            assert r['archive_sha256']==digest and r['eval_instance_id'] in ids and r['model']==model_tag and r['adapter_sha256']==adapter_sha
            assert r['eval_instance_id'] not in done
            done[r['eval_instance_id']]=r
    if any(r.get('error') for r in done.values()): raise RuntimeError('Existing output contains errors; inspect it before restarting.')
    sys.path.insert(0,str(root))
    if args.model=='qwen':
        sys.path.insert(0,str(root/'v11_evaluation/decision_v12'))
        import run_qwen_prompt_v3 as v3
        base=v3.base; base.qwen.MODEL_PATH=checkpoint; base.qwen.NUSC_ROOT=data
        def messages(row):
            content=[{'type':'text','text':PROMPT}]
            for i,f in enumerate(row['frames'],1):
                content.extend([{'type':'text','text':f'Observation {i}'},{'type':'image','image':str(data/f['filename'])}])
            return [{'role':'user','content':content}]
        base.build_messages=messages
        net,proc=base.qwen.load_model()
        from peft import PeftModel
        net=PeftModel.from_pretrained(net,adapter,is_trainable=False).eval()
        net.config.use_cache=True
        def infer(row):
            result=base.infer(net,proc,row,args.max_new_tokens)
            if not isinstance(result,dict) or result.get('error'): raise RuntimeError(str(result))
            return result['raw_output']
    else:
        import structured_zeroshot_shared_v12 as shared
        shared.NUSC=data
        shared.prompt=lambda row: PROMPT
        base=shared.load_module(args.model); base.MODEL=checkpoint
        net,proc=shared.initialize(args.model,base)
        from peft import PeftModel
        net=PeftModel.from_pretrained(net,adapter,is_trainable=False).eval()
        net.config.use_cache=True
        def infer(row): return shared.infer(args.model,base,net,proc,row,args.max_new_tokens)
    print('MODEL LOADED',args.model,flush=True)
    for i,r in enumerate(rows,1):
        eid=r['eval_instance_id']
        if eid not in done:
            # Pass only observation information and question; never candidate answers or intervention labels.
            public={k:r[k] for k in ['eval_instance_id','question_id','question_family','question']}
            public['frames']=[{k:f[k] for k in ('filename','camera','timestamp','width','height') if k in f} for f in r['frames']]
            # The legacy Qwen infer function may retain condition in its bookkeeping. Use a constant.
            public['condition']='unspecified'
            t=time.monotonic(); raw=infer(public)
            if not isinstance(raw,str) or not raw.strip(): raise RuntimeError(f'Empty response: {eid}')
            result={k:r[k] for k in ('eval_instance_id','question_id','question_family','condition','scene_token')}
            result.update(model=model_tag,adapter_sha256=adapter_sha,raw_output=raw,error=None,runtime_seconds=time.monotonic()-t,archive_sha256=digest,protocol='identity_v2_freeform',review_status='UNVERIFIED_CANDIDATES')
            with out.open('a') as f: f.write(json.dumps(result,ensure_ascii=False)+'\n')
            done[eid]=result
        print(f'[{i}/{len(rows)}] {eid}',str(done[eid]['raw_output'])[:100],flush=True)
        if i==len(pilot):
            assert pilot_ids<=done.keys(); shutil.copy2(out,saved)
            print('SMOKE PASSED: 6/6 nonempty responses (not semantic validation)',flush=True)
    assert {r['eval_instance_id'] for r in rows}<=done.keys()
    shutil.copy2(out,saved)
    print('SAVED',saved,'rows',len(done),flush=True)

if __name__=='__main__': main()
