#!/usr/bin/env python3
"""Frozen-test structured zero-shot inference. No gold passed to model. Requires original v11 runners on HPC."""
import argparse, importlib.util, json, re, time, traceback
from pathlib import Path

import torch
from PIL import Image

ROOT = Path.home() / 'DriveAnswer'
TEST = ROOT / 'v11_evaluation/test_eval_instances_v11.jsonl'
NUSC = Path.home() / 'datasets/nuscenes'
OUT = ROOT / 'v11_evaluation/decision_v12/structured_zero_shot_v12'
SOURCES = {
 'gemma': 'run_gemma4_12b_test_v11.py',
 'internvl': 'run_internvl_test_v11.py',
 'llava': 'run_llava_test_v11.py',
 'molmo': 'run_molmo_test_v11.py',
}
SYSTEM_PROMPT = '''You are analyzing driving-camera observations.

Answer the original question using visual evidence from the supplied observations. Do not invent actors, actions, or relationships.

INTERPRETING THE SCENE
- The ego vehicle is the vehicle carrying the cameras.
- The ego vehicle does NOT need to appear in the images.
- Camera direction helps establish ahead, behind, left, and right.
- Descriptions such as "near a walkway" help identify a target.
  Do not require every background landmark to be visible.
- Identify the actor from the complete referring expression.
  Do not substitute an unrelated visible actor.

ANSWERING AND LOCALIZATION ARE SEPARATE
- Determine whether the question can be answered from visible evidence.
- Provide the best evidence-supported answer when possible.
- Do not automatically abstain because an exact bounding box is uncertain.
- Localize identifiable referred actors whenever possible.
- If the target cannot be reliably identified, do not invent a box.
- If the evidence cannot establish the requested answer, use null.
- Do not infer missing evidence from the question's wording alone.

BOUNDING BOX FORMAT
- Return normalized image coordinates from 0 to 1000.
- The left/top image edges are 0; right/bottom edges are 1000.
- Normalize x and y independently using image width and height.
- Do not use pixel coordinates or square-padding coordinates.
- Each actor entry must include observation_index, bbox, description.
- observation_index starts at 1.

TEMPORAL EVIDENCE
- To claim motion or a change in relationship over time, cite
  at least two distinct temporal observations supporting the claim.
- To claim cross-view or temporal identity recovery, cite at least
  two relevant observations supporting identity consistency.
- Do not fabricate temporal evidence.
- If temporal evidence is insufficient, explain what is missing.

DECISION QUESTIONS
- Report observed ego behavior, not a recommended action.
- Use changes across observations when available.
- Do not require explicit speedometer, brake, or control telemetry
  if visual evidence independently supports the answer.
- Do not invent a behavioral conclusion from a static image.

SUFFICIENCY
- sufficient_evidence=true means the supplied evidence establishes
  the answer to the original question.
- sufficient_evidence=false means it does not.
- Missing or uncertain localization does not automatically imply
  insufficient answer evidence.
- For insufficient evidence, set answer=null and explain why.

Return ONLY a compact JSON object with exactly these keys:
actors, evidence, answer, sufficient_evidence, missing_evidence.

actors: array of objects with observation_index, bbox, description.
evidence: array of objects with observation_index and description;
  include bbox when relevant.
answer: evidence-supported natural-language answer, or null.
sufficient_evidence: boolean.
missing_evidence: explanation, or empty string when sufficient.'''
V3_INSTRUCTION = ('Answer the original question using visible evidence. Identify referred actors '
 'and provide normalized 0-1000 boxes when identifiable. Answer sufficiency and localization '
 'are separate judgments. Cite distinct temporal observations when claiming motion, temporal '
 'change, or identity recovery. If the answer cannot be established, explain what is missing.')

def load_module(model):
 p=ROOT/'v11_evaluation'/SOURCES[model]
 if not p.is_file(): raise FileNotFoundError(f'Missing original runner: {p}')
 spec=importlib.util.spec_from_file_location('original_runner_'+model,p)
 mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
 return mod

def items(test_path):
 with test_path.open() as f:
  for line in f:
   if line.strip(): yield json.loads(line)

def select(rows, smoke, limit_pairs):
 if not smoke and not limit_pairs: return rows
 from collections import defaultdict
 by=defaultdict(dict)
 for r in rows: by[(r['question_family'],r['question_id'])][r['condition']]=r
 selected=[]; counts=defaultdict(int)
 for (family,qid),pair in by.items():
  if set(pair)!={'strong','weak'}: continue
  if counts[family] >= (2 if smoke else limit_pairs): continue
  counts[family]+=1
  selected.extend((pair['strong'],pair['weak']))
 return selected

def frame_line(i,f):
 t=f.get('time_index',f.get('step',0)); cam=f.get('camera','UNKNOWN_CAMERA')
 return f'Observation {i}: t{t:+d} | {cam}' if isinstance(t,int) else f'Observation {i}: {t} | {cam}'

def prompt(row):
 lines='\n'.join(frame_line(i,f) for i,f in enumerate(row['frames'],1))
 return SYSTEM_PROMPT+'\n\n'+V3_INSTRUCTION+'\n\n'+lines+'\n\nOriginal question: '+row['question']

def json_parse(raw):
 txt=raw.strip(); txt=re.sub(r'^```(?:json)?\s*|\s*```$','',txt, flags=re.I).strip()
 try: obj=json.loads(txt)
 except (ValueError,TypeError):
  m=re.search(r'\{.*\}',txt,re.S)
  if not m: return None,'invalid_json'
  try: obj=json.loads(m.group(0))
  except (ValueError,TypeError): return None,'invalid_json'
 if not isinstance(obj,dict): return None,'invalid_schema'
 keys=['actors','evidence','answer','sufficient_evidence','missing_evidence']
 if not all(k in obj for k in keys): return obj,'partial_json'
 if not isinstance(obj['actors'],list) or not isinstance(obj['evidence'],list) or not isinstance(obj['sufficient_evidence'],bool): return obj,'invalid_schema'
 return obj,'json'

def open_images(row):
 ims=[]
 for f in row['frames']:
  p=NUSC/f['filename']
  if not p.is_file(): raise FileNotFoundError(p)
  ims.append(p)
 return ims

def initialize(model,base):
 if model=='internvl':
  from transformers import AutoTokenizer,AutoModel
  tok=AutoTokenizer.from_pretrained(base.MODEL,trust_remote_code=True,use_fast=False)
  net=AutoModel.from_pretrained(base.MODEL,trust_remote_code=True,dtype=torch.bfloat16,low_cpu_mem_usage=True,use_flash_attn=False).eval().cuda()
  net.language_model.config._attn_implementation_internal='sdpa'
  return net,tok
 if model=='llava':
  from transformers import AutoProcessor,LlavaOnevisionForConditionalGeneration
  proc=AutoProcessor.from_pretrained(base.MODEL)
  net=LlavaOnevisionForConditionalGeneration.from_pretrained(base.MODEL,dtype=torch.bfloat16,low_cpu_mem_usage=True,attn_implementation='sdpa').eval().cuda()
  return net,proc
 from transformers import AutoProcessor,AutoModelForImageTextToText
 proc=AutoProcessor.from_pretrained(base.MODEL,trust_remote_code=True)
 net=AutoModelForImageTextToText.from_pretrained(base.MODEL,trust_remote_code=True,torch_dtype=torch.bfloat16 if model=='gemma' else 'auto',device_map='auto',low_cpu_mem_usage=True).eval()
 return net,proc

def infer(model,base,net,proc,row,max_tokens):
 paths=open_images(row); txt=prompt(row)
 if model=='internvl':
  pixels=torch.stack([base.load_image(p) for p in paths]).to(device='cuda',dtype=torch.bfloat16)
  q=''.join(f'Image-{i}: <image>\n' for i in range(1,len(paths)+1))+'\n'+txt
  with torch.inference_mode():
   result=net.chat(tokenizer=proc,pixel_values=pixels,question=q,generation_config={'max_new_tokens':max_tokens,'do_sample':False},num_patches_list=[1]*len(paths),history=None,return_history=False)
  return str(result[0] if isinstance(result,tuple) else result).strip()
 if model=='llava':
  images=[]
  for p in paths:
   with Image.open(p) as img: images.append(base.resize_image(img.copy()))
  messages=[{'role':'user','content':[{'type':'image'} for _ in paths]+[{'type':'text','text':txt}]}]
  text=proc.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)
  x=proc(text=text,images=images,return_tensors='pt')
  x={k:v.cuda() if torch.is_tensor(v) else v for k,v in x.items()}
  if 'pixel_values' in x: x['pixel_values']=x['pixel_values'].to(dtype=torch.bfloat16)
 else:
  content=[{'type':'text','text':txt}]
  for i,p in enumerate(paths,1):
   content.append({'type':'text','text':frame_line(i,row['frames'][i-1])})
   if model=='gemma': image=base.resize_image(p)
   else: image=str(p)
   content.append({'type':'image','image':image})
  x=proc.apply_chat_template([{'role':'user','content':content}],tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt')
  x={k:v.to(net.device) if torch.is_tensor(v) else v for k,v in x.items()}
 length=x['input_ids'].shape[1]
 with torch.inference_mode(): out=net.generate(**x,max_new_tokens=max_tokens,do_sample=False)
 return proc.batch_decode(out[:,length:],skip_special_tokens=True,clean_up_tokenization_spaces=False)[0].strip()

def main(model):
 ap=argparse.ArgumentParser()
 ap.add_argument('--test',type=Path,default=TEST)
 ap.add_argument('--smoke',action='store_true',help='Two strong/weak pairs per family')
 ap.add_argument('--limit-pairs',type=int,default=0,help='N complete pairs per family')
 ap.add_argument('--max-new-tokens',type=int,default=384)
 ap.add_argument('--output',type=Path)
 ap.add_argument('--retry-errors',action='store_true')
 args=ap.parse_args()
 rows=select(list(items(args.test)),args.smoke,args.limit_pairs)
 out=args.output or (OUT/f'{model}_{"smoke" if args.smoke or args.limit_pairs else "full"}.jsonl')
 out.parent.mkdir(parents=True,exist_ok=True)
 completed={}
 if out.exists():
  for line in out.open():
   if line.strip():
    r=json.loads(line); completed[r['eval_instance_id']]=r
 remaining=[r for r in rows if r['eval_instance_id'] not in completed or (args.retry_errors and completed[r['eval_instance_id']]['parse_status']=='runtime_error')]
 print(f'MODEL {model} total={len(rows)} remaining={len(remaining)} output={out}',flush=True)
 if not remaining: return
 base=load_module(model)
 if model in ('llava', 'molmo'):
  import os
  local = {
   'llava': '/tmp/da_llava_6157/model',
   'molmo': '/tmp/driveanswer_models/Molmo2-ER',
  }[model]
  assert Path(local, 'config.json').is_file(), local
  base.MODEL = Path(local)
 net,proc=initialize(model,base)
 print('MODEL LOADED',flush=True)
 with out.open('a',buffering=1) as handle:
  for i,row in enumerate(remaining,1):
   start=time.time(); raw=''; parsed=None; status='runtime_error'; err=None
   try:
    raw=infer(model,base,net,proc,row,args.max_new_tokens)
    parsed,status=json_parse(raw)
   except Exception as e:
    err=repr(e); torch.cuda.empty_cache() if torch.cuda.is_available() else None
   record={'eval_instance_id':row['eval_instance_id'],'question_id':row['question_id'],
           'question_family':row['question_family'],'condition':row['condition'],
           'raw_output':raw,'parsed_output':parsed,'parse_status':status,'error':err,
           'runtime_seconds':round(time.time()-start,2),'protocol':'qwen_v3_semantic_json_0_1000',
           'model':model}
   handle.write(json.dumps(record,ensure_ascii=False)+'\n')
   if i<=3 or i%25==0 or i==len(remaining):
    print(f'[{i}/{len(remaining)}] {row["eval_instance_id"]} {status} {err}',flush=True)
 print('COMPLETE',out,flush=True)

if __name__=='__main__':
 raise SystemExit('Use one of the run_*_structured_v12.py entry points')
