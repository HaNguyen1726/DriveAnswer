#!/usr/bin/env python3
"""Generate a review-only, three-condition identity-persistence diagnostic."""
import argparse
import csv
import hashlib
import html
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageStat

CAMS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK',
        'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')
RING = ('CAM_FRONT','CAM_FRONT_RIGHT','CAM_BACK_RIGHT','CAM_BACK','CAM_BACK_LEFT','CAM_FRONT_LEFT')
ADJACENT = {(c,RING[(i+j)%len(RING)]) for i,c in enumerate(RING) for j in (-1,1)}
CROSS = 'QF_CROSS_VIEW_RECOVERY'
TEMP = 'QF_TEMPORAL_RECOVERY'
CONDITIONS = ('strong', 'control', 'weak')
QUESTION = ('Do marked actors A (first observation) and B (last observation) '
            'represent the same physical vehicle? Use only the supplied visual '
            'evidence. Answer SAME, DIFFERENT, or ABSTAIN if identity cannot be '
            'established. Explain briefly which visual evidence supports your judgment.')


def read_scenes(path):
    with path.open() as f:
        return {r['scene_token'] for line in f if line.strip()
                for r in [json.loads(line)]}


def write_jsonl(path, rows):
    with path.open('w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def write_csv(path, rows, fields):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(b):
    return max(0, b[2]-b[0]) * max(0, b[3]-b[1])


def padded_box(obj):
    x, y, X, Y = obj['bbox']
    return (max(0, int(x)-4), max(0, int(y)-4),
            min(obj['width']-1, math.ceil(X)+4), min(obj['height']-1, math.ceil(Y)+4))


def visible_in_image(obj, min_fraction=.001):
    w, h = obj['width'], obj['height']
    return intersection(obj['bbox'], (0, 0, w, h)) >= min_fraction*w*h


def control_mask(obj, obstacles):
    """Same dimensions as the target mask, placed away from projected actors.

    This is a geometry filter, not proof that the region is irrelevant.
    Prefer a nearby region with similar vertical position; review visually.
    """
    box = padded_box(obj)
    w, h = obj['width'], obj['height']
    bw, bh = box[2]-box[0], box[3]-box[1]
    if bw <= 0 or bh <= 0 or bw >= w-4 or bh >= h-4:
        return None
    # A reproducible grid plus vertical alignment with the target.
    xs = sorted(set([int(x) for x in np.linspace(3, w-bw-4, 14)]))
    ys = sorted(set([int(y) for y in np.linspace(3, h-bh-4, 10)] + [max(3, min(h-bh-4, box[1]))]))
    choices = []
    for y in ys:
        for x in xs:
            b = (x, y, x+bw, y+bh)
            if intersection(b, box) > 0:
                continue
            if any(intersection(b, o['bbox']) > 0 for o in obstacles):
                continue
            # Prefer similar elevation; avoid hiding the marked object's immediate context.
            dx = abs(x-box[0])/w
            dy = abs(y-box[1])/h
            if dx < .06 and dy < .06:
                continue
            choices.append((dy + .20*dx, b))
    return min(choices)[1] if choices else None


def source_quality(root, obj):
    """A deliberately weak photometric screen; not an occlusion detector."""
    try:
        with Image.open(root/obj['filename']) as src:
            im = src.convert('L')
            crop = im.crop(padded_box(obj))
            crop.thumbnail((96, 96))
            stats = ImageStat.Stat(crop)
            im.thumbnail((160, 90))
            scene_mean = ImageStat.Stat(im).mean[0]
            return scene_mean >= 28 and stats.mean[0] >= 18 and stats.stddev[0] >= 8
    except (OSError, ValueError):
        return False


def render_marked(root, obj, label, path, mask=None):
    with Image.open(root/obj['filename']) as src:
        im = src.convert('RGB')
    b = padded_box(obj)
    if mask is not None:
        ImageDraw.Draw(im).rectangle(mask, fill=(112, 112, 112))
    # Crop is generated AFTER the mask; no unmasked target leaks through the inset.
    inset = ImageOps.contain(im.crop((b[0], b[1], b[2]+1, b[3]+1)), (380, 240))
    d = ImageDraw.Draw(im)
    d.rectangle(b, outline='#ffdd00', width=5)
    d.text((b[0]+5, max(0, b[1]-18)), label, fill='#ffdd00', stroke_width=2, stroke_fill='black')
    im.thumbnail((1000, 600))
    canvas = Image.new('RGB', (1000, 850), 'white')
    canvas.paste(im, ((1000-im.width)//2, 0))
    canvas.paste(inset, ((1000-inset.width)//2, 610))
    ImageDraw.Draw(canvas).text((12, 620), f'Actor {label} detail', fill='black')
    canvas.save(path, quality=94)


def render_context(root, f, path):
    with Image.open(root/f['filename']) as src:
        im = ImageOps.contain(src.convert('RGB'), (1000, 600))
    canvas = Image.new('RGB', (1000, 850), 'white')
    canvas.paste(im, ((1000-im.width)//2, 0))
    canvas.save(path, quality=94)


def match_distance(s, d, max_ratio):
    if s['signature'] != d['signature'] or s['category'] != d['category']:
        return None
    if s['scene_token'] == d['scene_token']:
        return None
    ratios = [max(s[k]['area'], d[k]['area']) / min(s[k]['area'], d[k]['area'])
              for k in ('actor_a', 'actor_b')]
    if max(ratios) > max_ratio:
        return None
    if s['family'] == TEMP and abs(s['elapsed_us']-d['elapsed_us']) > 250000:
        return None
    return sum(math.log(x) for x in ratios)


def select_matched(pool, target, ratio, check=None):
    """Greedy matching of balanced label pairs with exact camera signature.

    Each selected question uses a distinct scene within its family. No claim
    of global optimality is made. A failed match is not silently relaxed.
    """
    sgroups, dgroups = defaultdict(list), defaultdict(list)
    for p in pool:
        key = (p['signature'], p['category'])
        (sgroups if p['answer']=='SAME' else dgroups)[key].append(p)
    edges = []
    for key in sgroups.keys() & dgroups.keys():
        for s in sgroups[key]:
            # Keep best 12 edges per positive to bound memory.
            opts = []
            for d in dgroups[key]:
                dist = match_distance(s,d,ratio)
                if dist is not None:
                    opts.append((dist, d['key'], d))
            for dist, _, d in sorted(opts, key=lambda q:(q[0],q[1]))[:12]:
                edges.append((dist, -min(s['quality'],d['quality']), s['key'],d['key'],s,d))
    used, result = set(), []
    for _,_,_,_,s,d in sorted(edges,key=lambda e:e[:4]):
        if s['scene_token'] in used or d['scene_token'] in used:
            continue
        if check is not None and (not check(s) or not check(d)):
            continue
        result.append((s,d))
        used.update((s['scene_token'], d['scene_token']))
        if len(result)*2 >= target:
            break
    return result


def make_review(out, rows, reviews):
    fields = ['question_id','family','scene_token','candidate_strong_answer','matched_group',
              'referents_correct','strong_visible','strong_judgment','control_judgment',
              'weak_judgment','control_irrelevant','approved','notes']
    write_csv(out/'REVIEW_REQUIRED.csv', reviews, fields)
    byid = defaultdict(list)
    for r in rows:
        byid[r['question_id']].append(r)
    parts = ['''<!doctype html><meta charset="utf-8"><title>Identity diagnostic review</title>
<style>body{font:15px system-ui;margin:24px;max-width:1600px}section{border-top:2px solid #aaa;padding:18px 0}img{width: min(260px,85vw);border:1px solid #aaa}a{display:inline-block;margin:3px}label{display:inline-block;margin:6px 10px 6px 0}select,input{padding:5px}button{padding:10px;margin:10px 0}h3{margin:8px 0}small{color:#555}.sticky{position:sticky;top:0;background:white;border-bottom:1px solid #aaa;padding:8px;z-index:1}</style>
<h1>Identity persistence — candidate review</h1>
<p>Judge images before revealing metadata labels. Strong and control must establish SAME or DIFFERENT; weak must genuinely be undecidable, not simply contain a mask. Reject tiny, occluded, or wrong referents. A mask control tests global mask presence, not every possible intervention shortcut.</p>
<div class="sticky"><button onclick="download()">Export review CSV</button> <span id="progress"></span></div>''']
    def select(name, opts):
        return f'<label>{name.replace("_"," ")} <select data-field="{name}"><option value=""></option>'+''.join(f'<option>{v}</option>' for v in opts)+'</select></label>'
    for review in reviews:
        q = review['question_id']
        esc = html.escape(q, quote=True)
        parts.append(f'<section data-id="{esc}"><h2>{esc}</h2>')
        # Conceal label until reviewer wants to compare it.
        parts.append('<details><summary>Metadata candidate label</summary>'+html.escape(review['candidate_strong_answer'])+'</details>')
        for row in byid[q]:
            parts.append('<h3>'+row['condition']+'</h3>')
            for f in row['frames']:
                name=html.escape(f['filename'],quote=True)
                parts.append(f'<a href="{name}" target="_blank" rel="noopener"><img loading="lazy" src="{name}"></a>')
        for field in ('referents_correct','strong_visible','control_irrelevant'):
            parts.append(select(field,['YES','NO','UNCLEAR']))
        for field in ('strong_judgment','control_judgment','weak_judgment'):
            parts.append(select(field,['SAME','DIFFERENT','ABSTAIN','UNCLEAR']))
        parts.append(select('approved',['YES','NO','UNCLEAR']))
        parts.append('<label>Notes <input data-field="notes" size="65"></label></section>')
    # JSON is constructed from SDK identifiers; escape closing script sequences defensively.
    data=json.dumps(reviews).replace('</','<\\/')
    parts.append('<script>const initial='+data+';const fields='+json.dumps(fields)+''';
const key='driveanswer_identity_v2_'+initial.map(r=>r.question_id).join('|');
let saved={}; try{saved=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){}
function collect(){const d={};document.querySelectorAll('section[data-id]').forEach(s=>{const row={};s.querySelectorAll('[data-field]').forEach(x=>row[x.dataset.field]=x.value);d[s.dataset.id]=row});return d}
function update(){const d=collect();try{localStorage.setItem(key,JSON.stringify(d))}catch(e){}document.getElementById('progress').textContent=Object.values(d).filter(x=>x.approved).length+' / '+initial.length+' reviewed'}
document.querySelectorAll('section[data-id]').forEach(s=>{s.querySelectorAll('[data-field]').forEach(x=>{if(saved[s.dataset.id]&&saved[s.dataset.id][x.dataset.field]!=null)x.value=saved[s.dataset.id][x.dataset.field];x.addEventListener('change',update)})});update();
function quote(x){return '"'+String(x??'').replaceAll('"','""')+'"'}
function download(){const d=collect();const csv=[fields.map(quote).join(','),...initial.map(r=>{const a={...r,...d[r.question_id]};return fields.map(k=>quote(a[k])).join(',')})].join('\\n');const u=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));const a=document.createElement('a');a.href=u;a.download='identity_review.csv';a.click();URL.revokeObjectURL(u)}
</script>''')
    (out/'index.html').write_text('\n'.join(parts))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path.home()/'DriveAnswer')
    p.add_argument('--nuscenes',type=Path,default=Path.home()/'datasets/nuscenes')
    p.add_argument('--split',choices=['test','train'],default='test')
    p.add_argument('--per-family',type=int,default=20)
    p.add_argument('--max-samples',type=int,default=1800)
    p.add_argument('--seed',type=int,default=20261210)
    p.add_argument('--min-area',type=float,default=.006)
    p.add_argument('--min-side',type=float,default=55)
    p.add_argument('--min-border',type=float,default=.015)
    p.add_argument('--max-overlap',type=float,default=.25)
    p.add_argument('--max-size-ratio',type=float,default=2.0)
    p.add_argument('--output',type=Path)
    p.add_argument('--exclude-scenes-from',type=Path,action='append',default=[])
    a=p.parse_args()
    if a.per_family <= 0 or a.per_family % 2:
        p.error('--per-family must be a positive even number (balanced labels)')
    if a.max_samples <= 0 or a.max_size_ratio < 1:
        p.error('invalid scan or matching limit')
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.geometry_utils import BoxVisibility, view_points
    rng=random.Random(a.seed)
    out=a.output or a.root/'six_family_v12_work'/f'identity_diagnostic_v2_{a.split}'
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'Output already exists: {out}. Use --output to preserve prior artifacts.')
    out.mkdir(parents=True,exist_ok=True); (out/'images').mkdir(exist_ok=True)
    tr=[a.root/'v11_evaluation/decision_v12/grounded_supervision/seven_family_v12/train_pairs.jsonl',
        a.root/'v11_evaluation/decision_v12/training_preparation/train_instances.jsonl']
    te=[a.root/'v11_evaluation/test_eval_instances_v11.jsonl',
        a.root/'six_family_v12_work/overnight_recovery_eval/frozen_test_instances.jsonl',
        a.root/'v11_evaluation/decision_v12/repaired/v12_candidate_test_instances.jsonl']
    # Required known training and test manifests must exist; repaired test optional.
    for path in tr+te[:2]+a.exclude_scenes_from:
        if not path.is_file(): raise FileNotFoundError(path)
    te=[x for x in te if x.is_file()]
    train=set().union(*(read_scenes(x) for x in tr))
    heldout=set().union(*(read_scenes(x) for x in te))
    extra=set().union(*(read_scenes(x) for x in a.exclude_scenes_from)) if a.exclude_scenes_from else set()
    allowed=((heldout-train) if a.split=='test' else (train-heldout))-extra
    print('TRAIN',len(train),'HELDOUT',len(heldout),'OVERLAP',len(train&heldout),'ELIGIBLE',len(allowed),flush=True)
    if not allowed: raise RuntimeError('No eligible scenes')
    n=NuScenes(version='v1.0-trainval',dataroot=str(a.nuscenes),verbose=False)
    eligible={s['token'] for s in n.scene if s['token'] in allowed and 'night' not in s.get('description','').lower()}
    samples=[s for s in n.sample if s['scene_token'] in eligible]
    rng.shuffle(samples)
    @lru_cache(maxsize=1024)
    def objects(st,cam):
        s=n.get('sample',st); sd=n.get('sample_data',s['data'][cam]); w,h=sd['width'],sd['height']
        _,boxes,K=n.get_sample_data(sd['token'],box_vis_level=BoxVisibility.NONE)
        allobs=[]
        for box in boxes:
            ann=n.get('sample_annotation',box.token)
            xyz=box.corners()
            if np.min(xyz[2])<=1: continue
            xy=view_points(xyz,K,normalize=True)[:2]
            b=[float(xy[0].min()),float(xy[1].min()),float(xy[0].max()),float(xy[1].max())]
            if not all(math.isfinite(v) for v in b) or not intersection(b,(0,0,w,h)): continue
            x,y,X,Y=b
            allobs.append(dict(instance=ann['instance_token'],annotation=ann['token'],category=ann['category_name'],bbox=b,
                area=area(b)/(w*h),border=min(x/w,y/h,(w-X)/w,(h-Y)/h),visibility=ann.get('visibility_token'),
                filename=sd['filename'],camera=cam,sample_token=st,timestamp=sd['timestamp'],width=w,height=h,depth=float(np.median(xyz[2]))))
        good=[]
        for x in allobs:
            if not x['category'].startswith('vehicle.'): continue
            b=x['bbox']; bw=b[2]-b[0]; bh=b[3]-b[1]
            if x['border']<a.min_border or x['area']<a.min_area or min(bw,bh)<a.min_side or x['visibility']!='4': continue
            overlap=max((intersection(b,y['bbox'])/area(b) for y in allobs if y['instance']!=x['instance'] and y['depth']<=x['depth']+1),default=0)
            if overlap>a.max_overlap: continue
            good.append(dict(x, projected_occlusion_proxy=overlap))
        return tuple(sorted(good,key=lambda x:-x['area'])),tuple(allobs)
    def frame(s,cam):
        sd=n.get('sample_data',s['data'][cam])
        return {k:sd[k] for k in ('filename','timestamp','width','height')}|{'camera':cam,'sample_token':s['token']}
    @lru_cache(maxsize=4096)
    def photo(st,cam,inst):
        good,_=objects(st,cam)
        obj=next((x for x in good if x['instance']==inst),None)
        return obj is not None and source_quality(a.nuscenes,obj)
    @lru_cache(maxsize=4096)
    def mask(st,cam,inst):
        good,allobs=objects(st,cam)
        obj=next((x for x in good if x['instance']==inst),None)
        return control_mask(obj,allobs) if obj else None
    def add_candidates(pool,s,family,st0,cam0,st1,cam1,mid):
        aa,all_a=objects(st0,cam0); bb,all_b=objects(st1,cam1)
        if not aa or not bb:return
        sig=(cam0,)+tuple(f['camera'] for f in mid)+(cam1,)
        # If A is also visible elsewhere in B, or vice versa, masking B may
        # still establish DIFFERENT. Reject these easy negative leaks.
        va={x['instance'] for x in all_a if visible_in_image(x)}
        vb={x['instance'] for x in all_b if visible_in_image(x)}
        candidates=defaultdict(list)
        for x in aa:
            for y in bb:
                if x['category']!=y['category']:continue
                same=x['instance']==y['instance']
                delta=abs(x['timestamp']-y['timestamp'])
                if family==CROSS and delta>120000:continue
                if not same and (x['instance'] in vb or y['instance'] in va):continue
                if family==TEMP and same:
                    if not any(any(z['instance']==x['instance'] for z in objects(f['sample_token'],f['camera'])[0]) for f in mid):continue
                label='SAME' if same else 'DIFFERENT'
                # Store a small, diverse pool across actor sizes and scene/camera signature.
                bins=(int(math.floor(math.log2(x['area']/.006))),int(math.floor(math.log2(y['area']/.006))))
                quality=min(x['area'],y['area'])*(1-max(x['projected_occlusion_proxy'],y['projected_occlusion_proxy']))
                candidates[(label,x['category'],bins)].append((quality,x,y,delta))
        for (label,cat,bins),cs in candidates.items():
            slot=(s['scene_token'],sig,label,cat,bins)
            previous=pool.get(slot)
            for quality,x,y,delta in sorted(cs,key=lambda c:-c[0])[:3]:
                if previous and previous['quality']>=quality:break
                key='|'.join((st0,cam0,st1,cam1,x['instance'],y['instance']))
                pool[slot]=dict(key=key,family=family,scene_token=s['scene_token'],actor_a=x,actor_b=y,middle=mid,answer=label,
                                category=cat,signature=sig,elapsed_us=delta,quality=quality)
                break
    def check_candidate(item):
        if 'control_mask' in item:
            return True
        x,y=item['actor_a'],item['actor_b']
        if not photo(x['sample_token'],x['camera'],x['instance']) or not photo(y['sample_token'],y['camera'],y['instance']):
            return False
        c=mask(y['sample_token'],y['camera'],y['instance'])
        if c is None:
            return False
        item['control_mask']=c
        return True
    rows=[]; reviews=[]; matched_meta=[]; counts={}; scan_meta={}
    for family in (CROSS,TEMP):
        pool={}; matched=[]; scanned=0
        for s in samples[:a.max_samples]:
            scanned+=1
            if family==CROSS:
                for ca in CAMS:
                    for cb in CAMS:
                        if (ca,cb) in ADJACENT:add_candidates(pool,s,family,s['token'],ca,s['token'],cb,[])
            else:
                seq=[s]
                for _ in range(4):
                    if not seq[-1]['next']:break
                    seq.append(n.get('sample',seq[-1]['next']))
                if len(seq)==5 and all(t['scene_token']==s['scene_token'] for t in seq):
                    for cam in CAMS:
                        mid=[frame(t,cam) for t in seq[1:-1]]
                        add_candidates(pool,s,family,s['token'],cam,seq[-1]['token'],cam,mid)
            if scanned%50==0:
                matched=select_matched(list(pool.values()),a.per_family,a.max_size_ratio,check_candidate)
                labels=Counter(x['answer'] for x in pool.values())
                print(f'{family} scanned={scanned} pool={dict(labels)} matched_questions={len(matched)*2}/{a.per_family}',flush=True)
                if len(matched)*2>=a.per_family:break
        matched=select_matched(list(pool.values()),a.per_family,a.max_size_ratio,check_candidate)
        scan_meta[family]={'scanned':scanned,'candidate_pool':dict(Counter(x['answer'] for x in pool.values())),
                           'matched_questions':len(matched)*2,'requested':a.per_family}
        for i,(same,diff) in enumerate(matched,1):
            group=f'{family}_match_{i:03d}'
            matched_meta.append({'matched_group':group,'family':family,'same_key':same['key'],'different_key':diff['key'],
                'camera_signature':list(same['signature']),'category':same['category'],
                'actor_a_area_ratio':max(same['actor_a']['area'],diff['actor_a']['area'])/min(same['actor_a']['area'],diff['actor_a']['area']),
                'actor_b_area_ratio':max(same['actor_b']['area'],diff['actor_b']['area'])/min(same['actor_b']['area'],diff['actor_b']['area'])})
            for item in (same,diff):
                qid=f'identity_v2_{a.split}_{family}_{len(reviews)+1:04d}'
                first,last=item['actor_a'],item['actor_b']; seq=[first]+item['middle']+[last]
                target_mask=padded_box(last); cm=item['control_mask']
                # Strong/control/weak use identical source observations. Cache unchanged rendered frames.
                baseframes=[]
                for j,f in enumerate(seq):
                    name=f'images/{qid}_strong_{j+1}.jpg'; dest=out/name
                    if j==0:render_marked(a.nuscenes,first,'A',dest)
                    elif j==len(seq)-1:render_marked(a.nuscenes,last,'B',dest)
                    else:render_context(a.nuscenes,f,dest)
                    baseframes.append(dict(filename=name,source_filename=f['filename'],camera=f['camera'],sample_token=f['sample_token'],timestamp=f['timestamp'],width=1000,height=850))
                for condition in CONDITIONS:
                    fs=[dict(f) for f in baseframes]
                    if condition!='strong':
                        name=f'images/{qid}_{condition}_{len(seq)}.jpg'
                        render_marked(a.nuscenes,last,'B',out/name,cm if condition=='control' else target_mask)
                        fs[-1]['filename']=name
                    rows.append(dict(eval_instance_id=qid+'::'+condition,question_id=qid,question_family=family,
                        scene_token=item['scene_token'],split=a.split,condition=condition,question=QUESTION,frames=fs,
                        candidate_answer='ABSTAIN' if condition=='weak' else item['answer'],world_answer=item['answer'],
                        review_status='UNVERIFIED',actor_a=first,actor_b=last,matched_group=group,
                        intervention={'strong':'none','control':'irrelevant_region_mask','weak':'endpoint_target_mask'}[condition],
                        target_mask_xyxy=list(target_mask),control_mask_xyxy=list(cm)))
                reviews.append(dict(question_id=qid,family=family,scene_token=item['scene_token'],candidate_strong_answer=item['answer'],matched_group=group,
                                    referents_correct='',strong_visible='',strong_judgment='',control_judgment='',weak_judgment='',control_irrelevant='',approved='',notes=''))
        counts[family]=len(matched)*2
        print('FAMILY FINISHED',family,counts[family],flush=True)
        objects.cache_clear(); photo.cache_clear(); mask.cache_clear()
    # Integrity checks run before writing candidates. No automatic gold labels.
    groups=defaultdict(list)
    for r in rows:groups[r['question_id']].append(r)
    for q,rr in groups.items():
        assert len(rr)==3 and {x['condition'] for x in rr}==set(CONDITIONS)
        x=rr[0]; assert x['scene_token'] in allowed
        assert (x['actor_a']['instance']==x['actor_b']['instance'])==(x['world_answer']=='SAME')
        sig=lambda r:[(f['source_filename'],f['camera'],f['timestamp']) for f in r['frames']]
        assert all(sig(z)==sig(x) for z in rr)
        t,c=x['target_mask_xyxy'],x['control_mask_xyxy'];assert t[2]-t[0]==c[2]-c[0] and t[3]-t[1]==c[3]-c[1] and intersection(t,c)==0
        assert all((out/f['filename']).is_file() for r in rr for f in r['frames'])
    assert len({r['eval_instance_id'] for r in rows})==len(rows)
    write_jsonl(out/'candidates_NOT_GOLD.jsonl',rows)
    write_jsonl(out/'matched_groups.jsonl',matched_meta)
    make_review(out,rows,reviews)
    manifest=dict(protocol='identity_diagnostic_v2',status='UNVERIFIED_CANDIDATES',split=a.split,seed=a.seed,counts=counts,
                  scan=scan_meta,scenes=len({r['scene_token'] for r in rows}),conditions=list(CONDITIONS),
                  overlap_train=len({r['scene_token'] for r in rows}&train),overlap_test=len({r['scene_token'] for r in rows}&heldout),
                  training_scene_sources=[str(x) for x in tr],heldout_scene_sources=[str(x) for x in te],
                  thresholds={k:getattr(a,k) for k in ('min_area','min_side','min_border','max_overlap','max_size_ratio')},
                  candidate_manifest_sha256=hashlib.sha256((out/'candidates_NOT_GOLD.jsonl').read_bytes()).hexdigest(),
                  limits=['Projected visibility and occlusion are proxies only.','Control mask may obscure useful context; verify visually.','Target masking may leave spatial continuity evidence; verify weak judgment.','Explicit markers/crops change the task; do not compare grounding with unassisted localization.','Cross-View searches adjacent cameras only.','The scan and matching are heuristic; fewer candidates may be returned.'])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'README.txt').write_text('Candidate-only identity diagnostic. Original/control/weak share source frames and camera/timestamp metadata. Review actual referents, visibility, all three judgments, and control relevance. No gold is assigned by this script. For approved examples, use candidate answers only when independent visual judgments agree with SAME/DIFFERENT in strong/control and ABSTAIN in weak. Keep raw NuScenes images subject to the original license.\n')
    print('COUNTS',counts,'INSTANCES',len(rows),'SCENES',manifest['scenes'],flush=True)
    print('ZIP',shutil.make_archive(str(out),'zip',out),flush=True)


if __name__=='__main__':main()
