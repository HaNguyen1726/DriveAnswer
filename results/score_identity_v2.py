import zipfile,json,re,hashlib,itertools
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import binomtest
import argparse
p=argparse.ArgumentParser();p.add_argument('--test',default='identity_diagnostic_v2_test.zip');p.add_argument('--results',default='identity_diagnostic_v2_results.zip');p.add_argument('--out',default='identity_analysis');a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
def rows(z,n): return [json.loads(x) for x in z.read(n).splitlines() if x.strip()]
z=zipfile.ZipFile(a.test); gold=rows(z,next(n for n in z.namelist() if n.endswith('candidates_NOT_GOLD.jsonl')));g={r['eval_instance_id']:r for r in gold};assert len(g)==len(gold)==120
sha=hashlib.sha256(Path(a.test).read_bytes()).hexdigest(); data=[]; reported_hashes=set()
manifest=json.loads(z.read(next(n for n in z.namelist() if n.endswith('manifest.json')))); assert hashlib.sha256(z.read(next(n for n in z.namelist() if n.endswith('candidates_NOT_GOLD.jsonl')))).hexdigest()==manifest['candidate_manifest_sha256']
with zipfile.ZipFile(a.results) as z:
 for n in z.namelist():
  if not n.endswith('_predictions.jsonl'):continue
  rr=rows(z,n);assert len(rr)==120 and {r['eval_instance_id'] for r in rr}==set(g)
  for r in rr:
   t=g[r['eval_instance_id']]; assert all(r[k]==t[k] for k in ['question_id','question_family','condition','scene_token']); reported_hashes.add(r['archive_sha256'])
   raw=r['raw_output'] or ''; m=re.search(r'^\s*(?:\*\*)?Answer\s*[:：]\s*(?:\*\*)?\s*(SAME|DIFFERENT|ABSTAIN)\b',raw,re.I|re.M); pred=m.group(1).upper() if m and not r['error'] else 'UNPARSED'
   data.append(dict(model=r['model'],qid=t['question_id'],family=t['question_family'].replace('QF_','').replace('_RECOVERY',''),scene=t['scene_token'],condition=t['condition'],gold=t['candidate_answer'],world=t['world_answer'],pred=pred,correct=int(pred==t['candidate_answer']),error=r['error'],raw=raw))
assert len(reported_hashes)==1
print("Archive hash match:",sha in reported_hashes)
(out/"provenance.json").write_text(json.dumps(dict(uploaded_archive_sha256=sha,inference_archive_sha256=next(iter(reported_hashes)),archive_hash_match=sha in reported_hashes,candidate_manifest_hash_verified=True,review_status="UNVERIFIED_CANDIDATES"),indent=2))
d=pd.DataFrame(data);d.to_csv(out/'per_instance.csv',index=False); print('coverage',d.groupby('model').size().to_dict(),'unparsed',d[d.pred=='UNPARSED'][['model','raw']].to_dict('records'),'errors',d.error.notna().sum())
q=d.pivot(index=['model','qid','family','scene','world'],columns='condition',values='correct').reset_index(); q['joint']=q[['strong','control','weak']].prod(axis=1)
pred=d.pivot(index=['model','qid'],columns='condition',values='pred');q=q.merge((pred.strong==pred.control).rename('consistency').reset_index(),on=['model','qid']);q.to_csv(out/'per_question.csv',index=False)
rng=np.random.default_rng(42); summary=[]
for model,dd in q.groupby('model'):
 for fam in ['ALL','CROSS_VIEW','TEMPORAL']:
  x=dd if fam=='ALL' else dd[dd.family==fam]; cols=['strong','control','weak','joint','consistency']; s=x.groupby('scene')[cols].sum(); counts=x.groupby('scene').size().to_numpy(); idx=rng.integers(0,len(s),(10000,len(s))); b=s.to_numpy()[idx].sum(axis=1)/counts[idx].sum(axis=1)[:,None]; rec={'model':model,'family':fam,'n':len(x),'scenes':len(s)}
  for i,c in enumerate(cols):rec.update({c:int(x[c].sum()),c+'_lo':np.quantile(b[:,i],.025),c+'_hi':np.quantile(b[:,i],.975)})
  summary.append(rec)
s=pd.DataFrame(summary);s.to_csv(out/'summary.csv',index=False); print(s[['model','family','n','strong','control','weak','joint','consistency','joint_lo','joint_hi']].to_string(index=False));conf=d.groupby(['model','family','condition','gold','pred']).size().rename('n').reset_index();conf.to_csv(out/'confusion.csv',index=False);print(d.groupby(['model','condition','pred']).size().unstack(fill_value=0).to_string())
wide=q.pivot(index='qid',columns='model',values='joint'); tests=[]
for m,n in itertools.combinations(wide.columns,2):
 b=int(((wide[m]==1)&(wide[n]==0)).sum());c=int(((wide[n]==1)&(wide[m]==0)).sum());tests.append(dict(model_a=m,model_b=n,a_only=b,b_only=c,p=binomtest(b,b+c,.5).pvalue if b+c else 1.))
t=pd.DataFrame(tests).sort_values('p');t['holm_p']=np.minimum(1,np.maximum.accumulate(t.p.to_numpy()*np.arange(len(t),0,-1)));t.to_csv(out/'mcnemar_joint_exploratory.csv',index=False);print(t.to_string(index=False))
