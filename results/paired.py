import pandas as pd,numpy as np
from scipy.stats import binomtest
from pathlib import Path
p=Path(__file__).parent
q=pd.read_csv(p/'per_question.csv'); names={m:('Gemma full' if 'gemma_identity_lora' in m else 'Gemma strong/control' if 'gemma_identity_' in m else 'Qwen full' if 'qwen_identity_full' in m else 'Qwen strong/control' if 'qwen_identity_strong' in m else m.title()+' zero-shot') for m in q.model.unique()}; q.model=q.model.map(names); rng=np.random.default_rng(2026); out=[]
for model in ['Gemma','Qwen']:
 for base in ['zero-shot','strong/control']:
  a=q[q.model==model+' full'].set_index('qid'); b=q[q.model==model+' '+base].set_index('qid').loc[a.index]; assert (a.scene==b.scene).all(); cols=['strong','control','weak','joint']; delta=a[cols]-b[cols]; delta['scene']=a.scene; s=delta.groupby('scene')[cols].sum(); n=delta.groupby('scene').size().to_numpy(); idx=rng.integers(0,len(n),(10000,len(n))); boot=s.to_numpy()[idx].sum(1)/n[idx].sum(1)[:,None]
  for j,c in enumerate(cols):
   gain=int((delta[c]==1).sum()); loss=int((delta[c]==-1).sum());out.append(dict(model=model,comparison='full vs '+base,metric=c,delta_pp=delta[c].mean()*100,lo_pp=np.quantile(boot[:,j],.025)*100,hi_pp=np.quantile(boot[:,j],.975)*100,gain=gain,loss=loss,p=binomtest(gain,gain+loss,.5).pvalue if gain+loss else 1))
t=pd.DataFrame(out); t['holm_p_16']=np.nan; ix=t.p.sort_values().index;t.loc[ix,'holm_p_16']=np.minimum(1,np.maximum.accumulate(t.loc[ix,'p'].to_numpy()*np.arange(len(t),0,-1)));t.to_csv(p/'paired_supervision.csv',index=False);print(t.round(4).to_string(index=False))
