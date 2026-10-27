import json,hashlib,math
from pathlib import Path
import numpy as np
P=Path('runs');G=P/'option_semantics_20261019_ep2_sd2_20261020/gloss';R=P/'source_routing_20261020_ep2_sd2_20261020'
def load(p):return [json.loads(s) for s in p.open()]
paths={'gloss_'+m:G/'arms'/m/'test_predictions.jsonl' for m in ['clean','gloss_contrast','gloss_transfer']}
paths.update({'routing_'+m:R/'arms'/m/'test_predictions.jsonl' for m in ['clean','medical_augmentation']})
preds={m:{v['case_id']:v for v in load(p)} for m,p in paths.items()}
def matched(a,b,kind,rotation=None,aggregate=None):
 aa={cid:v for cid,v in preds[a].items() if v['kind']==kind and (rotation is None or v.get('option_rotation')==rotation)}
 bb={cid:v for cid,v in preds[b].items() if v['kind']==kind and (rotation is None or v.get('option_rotation')==rotation)}
 assert aa.keys()==bb.keys()
 qa={};qb={}
 for cid in sorted(aa):
  x,y=aa[cid],bb[cid];assert x['gold']==y['gold'] and x['input_sha256']==y['input_sha256']
  assert x['correct']==(x['predicted']==x['gold']) and y['correct']==(y['predicted']==y['gold'])
  q=x['question_id'];qa.setdefault(q,[]).append(int(x['correct']));qb.setdefault(q,[]).append(int(y['correct']))
 ids=sorted(qa)
 expected=4 if aggregate=='all4' else 2 if aggregate=='mean' else 1
 assert all(len(qa[q])==expected for q in ids)
 op=(lambda v: int(all(v))) if aggregate=='all4' else lambda v:float(np.mean(v))
 return ids,np.array([op(qa[q]) for q in ids]),np.array([op(qb[q]) for q in ids])
def calc(label,ids,a,b,seed,binary=True):
 delta=b-a;n=len(a);rng=np.random.default_rng(seed);means=[]
 for start in range(0,10000,200):
  idx=rng.integers(0,n,size=(min(200,10000-start),n));means.extend(delta[idx].mean(axis=1))
 ci=np.percentile(means,[2.5,97.5])*100
 d={'comparison':label,'n_source_questions':n,'baseline_score':float(a.mean()),'new_score':float(b.mean()),'difference_percentage_points':float(100*delta.mean()),'paired_bootstrap_95_percentile_ci_pp':[float(x) for x in ci],'resamples':10000,'seed':seed,'sampling_unit':'original question; both rotations or all four perturbations stay together','score_vectors':{'question_ids':ids,'baseline':a.tolist(),'new':b.tolist()}}
 if binary:
  bc=int(np.sum((a==0)&(b==1)));cb=int(np.sum((a==1)&(b==0)));disc=bc+cb
  pv=min(1.0,2*sum(math.comb(disc,k) for k in range(min(bc,cb)+1))/(2**disc)) if disc else 1.0
  d.update({'baseline_correct':int(a.sum()),'new_correct':int(b.sum()),'wrong_to_correct':bc,'correct_to_wrong':cb,'both_correct':int(np.sum((a==1)&(b==1))),'both_wrong':int(np.sum((a==0)&(b==0))),'mcnemar_exact_two_sided_p':pv,'mcnemar_discordant_questions':disc})
 return d
specs=[('gloss_contrast -> gloss_transfer / plain original','gloss_gloss_contrast','gloss_gloss_transfer','clean',0,None,True),('gloss_contrast -> gloss_transfer / mean of plain original and rotation','gloss_gloss_contrast','gloss_gloss_transfer','clean',None,'mean',False),('gloss_clean -> gloss_transfer / plain original','gloss_clean','gloss_gloss_transfer','clean',0,None,True),('routing_clean -> medical_augmentation / plain','routing_clean','routing_medical_augmentation','clean',None,None,True),('routing_clean -> medical_augmentation / all four fiction correct','routing_clean','routing_medical_augmentation','synthetic_fiction',None,'all4',True)]
res={}
for i,(label,a,b,kind,rot,agg,binary) in enumerate(specs):
 ids,x,y=matched(a,b,kind,rot,agg);res[label]=calc(label,ids,x,y,20261023+i,binary)
print(json.dumps({'scope':'Exploratory question-sampling uncertainty conditional on these trained checkpoints. Does not include training-seed variability; p values are not multiplicity adjusted.','source_prediction_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()},'comparisons':res},indent=2))
