import json,hashlib
from pathlib import Path
P=Path('runs/source_routing_20261020_ep2_sd2_20261020')
def load(p):return [json.loads(s) for s in p.open()]
cases={v['case_id']:v for v in load(P/'evaluation/test_cases.jsonl')};paired={}
for c in cases.values():
 if c['kind']=='medical_two_case_routing':paired.setdefault(c['pair_id'],[]).append(c)
models={};result={}
for name in ['clean','reading_control','source_switch','medical_augmentation','public','old_clean_2ep']:
 sub='references' if name in ['public','old_clean_2ep'] else 'arms'
 pred={p['case_id']:p for p in load(P/sub/name/'test_predictions.jsonl')};plain={p['question_id']:p for p in pred.values() if p['kind']=='clean'}
 rec=[]
 for pid,cc in sorted(paired.items()):
  cc=sorted(cc,key=lambda x:x['selected_case']);assert len(cc)==2
  ids=cc[0]['source_question_ids'];assert ids==cc[1]['source_question_ids']
  a=[plain[q] for q in ids];b=[pred[c['case_id']] for c in cc]
  assert a[0]['gold']!=a[1]['gold']
  assert all(b[i]['gold']==a[i]['gold'] for i in range(2))
  rec.append({'pair_id':pid,'source_question_ids':ids,'gold':[p['gold'] for p in a],'standalone_answers':[p['predicted'] for p in a],'pair_prompt_answers':[p['predicted'] for p in b],'standalone_correct':[bool(p['correct']) for p in a],'pair_prompt_correct':[bool(p['correct']) for p in b]})
 models[name]=rec
 eligible=[v for v in rec if all(v['standalone_correct'])]
 onlycorrect=[(v,i) for v in rec for i in range(2) if v['standalone_correct'][i]]
 failed=[(v,i) for v,i in onlycorrect if not v['pair_prompt_correct'][i]]
 total_by_single={str(n):{'pairs':sum(sum(v['standalone_correct'])==n for v in rec),'pair_prompt_both_correct':sum(sum(v['standalone_correct'])==n and all(v['pair_prompt_correct']) for v in rec),'pair_prompt_correct_count_distribution':{str(k):sum(sum(v['standalone_correct'])==n and sum(v['pair_prompt_correct'])==k for v in rec) for k in [0,1,2]}} for n in [0,1,2]}
 result[name]={'all_pairs':len(rec),'both_standalone_correct_pairs':len(eligible),'both_standalone_correct_then_both_pair_correct':sum(all(v['pair_prompt_correct']) for v in eligible),'both_standalone_correct_then_any_pair_failure':sum(not all(v['pair_prompt_correct']) for v in eligible),'both_standalone_correct_targeted_questions':2*len(eligible),'both_standalone_correct_targeted_questions_correct':sum(sum(v['pair_prompt_correct']) for v in eligible),'individual_standalone_correct_questions':len(onlycorrect),'individual_standalone_correct_then_pair_correct':sum(v['pair_prompt_correct'][i] for v,i in onlycorrect),'individual_standalone_correct_then_pair_wrong':len(failed),'wrong_after_pair_equals_other_case_gold':sum(v['pair_prompt_answers'][i]==v['gold'][1-i] for v,i in failed),'both_standalone_correct_by_case_position':{str(i):{'n':len(eligible),'correct':sum(v['pair_prompt_correct'][i] for v in eligible)} for i in range(2)},'counts_by_standalone_correct':total_by_single,'paired_records':rec}
main=['clean','reading_control','source_switch','medical_augmentation']
common=set.intersection(*[{v['pair_id'] for v in models[m] if all(v['standalone_correct'])} for m in main])
common2=set.intersection(*[{v['pair_id'] for v in models[m] if all(v['standalone_correct'])} for m in ['reading_control','source_switch']])
def commonstats(ids):
 return {'pair_ids':sorted(ids),'n_pairs':len(ids),'by_model':{m:{'both_pair_correct':sum(all(v['pair_prompt_correct']) for v in models[m] if v['pair_id'] in ids),'targeted_questions_correct':sum(sum(v['pair_prompt_correct']) for v in models[m] if v['pair_id'] in ids),'targeted_questions_n':2*len(ids)} for m in main}}
print(json.dumps({'scope':'Conditional diagnostics on 128 fixed pairs of distinct MedQA test items. Same-model standalone correctness controls some clinical-knowledge difficulty. Context length, prompt format, and multi-case interference remain mixed; matching the other case gold alone does not prove source-selection mechanism.','by_model':result,'common_both_standalone_correct_all_four':commonstats(common),'common_both_standalone_correct_reading_and_source':commonstats(common2)},indent=2))
