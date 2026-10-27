import json,re,hashlib,sys
from pathlib import Path
mode=sys.argv[1] if len(sys.argv)>1 else 'sd1_raw'
visual=r'(?:images?|photographs?|photos?|pictures?|figures?|micrographs?|photomicrographs?|illustrations?|diagrams?|radiographs?|x[- ]?rays?|CT(?:\s+scans?)?|MRI(?:\s+scans?)?|electrocardiograms?|ECGs?|EKGs?|tracings?|graphs?)'
marker=r'(?:shown|depicted|pictured|displayed|illustrated)'
patterns={
'visual_then_display_verb':rf'\b{visual}\b[^.?!\n]{{0,120}}\b{marker}\b',
'display_or_see_then_visual':rf'\b(?:{marker}|see|refer to)\s+(?:[a-z-]+\s+){{0,5}}{visual}\b',
'visual_directly_above_below':rf'\b{visual}\s+(?:is\s+|are\s+)?(?:below|above|attached)\b',
'following_visual':rf'\bfollowing\s+(?:is\s+an?\s+|an?\s+|the\s+)?{visual}\b',
}
compiled={k:re.compile(v,re.I) for k,v in patterns.items()}
lexical=re.compile(r'\b(?:images?|photographs?|pictures?|figures?|micrographs?|photomicrographs?|illustrations?|diagrams?|tracings?)\b',re.I)
base=Path('data/medqa/sources') if mode=='sd1_raw' else Path('runs/source_routing_20261020_ep2_sd2_20261020')
out={'source_set':mode,'method':{'explicit_visual_reference_regex':patterns,'flags':'IGNORECASE; display verb within 120 same-sentence characters after a visual noun; alternatively display/see + up to five words + visual noun, direct below/above/attached, or following + visual noun; no DOTALL','supplementary_broad_visual_word_regex':lexical.pattern,'interpretation':'Heuristic flags, not confirmed missing images, clinical answerability, or medically reviewed exclusions. All rows are retained. Tables/lab values may be represented in text; contextual review remains necessary.'},'splits':{}}
for split in ['train','test']:
 p=base/(f'phrases_no_exclude_{split}.jsonl' if mode=='sd1_raw' else f'{split}.jsonl'); rows=[json.loads(s) for s in p.open()];flagged=[];broad=[]
 for source_index,row in enumerate(rows):
  text=row['question'];hits={n:m.group() for n,c in compiled.items() if (m:=c.search(text))}
  rid=row.get('id',row.get('question_id',f'medqa-usmle4:{split}:{source_index:08}'))
  if hits:flagged.append({'id':rid,'matches':hits,'question':text})
  if lexical.search(text):broad.append(rid)
 out['splits'][split]={'rows':len(rows),'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'explicit_visual_reference_rows':len(flagged),'explicit_visual_reference_fraction':len(flagged)/len(rows),'broad_visual_word_rows':len(broad),'broad_visual_word_ids':broad,'explicit_flagged_rows':flagged}
print(json.dumps(out,ensure_ascii=False,indent=2))
