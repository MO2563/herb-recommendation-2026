"""Build an independent herb-indication knowledge prior from Bencaodian CC BY-SA data.

External data are herb monographs (efficacies / traditional indications), not
prescriptions or competition labels.  The generic BGE model is used only to map
Chinese medical phrases to a common semantic space.
"""
from __future__ import annotations
import json, csv, time, os
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
ROOT=Path(__file__).resolve().parents[1]; EXT=ROOT/'external'; OUT=EXT/'bencaodian'
model_dir=Path(os.environ.get('BGE_MODEL_DIR', str(EXT/'models'/'bge-small-zh-v1.5'))); device='cuda' if torch.cuda.is_available() else 'cpu'
tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True); model=AutoModel.from_pretrained(model_dir,local_files_only=True).to(device).eval(); torch.set_num_threads(4)
@torch.inference_mode()
def encode(texts, batch=96, maxlen=256, query=False):
    out=[]
    for st in range(0,len(texts),batch):
        ts=[('为这个句子生成表示以用于检索相关文章：'+t) if query else t for t in texts[st:st+batch]]
        b=tok(ts,padding=True,truncation=True,max_length=maxlen,return_tensors='pt').to(device)
        h=model(**b).last_hidden_state[:,0]; h=torch.nn.functional.normalize(h.float(),dim=-1); out.append(h.cpu().numpy())
    return np.concatenate(out,axis=0).astype(np.float32)
items=list(csv.DictReader(open(ROOT/'data'/'items.csv',encoding='utf-8-sig'))); names=[r['herb_name'] for r in items]; herbs=json.load(open(OUT/'herbs.json',encoding='utf-8')); bm={a['name_zh']:a for a in herbs}; symptoms=[r['symptom_name'] for r in csv.DictReader(open(ROOT/'data'/'symptoms.csv',encoding='utf-8-sig'))]
texts=[]; owner=[]; kind=[]
for hi,n in enumerate(names):
    a=bm.get(n)
    if not a: continue
    for x in a.get('actions',[]):
        t=str(x.get('zh','')).strip()
        if t: texts.append(t);owner.append(hi);kind.append('action')
    for x in a.get('indications',[]):
        t=str(x.get('zh','')).strip()
        if t: texts.append(t);owner.append(hi);kind.append('indication')
    for x in a.get('classical_references',[]):
        t=str(x.get('passage','')).strip()
        if t: texts.append(t);owner.append(hi);kind.append('classical')
    t=str(a.get('description_zh','')).strip()
    if t: texts.append(t);owner.append(hi);kind.append('description')
    for x in a.get('pharmacology',{}).get('modern_clinical_uses',[]):
        t=str(x.get('indication_zh','')).strip()
        if t: texts.append(t);owner.append(hi);kind.append('modern')
    for x in a.get('processing_methods',[]):
        t=str(x.get('effect','')).strip()
        if t: texts.append(t);owner.append(hi);kind.append('processing')
print('encoding queries',len(symptoms),'documents',len(texts),flush=True); t0=time.time(); Q=encode(symptoms,query=True,maxlen=64); D=encode(texts,maxlen=256); print('encoded',Q.shape,D.shape,'sec',time.time()-t0,flush=True); sim=Q@D.T
nS=len(symptoms);nI=len(names); E_max=np.zeros((nS,nI),np.float32); E_mean=np.zeros((nS,nI),np.float32); E_exact=np.zeros((nS,nI),np.float32); E_ind=np.zeros((nS,nI),np.float32)
owner=np.array(owner); types=np.array(kind)
for hi in range(nI):
    m=owner==hi
    if m.any():
        E_max[:,hi]=sim[:,m].max(1); E_mean[:,hi]=sim[:,m].mean(1)
        mm=m&(types=='indication')
        if mm.any(): E_ind[:,hi]=sim[:,mm].max(1)
    a=bm.get(names[hi]);
    if a:
        doc=' '.join([str(x.get('zh','')) for x in a.get('actions',[])]+[str(x.get('zh','')) for x in a.get('indications',[])]+[str(x.get('description_zh',''))]+[str(x.get('passage','')) for x in a.get('classical_references',[])])
        for si,s in enumerate(symptoms):
            if len(s)>=2 and s in doc: E_exact[si,hi]=1.0
# map external names to official rows metadata
np.savez_compressed(OUT/'knowledge_scores.npz',E_max=E_max,E_mean=E_mean,E_exact=E_exact,E_ind=E_ind,query= np.array(symptoms,dtype=str)); print('saved scores',E_max.min(),E_max.max(),'rows any',int((E_max.max(1)>0).sum()),'herbs any',int((E_max.max(0)>0).sum()),'exact pairs',int((E_exact>0).sum())); 
# external textual provenance snapshot
prov={'source':'Bencaodian open seed data','url':'https://bencaodian.org/zh/about/data/','download':['https://bencaodian.org/data/v1/herbs.json','https://bencaodian.org/data/v1/formulas.json'],'license':'CC BY-SA 4.0 (as stated by Bencaodian open data page)','herbs_total':len(herbs),'matched_official_herbs':int(sum(n in bm for n in names)),'text_fields':['actions.zh','indications.zh','classical_references.passage','description_zh','pharmacology.modern_clinical_uses.indication_zh','processing_methods.effect'],'no_prescription_records_used_for_features':True}
(OUT/'provenance.json').write_text(json.dumps(prov,ensure_ascii=False,indent=2),encoding='utf-8')
