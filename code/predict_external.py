"""Reproduce the external-knowledge-enhanced candidate from supplied artifacts (D-only)."""
from __future__ import annotations
import sys, json, hashlib, argparse
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(HERE))
from dataset import load_official
from predict_final import write_submission

def rowz(a): return (a-a.mean(1,keepdims=True))/(a.std(1,keepdims=True)+1e-9)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--out',type=Path,default=None); args=ap.parse_args(); root=args.root.resolve()
    X,Y,XT,herbs,syms,test_ids=load_official(root/'data'); P=np.load(root/'artifacts'/'base_neural_probability.npy').astype(np.float64); z=np.load(root/'external'/'bencaodian'/'knowledge_scores.npz'); count=XT.sum(1,keepdims=True).astype(np.float32)
    score=rowz(np.log(np.maximum(P,1e-300))); weights={'E_max':0.03,'E_ind':0.07,'E_exact':0.003}
    for nm,b in weights.items():
        E=z[nm].astype(np.float32); E=(E-E.mean(1,keepdims=True))/(E.std(1,keepdims=True)+1e-8); S=(XT@E)/count; score=score+b*rowz(S)
    top=np.argsort(-score,axis=1,kind='stable')[:,:5]; out=args.out or root/'artifacts'/'reproduced_submission.csv'; write_submission(out,test_ids,top); h=hashlib.sha256(out.read_bytes()).hexdigest(); print('REPRODUCED',out,'SHA256',h,'rows',len(test_ids));
    expected=(root/'artifacts'/'submission.sha256').read_text(encoding='ascii').strip(); assert h==expected,(h,expected); print('HASH_MATCH_EXPECTED',expected)
if __name__=='__main__': main()
