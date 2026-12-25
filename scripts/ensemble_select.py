"""Per-clip selection between run16_real and CWformer from text agreement (e04 as a third witness): logistic
selector and weighted MBR, calibrated on half of the test clips, reported on the other half."""
import sys, json, zlib, collections, itertools, numpy as np
sys.path.insert(0,'scripts'); sys.path.insert(0,'.')
from eval_offair import norm
from subnoise.eval.score import lev
SRC={"pad0":("run16_test_pad0","test_cut_ext2","test_cut"),"pad1":("run16_test_pad1","test_pad1_ext2","test_pad1")}
for pad,files in SRC.items():
    hyp=collections.defaultdict(dict); refs={}
    for f,m in zip(files,("R","C","E")):
        for l in open(f"runs/offair/{f}/predictions.jsonl"):
            r=json.loads(l)
            mm={"R":"run16_real","C":"cwformer","E":"e04"}[m]
            if mm in r["hyp"]: hyp[r["clip_id"]][m]=norm(r["hyp"][mm]); refs[r["clip_id"]]=norm(r["ref"])
    ids=[i for i in hyp if len(hyp[i])==3]
    def feats(i):
        h=hyp[i]; R,C,E=h["R"],h["C"],h["E"]
        dRC,dRE,dCE=lev(R,C),lev(R,E),lev(C,E); L=max(1,len(R),len(C))
        return np.array([dRE/L, dCE/L, dRC/L, (len(R)-len(C))/L, len(R)/max(1,len(E)), len(C)/max(1,len(E)), 1.0]), (dRC,dRE,dCE)
    X=[];y=[];err={}
    for i in ids:
        f,_=feats(i); eR,eC=lev(refs[i],hyp[i]["R"]),lev(refs[i],hyp[i]["C"]); err[i]=(eR,eC)
        X.append(f); y.append(1.0 if eC<eR else 0.0 if eR<eC else 0.5)
    X=np.array(X); y=np.array(y); cal=np.array([zlib.crc32(i.encode())%2==0 for i in ids])
    # logistic regression by gradient descent on the calibration half (soft targets)
    w=np.zeros(X.shape[1])
    for _ in range(3000):
        p=1/(1+np.exp(-X[cal]@w)); w-=0.5*X[cal].T@(p-y[cal])/cal.sum()
    rep=[i for i,c in zip(ids,cal) if not c]; n=sum(len(refs[i]) for i in rep)
    p=1/(1+np.exp(-X[~cal]@w))
    sel=sum(err[i][1] if pi>0.5 else err[i][0] for i,pi in zip(rep,p))
    # weighted MBR: pick argmin over {R,C} of weighted distance to the other two
    best=None
    for wr,wc,we in itertools.product((0.5,1,1.5,2),(0.5,1,1.5,2),(0.5,1,2)):
        def pick(i):
            _,(dRC,dRE,dCE)=feats(i)
            return "C" if wc*0+ (wr*dRC+we*dCE) < (wc*dRC+we*dRE) else "R"
        e=sum(err[i][1] if pick(i)=="C" else err[i][0] for i,c in zip(ids,cal) if c)
        if best is None or e<best[0]: best=(e,(wr,wc,we),pick)
    mbr=sum(err[i][1] if best[2](i)=="C" else err[i][0] for i in rep)
    print(pad, f"report half: run16_real {100*sum(err[i][0] for i in rep)/n:.2f}%  cwformer {100*sum(err[i][1] for i in rep)/n:.2f}%  "
          f"logistic selector {100*sel/n:.2f}%  MBR {100*mbr/n:.2f}%  oracle {100*sum(min(err[i]) for i in rep)/n:.2f}%")
