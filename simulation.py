"""Simulation of the certificate (Section 5.7 of the paper).

    python simulation.py                 full simulation, 22 scenarios x 200 runs (hours on a few cores)
    python simulation.py --runs 5 --out my_folder      quick look

Writes certificate_simulation.csv (one row per run and rule) and certificate_simulation_summary.csv.
The rules are the 90% rule of the paper and the tolerance rule at 90% and 95% confidence."""
import argparse, os, time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import binom, norm, nct

DEV=dict(ACC=61,BLCA=324,BRCA=876,CESC=243,CHOL=28,COAD=366,DLBC=38,ESCA=147,GBM=225,HNSC=415,KICH=53,KIRC=426,KIRP=229,LAML=121,LGG=413,LIHC=297,LUAD=413,LUSC=401,MESO=70,OV=341,PAAD=141,PCPG=142,PRAD=398,READ=133,SARC=207,SKCM=372,STAD=330,TGCT=120,THCA=403,THYM=96,UCEC=436,UCS=46,UVM=63)
CL=list(DEV); REAL=[(v+1)//2 for v in DEV.values()]; ix=CL.index
SET={"90%":(.9,False),"90%, tolerance":(.9,True),"95%, tolerance":(.95,True)}
@lru_cache(None)
def rule(n,s):
    c,small=SET[s]; return min(n-1,int(binom.ppf(c,n,.95))), (nct.ppf(c,n-1,norm.ppf(.95)*np.sqrt(n))/np.sqrt(n) if small and 1-.95**n<c else None)
def bh_(p,q):
    o=np.argsort(p); ok=np.where(p[o]<=q*np.arange(1,len(p)+1)/len(p))[0]; k=np.zeros(len(p),bool)
    if len(ok): k[o[:ok[-1]+1]]=True
    return k
def rep(seed,k=16,sizes=REAL,m=900,ptrue=.2,pshared=.4,rt=.6,rs=.4,nsim=1,bind=None,corr=0.,tail=False,shift=(0,.25,.5,1.)):
    """One target class, m candidates: true (share rt beyond the most similar class), shared (share rs, a null), noise (0.05).
    First half: one-vs-rest ranking. Second half: certificate. Then a new cohort with random shifts per feature and class."""
    r=np.random.default_rng(seed); G=len(sizes); nk=sizes[k]; oth=np.array([j for j in range(G) if j!=k]); a=int(round(m*ptrue)); b=int(round(m*pshared)); kind=np.repeat([2,1,0],[a,b,m-a-b]); true=kind==2
    rho=np.array([.05,rs,rt])[kind]; q=(lambda p: norm.ppf(p)); mu=(q(.95)-q(1-rho)).astype(np.float32); off=-1.5-r.uniform(0,2,(m,G)).astype(np.float32)
    for f in range(m): off[f,[bind] if bind is not None else r.choice(oth,min(nsim,G-1),replace=False)]=0
    off[:,k]=mu; bl=np.arange(m)//30
    def draw(n,j,extra=0.):
        z=r.standard_normal((m,n),dtype=np.float32)
        if corr: 
            # blocks of 30 candidates of the same kind share a factor
            z=np.sqrt(1-corr)*z+np.sqrt(corr)*r.standard_normal((bl[-1]+1,n),dtype=np.float32)[bl]
        if tail: z=np.sinh(.6*z)/.6                       # heavier tails (order of samples unchanged)
        return z+off[:,[j]]+extra
    # screening half: one-vs-rest t
    X=draw(nk,k); s0=np.zeros(m); s2=np.zeros(m); N=0
    for j in oth: A=draw(sizes[j],j); s0+=A.sum(1); s2+=(A**2).sum(1); N+=sizes[j]
    mr=s0/N; t=(X.mean(1)-mr)/np.sqrt(X.var(1)/nk+(s2/N-mr**2)/N); first=np.argsort(-t)[:8]
    X=draw(nk,k); cnt={s:np.full(m,nk) for s in SET}
    for j in oth:
        A=np.sort(draw(sizes[j],j),1); mm,sd=A.mean(1),A.std(1,ddof=1)
        for s in SET:
            i,tt=rule(sizes[j],s); h=A[:,i] if tt is None else np.maximum(A[:,i],mm+tt*sd); cnt[s]=np.minimum(cnt[s],(X>h[:,None]).sum(1))
    if tail:                                              # truth under the transformed noise
        Q=np.sinh(.6*q(.95))/.6; g=lambda d:1-norm.cdf(np.arcsinh(.6*d)/.6); tr=g(Q-mu); true=tr>.4+1e-9
    P={"first 8":first}; E={}
    for s,c in cnt.items():
        kp=np.where(bh_(binom.sf(c-1,nk,.4),.05))[0]; E[s]=kp; P[s]=kp[np.lexsort((-t[kp],-c[kp]))][:8]
    U=np.unique(np.concatenate(list(P.values()))); out=[]; Rp={}
    if len(U):
        for sh in shift:
            e=r.normal(0,sh,(len(U),G)) if sh else np.zeros((len(U),G)); Z=lambda n,j:r.standard_normal((len(U),n))+off[U][:,[j]]+e[:,[j]]
            Y=Z(100,k); pv=np.min([(Y>np.quantile(Z(100,j),.95,axis=1)[:,None]).mean(1) for j in r.choice(oth,min(12,G-1),replace=False)],0) if not tail else np.full(len(U),np.nan); Rp[sh]=dict(zip(U,pv>=.4))
    for s,p in P.items():
        kp=E.get(s,p); out.append(dict(rule=s,reported=len(p)>0,FDR=(~true[kp]).mean() if len(kp) else 0.,false_in_panel=(~true[p]).mean() if len(p) else np.nan,power=(true[kp].sum()/true.sum() if true.any() else np.nan) if s!="first 8" else np.nan,**{f"repl_{h}":np.mean([Rp[h][i] for i in p]) if len(p) else np.nan for h in shift}))
    return out
SC=[("A strong features (0.8)",dict(rt=.8)),("B weak features (0.5)",dict(rt=.5)),("C shared with one class (0.4)",{}),("C shared with one class (0.3)",dict(rs=.3)),("C shared with one class (0.1)",dict(rs=.1)),("C shared with two classes (0.4)",dict(nsim=2)),("C shared, small target class (LAML)",dict(k=ix("LAML"))),
("D correlated, r = 0.5",dict(corr=.5)),("D correlated, r = 0.9",dict(corr=.9)),("D heavy tails",dict(tail=True)),
("E similar class CHOL (14)",dict(bind=ix("CHOL"))),("E similar class ACC (31)",dict(bind=ix("ACC"))),("E similar class THYM (48)",dict(bind=ix("THYM"))),("E similar class SARC (104)",dict(bind=ix("SARC"))),("E similar class KIRC (213)",dict(bind=ix("KIRC"))),
("G none, shared at 0.4",dict(ptrue=0.)),("G none, shared at 0.3",dict(ptrue=0.,rs=.3)),("G none, shared at 0.1",dict(ptrue=0.,rs=.1)),("G none, only noise",dict(ptrue=0.,pshared=0.)),
("H 5 classes of 200",dict(k=0,sizes=[200]*5)),("H 33 classes of 200",dict(k=0,sizes=[200]*33)),("H 100 classes of 200",dict(k=0,sizes=[200]*100))]
for s in SET:                                             # fill the cache before the threads start
    for n in set(REAL)|{200}: rule(n,s)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--runs",type=int,default=200); ap.add_argument("--jobs",type=int,default=os.cpu_count()); ap.add_argument("--out",default="results/simulation_rerun")
    a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True); t0=time.time(); L=[]
    with ThreadPoolExecutor(a.jobs) as P:
        for n,kw in SC:
            for i,o in enumerate(P.map(lambda s:rep(5000+s,**kw),range(a.runs))): L+=[dict(scenario=n,run=i,**d) for d in o]
            print(n,round(time.time()-t0),"s",flush=True)
    D=pd.DataFrame(L); D.to_csv(out/"certificate_simulation.csv",index=False)
    S=D.groupby(["scenario","rule"],sort=False).mean(numeric_only=True).drop(columns="run").round(4); S.to_csv(out/"certificate_simulation_summary.csv")
    print(S[["FDR","power"]].to_string())

if __name__=="__main__": main()
