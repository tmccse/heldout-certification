"""Draws the six figures of the paper from the saved outputs of N30, N31 and N33 (folder logs/).

    python figures.py            writes figures/*.pdf
"""
import os, re
from pathlib import Path
import numpy as np, pandas as pd, matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patches as mp
OUT="figures"; os.makedirs(OUT,exist_ok=True)
n30,n31,T=(Path(f"logs/{n}results.txt").read_text(encoding="utf-8") for n in ("N30","N31","N33"))
F="#0B5CA8"; K="#4A4A4A"; O="#B8480C"
def sty():
    mpl.rcParams.update({'axes.labelsize': 9.0, 'axes.linewidth': 0.6, 'axes.spines.right': False, 'axes.spines.top': False, 'axes.titlelocation': 'left', 'axes.titlesize': 9.0, 'font.family': ['DejaVu Sans'], 'font.size': 9.0, 'legend.fontsize': 8.0, 'legend.frameon': False, 'patch.linewidth': 0.6, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.dpi': 400.0, 'xtick.labelsize': 7.0, 'xtick.major.size': 3.0, 'xtick.major.width': 0.6, 'ytick.labelsize': 7.0, 'ytick.major.size': 3.0, 'ytick.major.width': 0.6})

# ---------- read the tables of the logs
c6=n31[n31.index("Cell 6:"):n31.index("Cell 7:")]
def sec31(t):
    s=c6[c6.index(f"=== {t} ==="):]; s=s[:s.index("effect of the certificate")]; r={}
    for l in s.split("\n"):
        m=re.match(r"^(\S.*?)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s*$",l)
        if m: r[m[1]]=list(map(float,m.groups()[1:]))
    return pd.DataFrame(r,index=["types","features","rep","auc","cut","prev","hold","bacc"]).T
A={t:sec31(t) for t in ("CPTAC","GDC external","TCGA test")}
def thr(t):
    s=n30[n30.index(f"=== {t}: share of features that replicate"):]; r={}
    for l in s.split("\n")[1:30]:
        m=re.match(r"^(\S.*?)\s{2,}((?:[\d.]+\s*){7})$",l)
        if m: r[m[1]]=list(map(float,m[2].split()))
        if l.startswith("  threshold"): break
    return pd.DataFrame(r,index=[.2,.3,.4,.5,.6,.7,.8]).T
S={t:thr(t) for t in ("CPTAC","GDC external","TCGA test")}
def block(head,after=None):
    s=T[T.index(after):] if after else T; s=s[s.index(head):].split("\n"); cols=[float(x) for x in s[1].split()]; r={}
    for l in s[2:]:
        m=re.match(r"^(\S.*?)\s{2,}((?:[\d.]+\s*)+)$",l)
        if not m: break
        r[m[1]]=[float(x) for x in m[2].split()]
    return pd.DataFrame(r,index=cols).T
HN=block("(b) THE FIRST N CANDIDATES"); c8="Cell 8:"; P=block("classes with a panel",c8); Rp={t:block(f"{t}: replication",c8) for t in ("CPTAC","GDC")}; Hd=block("test: hold",c8)

ML=["DE, against every type","k-TSP","multiclassPairs","OVESEG","Boruta","LASSO","DE, one-vs-rest"]; NN={"DE, against every type":"DGE, each class","DE, one-vs-rest":"DGE, one-vs-rest","multiclassPairs":"multiclassPairs","k-TSP":"k-TSP","OVESEG":"OVESEG","Boruta":"Boruta","LASSO":"LASSO stability\nselection"}
STY={"CertTuple":(O,"D","-"),"DE, against every type":("#0B5CA8","o","-"),"OVESEG":("#2A9D8F","s","--"),"k-TSP":("#7A5195","^","-"),"DE, one-vs-rest":("#222222","P",":"),"random search":("#D08A2E","X","--"),"best pairs":("#B0567A","<","-."),"random contrasts":("#7F7F7F","v",":"),"single genes":("#4F7F3F",">","-."),"multiclassPairs":("#B0567A","<","-."),"LASSO":("#4F7F3F",">","--"),"Boruta":("#7F7F7F","v","--")}
NM={"CertTuple":"CertTuple","DE, against every type":"DGE, each class","DE, one-vs-rest":"DGE, one-vs-rest","random search":"Random search","best pairs":"Best pairs","random contrasts":"Random contrasts","single genes":"Single genes"}

# ---------- Figure 1
# Methods: fig1_certificate.pdf
# 1. The diagram shows the order of the steps.
# 2. The points in the lower panels are invented values, drawn at random to illustrate a pass and a fail.
sty(); fig=plt.figure(figsize=(7.2,4.0)); a=fig.add_axes([0.0,.46,1,.53]); a.set(xlim=(0,100),ylim=(0,50)); a.axis("off")
def box(x,y,w,h,t,b,fc="#F4F4F4",ec="#6B6B6B"):
    a.add_patch(mp.FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1.2",fc=fc,ec=ec,lw=.9)); a.text(x+w/2,y+h-3.6,t,ha="center",va="center",fontsize=8,fontweight="bold"); a.text(x+w/2,y+(h-6)/2,b,ha="center",va="center",fontsize=7,linespacing=1.3)
def arr(p,q): a.annotate("",xy=q,xytext=p,arrowprops=dict(arrowstyle="-|>",lw=1,color="k",shrinkA=0,shrinkB=0,mutation_scale=9))
box(3.5,14,16.5,21,"Labeled samples","split 50/50\nwithin each\nclass")
box(25,26.5,23,22,"Screening half","candidates from any selection\nmethod, or from CertTuple's\nsearch for contrasts\nof 2–4 genes")
box(25,1.5,23,18,"Certification half","not used in the search")
box(53,11.5,22,26,"Certificate","each candidate is tested\nagainst every other class;\nfalse discovery rate;\nranking by lower bound",fc="#E4EEF9",ec=F)
box(80,28,19.5,19,"Certified","a panel of up to eight\nfeatures that share\nno gene"); box(80,3,19.5,19,"None certified","the class abstains:\nno feature is reported")
arr((20,27),(25,35)); arr((20,22),(25,12)); arr((48,35),(53,29)); arr((48,11),(53,19)); arr((75,28),(80,35)); arr((75,21),(80,14))
a.text(0,47.5,"a",fontweight="bold",fontsize=10)
rng=np.random.default_rng(4)
for x0,l,t,mu in ((.095,"b","Certified: clears every class",(6.0,3.2,3.7,4.0)),(.6,"c","Fails: one similar class is enough",(6.0,3.2,3.7,5.4))):
    b=fig.add_axes([x0,.105,.39,.27]); lab=["Class k","Class 1","Class 2","Class 3"]; th=[]
    for i,m in enumerate(mu):
        v=rng.normal(m,.75,70); b.scatter(v,3-i+rng.uniform(-.2,.2,70),s=5,color=F if i==0 else "#8C8C8C",lw=0,alpha=.85)
        if i==0: vk=v
        else: q=np.sort(v)[-2]; th.append(q); b.plot([q,q],[3-i-.36,3-i+.36],color=O,lw=1.8)
    b.axvline(max(th),color=O,lw=.9,ls=(0,(4,2)),zorder=0); s=(vk>max(th)).mean(); b.text(max(th)+.12,3.52,f"{s:.0%} of class k beyond",fontsize=7,color="#222",va="center")
    b.set_yticks([3,2,1,0],lab); b.set(ylim=(-.5,3.85),xlim=(1,9.4),xticks=[]); b.set_xlabel("Value of the feature"); b.set_title(t,fontsize=8); b.tick_params(axis="y",length=0); b.text(-.13,1.05,l,transform=b.transAxes,fontweight="bold",fontsize=10)
fig.savefig(OUT+"/fig1_certificate.pdf"); plt.close(fig)

# ---------- fig2: Figure 4 of the paper
# Methods: fig2_certificate_effect.pdf
# 1. Each method ranked its candidates on the screening half; its first eight and its certified features come from the same list.
# 2. Replication is the share of features with prevalence of at least 0.4 beyond the 95th percentile of each other class.
# 3. A class holds if at least half of its panel replicates in the TCGA test set (33 classes).
sty(); fig,ax=plt.subplots(1,3,figsize=(7.6,3.1),sharey=True,gridspec_kw={"wspace":.1}); yy=np.arange(8)[::-1]
for x,t,ti,col in ((ax[0],"CPTAC","CPTAC","rep"),(ax[1],"GDC external","GDC cohort","rep"),(ax[2],"TCGA test","TCGA test set","hold")):
    d=A[t]; x.scatter(d.loc["CertTuple",col],yy[0],marker="D",s=30,color=O,zorder=3)
    for y0,m in zip(yy[1:],ML):
        u,c=d.loc[f"{m}, top 8",col],d.loc[f"{m} + certificate",col]; x.plot([u,c],[y0,y0],lw=1.2,color=F,alpha=.5,zorder=1)
        x.scatter(u,y0,s=28 if u!=c else 48,facecolor="white",edgecolor=K,lw=1.1,zorder=3); x.scatter(c,y0,s=28 if u!=c else 14,color=F,zorder=4)
    x.set_title(ti); x.grid(axis="y",color=".92",lw=.7); x.set_axisbelow(True); x.tick_params(axis="y",length=0); x.set_ylim(-.6,7.6)
for x in ax[:2]: x.set(xlim=(0.15,1.05),xticks=[.2,.4,.6,.8,1]); x.set_xlabel("Share of features\nthat replicate")
ax[2].set(xlim=(2,33.8),xticks=[5,10,15,20,25,30]); ax[2].set_xlabel("Classes whose panel holds\n(of 33)")
ax[0].set_yticks(yy,["CertTuple"]+[NN[m] for m in ML]); ax[0].get_yticklabels()[0].set(color=O,fontweight="bold")
fig.legend(handles=[plt.Line2D([],[],ls="",marker="o",mfc="white",mec=K,ms=5.5,label="first eight features"),plt.Line2D([],[],ls="",marker="o",color=F,ms=5.5,label="with the certificate"),plt.Line2D([],[],ls="",marker="D",color=O,ms=5,label="CertTuple")],loc="lower center",ncol=3,bbox_to_anchor=(.5,-.2))
for x,l in zip(ax,"abc"): x.text(-.02,1.03,l,transform=x.transAxes,fontweight="bold",fontsize=10,ha="right")
fig.savefig(OUT+"/fig2_certificate_effect.pdf"); plt.close(fig)
# ---------- fig3 and fig4: Figures 2 and 3 of the paper
# H: replication and balanced accuracy in the held-out hospitals, and balanced accuracy in the GDC cohort (printed by N15, N18, N20 and N29)
c5=n30[n30.index("=== replication, old and corrected ==="):n30.index("CertTuple, corrected CPTAC:")]; C={}
for l in c5.split("\n"):
    m=re.match(r"^(\S.*?)\s{2,}((?:[\d.]+\s*){12})$",l)
    if m: C[m[1]]=list(map(float,m[2].split()))[6:]
C=pd.DataFrame(C,index=["types","features","rep","auc","cut","bacc"]).T
G=S["GDC external"][.4]; H={"final method":(.980,.917,.834),"DE, against every type":(.620,.896,.832),"OVESEG-test":(.504,.897,.788),"k-TSP (own search)":(.481,.921,.797),"multiclassPairs, one-vs-rest":(.351,.916,.799),"Boruta":(.288,.895,.816),"LASSO stability selection":(.245,.911,.786),"multiclassPairs, one-vs-one":(.323,.911,.772),"DE, one-vs-rest":(.157,.910,.804)}
N={"final method":"CertTuple","DE, against every type":"DGE, each class","OVESEG-test":"OVESEG","k-TSP (own search)":"k-TSP","multiclassPairs, one-vs-rest":"multiclassPairs, one-vs-rest","Boruta":"Boruta","LASSO stability selection":"LASSO stability selection","multiclassPairs, one-vs-one":"multiclassPairs, one-vs-one","DE, one-vs-rest":"DGE, one-vs-rest"}; od=list(N)
# Methods: fig3_replication_accuracy.pdf
# 1. Replication is the share of panel features with prevalence of at least 0.4 beyond the 95th percentile of each other class.
# 2. Balanced accuracy is from a logistic regression on each method's features, trained on the TCGA development set.
# 3. Held-out hospitals are pooled over five folds; CPTAC is the cohort with corrected kidney labels.
sty(); fig,ax=plt.subplots(1,2,figsize=(7.2,3.1),sharey=True,gridspec_kw={"wspace":.07}); yy=np.arange(len(od))[::-1]; vals=[]
for a_,j,t,xl in ((ax[0],0,"Do the features replicate one by one?","Share of features that replicate"),(ax[1],1,"Is the classifier accurate?","Balanced accuracy")):
    for y0,m in zip(yy,od):
        col=O if m=="final method" else K; v=[H[m][0],C.loc[m,"rep"],G[m]] if j==0 else [H[m][1],C.loc[m,"bacc"],H[m][2]]; vals.append((j,m,v)); a_.plot([min(v),max(v)],[y0,y0],color=col,lw=.8,alpha=.5,zorder=1)
        for vv,mk,off,fc in zip(v,"osD",(.17,0,-.17),("white",mpl.colors.to_rgba(col,.45),col)): a_.scatter(vv,y0+off,marker=mk,s=22,facecolor=fc,edgecolor=col,lw=.9,zorder=3)
    a_.set(xlim=(-.03,1.04),ylim=(-.6,len(od)-.4),xticks=np.arange(0,1.01,.2)); a_.set_xlabel(xl); a_.set_title(t); a_.grid(axis="y",color=".92",lw=.7); a_.set_axisbelow(True); a_.tick_params(axis="y",length=0)
ax[0].set_yticks(yy,[N[m] for m in od]); ax[0].get_yticklabels()[0].set(color=O,fontweight="bold")
ax[1].legend(handles=[plt.Line2D([],[],ls="",marker=m,ms=5,mfc=f,mec=K,label=l) for m,f,l in (("o","white","Held-out hospitals (TCGA)"),("s","#AFAFAF","CPTAC"),("D",K,"GDC cohort"))],loc="center left",bbox_to_anchor=(.03,.5),handletextpad=.3)
for x,l in zip(ax,"ab"): x.text(-.02,1.03,l,transform=x.transAxes,fontweight="bold",fontsize=10,ha="right")
fig.savefig(OUT+"/fig3_replication_accuracy.pdf"); plt.close(fig)
# Methods: fig4_threshold.pdf
# 1. A feature counts as replicated if at least the given share of its class lies beyond the 95th percentile of each other class.
# 2. The threshold of the main analysis is 0.4 (dashed line).
sty(); fig,ax=plt.subplots(1,2,figsize=(7.2,2.9),sharey=True,gridspec_kw={"wspace":.07}); L=[("final method",O,"D","-"),("DE, against every type","#0B5CA8","o","-"),("OVESEG-test","#2A9D8F","s","--"),("k-TSP (own search)","#7A5195","^","-"),("Boruta","#6B6B6B","v","--"),("DE, one-vs-rest","#222222","P",":")]
for x,t,ti in ((ax[0],"CPTAC","CPTAC"),(ax[1],"GDC external","GDC cohort")):
    for m,c,mk,ls in L: x.plot(S[t].columns,S[t].loc[m],color=c,marker=mk,ms=4,lw=1.8 if m=="final method" else 1.1,ls=ls,label=N[m])
    x.axvline(.4,color=".6",lw=.8,ls=(0,(4,3)),zorder=0); x.set(ylim=(0,1.03),xticks=S[t].columns); x.set_xlabel("Required share of the class"); x.set_title(ti)
ax[0].set_ylabel("Share of features that replicate"); ax[1].legend(loc="center left",bbox_to_anchor=(1.0,.5))
for x,l in zip(ax,"ab"): x.text(-.02,1.03,l,transform=x.transAxes,fontweight="bold",fontsize=10,ha="right")
fig.savefig(OUT+"/fig4_threshold.pdf"); plt.close(fig)

# ---------- fig5: Figure 6 of the paper
sty(); fig,ax=plt.subplots(1,2,figsize=(6.7,2.8),sharey=True,gridspec_kw={"wspace":.78})
# Methods: fig5_candidates.pdf
# 1. The first N candidates of each ranked list go through the same certificate.
# 2. A class holds if at least half of its certified panel replicates in the TCGA test set (33 classes).
# 3. The right panel uses other ways to search the candidate genes of CertTuple.
for x,ms,ti in ((ax[0],["CertTuple","k-TSP","DE, against every type","OVESEG","DE, one-vs-rest"],"Existing methods"),(ax[1],["CertTuple","random search","best pairs","random contrasts","single genes"],"Other searches, same genes")):
    for m in ms: c,k,l=STY[m]; x.plot(HN.columns,HN.loc[m],color=c,marker=k,ls=l,ms=4.5,lw=1.8 if m=="CertTuple" else 1.1,label=NM.get(m,m))
    x.set_xscale("log"); x.set_xticks([10,30,100,300,900],["10","30","100","300","900"]); x.minorticks_off(); x.set(ylim=(0,33.8),xlim=(8,1100),yticks=[0,5,10,15,20,25,30]); x.set_xlabel("Candidates per class (up to)"); x.set_title(ti); x.legend(loc="center left",bbox_to_anchor=(.98,.5),handlelength=2,handletextpad=.4)
ax[0].set_ylabel("Classes that hold (of 33)")
for x,l in zip(ax,"ab"): x.text(-.02,1.03,l,transform=x.transAxes,fontweight="bold",fontsize=10,ha="right")
fig.savefig(OUT+"/fig5_candidates.pdf"); plt.close(fig)
# ---------- fig6: Figure 5 of the paper
# Methods: fig6_reliability_coverage.pdf
# 1. Each line follows one method while the share of the class required by the certificate goes from 0.2 to 0.8.
# 2. Replication is always judged at a share of 0.4. Large markers: the setting of the paper (0.4).
# 3. Open circles: the first eight features of the same methods without the certificate.
U={m:(A["TCGA test"].loc[f"{n}, top 8","types"],A["CPTAC"].loc[f"{n}, top 8","rep"],A["GDC external"].loc[f"{n}, top 8","rep"]) for m,n in ((m,m) for m in ML)}
sty(); fig,ax=plt.subplots(1,2,figsize=(7.2,3.0),sharey=True,gridspec_kw={"wspace":.07})
for i,(x,t,ti) in enumerate(((ax[0],"CPTAC","CPTAC"),(ax[1],"GDC","GDC cohort"))):
    for m in ["DE, against every type","k-TSP","multiclassPairs","OVESEG","Boruta","LASSO","DE, one-vs-rest","CertTuple"]:
        c,k,l=STY[m]; x.plot(P.loc[m],Rp[t].loc[m],color=c,ls=l,lw=1.8 if m=="CertTuple" else 1,zorder=3 if m=="CertTuple" else 2); x.scatter(P.loc[m,.4],Rp[t].loc[m,.4],marker=k,color=c,s=30,zorder=4,label=NM.get(m,m))
        if m in U: x.scatter(U[m][0],U[m][i+1],marker="o",facecolor="white",edgecolor=c,s=26,lw=1.2,zorder=4)
    x.set(xlim=(2,34.5),ylim=(.2,1.04),xticks=[5,10,15,20,25,30]); x.set_xlabel("Coverage: classes with a panel (of 33)"); x.set_title(ti)
ax[0].set_ylabel("Reliability: share of\nfeatures that replicate"); h,l=ax[0].get_legend_handles_labels(); h=[h[-1]]+h[:-1]; l=[l[-1]]+l[:-1]; h.append(plt.Line2D([],[],ls="",marker="o",mfc="white",mec="#444",ms=5)); l.append("No certificate\n(first eight)"); ax[1].legend(h,l,loc="center left",bbox_to_anchor=(1.0,.5))
for x,q in zip(ax,"ab"): x.text(-.02,1.03,q,transform=x.transAxes,fontweight="bold",fontsize=10,ha="right")
fig.savefig(OUT+"/fig6_reliability_coverage.pdf"); plt.close(fig)

print("written:",sorted(os.listdir(OUT)))
