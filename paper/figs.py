import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
R="/mnt/project-files/"; O="/tmp/jshs/figs/"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":200})
M=["gpr","nn","xgb","rf"]; LB={"gpr":"GPR","nn":"NN ensemble","xgb":"XGBoost","rf":"Random forest"}
C={"gpr":"#1f6fd1","nn":"#8a4fd6","xgb":"#ef7a2e","rf":"#2a9d55"}
MK={"gpr":"o","nn":"s","xgb":"^","rf":"D"}
# 1 workflow
fig,ax=plt.subplots(figsize=(9,2.4)); ax.axis("off"); ax.set_xlim(0,10); ax.set_ylim(0,2.3)
boxes=[("DFT data\n505 structures\n465 train\n40 test",0.1),("50 inputs\n17 PCs\n29 one-hot\n4 arrangement",2.1),("4 models\nGPR\nNN ensemble\nXGBoost, RF",4.1),("Stress tests\nlearning curves\ngrouped CV\nuncertainty",6.1),("Screen\n2,020\nuncomputed\nphases",8.1)]
for t,x in boxes:
    ax.add_patch(FancyBboxPatch((x,0.35),1.75,1.6,boxstyle="round,pad=0.04",fc="#eef3fb",ec="#335",lw=1))
    ax.text(x+0.875,1.15,t,ha="center",va="center",fontsize=9.5)
for x in [1.9,3.9,5.9,7.9]: ax.annotate("",xy=(x+0.18,1.15),xytext=(x-0.02,1.15),arrowprops=dict(arrowstyle="->",lw=1.3))
fig.savefig(O+"fig1_workflow.png",bbox_inches="tight"); plt.close()
# 2 parity
fig,axs=plt.subplots(2,2,figsize=(6.5,6.2),sharex=True,sharey=True)
for ax,m in zip(axs.flat,M):
    d=pd.read_csv(R+f"analysis_out/final/{m}_test.csv"); mae=np.abs(d.mu-d.y).mean()
    ax.plot([-90,190],[-90,190],"k--",lw=0.8); ax.axhline(50,color="grey",lw=0.6,ls=":"); ax.axvline(50,color="grey",lw=0.6,ls=":")
    ax.scatter(d.y,d.mu,s=22,color=C[m],marker=MK[m],alpha=0.85)
    ax.set_title(f"{LB[m]} (MAE {mae:.1f})",fontsize=10); ax.set_xlim(-50,155); ax.set_ylim(-50,155)
for ax in axs[1]: ax.set_xlabel("DFT E$_{hull}$ (meV/atom)")
for ax in axs[:,0]: ax.set_ylabel("Predicted E$_{hull}$ (meV/atom)")
fig.tight_layout(); fig.savefig(O+"fig2_parity.png"); plt.close()
# 3 learning curves
L=pd.read_csv(R+"summary/lc_summary.csv")
fig,ax=plt.subplots(figsize=(6.2,3.8))
for m in M:
    d=L[L.model==m]; ax.plot(d.n_train,d["mean"],marker=MK[m],color=C[m],label=LB[m],ms=5)
ax.set_xscale("log"); ax.set_xticks([25,50,100,200,404]); ax.set_xticklabels(["25","50","100","200","404"]); ax.minorticks_off()
ax.set_xlabel("Number of training structures (log scale)"); ax.set_ylabel("Held-out MAE (meV/atom)"); ax.legend(frameon=False); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(O+"fig3_learning.png"); plt.close()
# 4 grouped splits
G=pd.read_csv(R+"summary/grouped_mae.csv",index_col=0)
G.loc[:, "formula"]=pd.Series({"gpr":8.46,"nn":8.93,"xgb":12.29,"rf":14.98}); G.loc[:,"random"]=pd.Series({"gpr":6.99,"nn":7.43,"xgb":9.51,"rf":12.28})
cols=["random","formula","pair","element"]; names=["Random\n5-fold","Grouped by\nformula","Grouped by\nA-element pair","Leave one\nA element out"]
fig,ax=plt.subplots(figsize=(6.5,3.6)); w=0.2; x=np.arange(4)
for i,m in enumerate(M):
    v=G.loc[m,cols].values; ax.bar(x+(i-1.5)*w,v,w,color=C[m],label=LB[m])
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("Held-out MAE (meV/atom)"); ax.legend(frameon=False,fontsize=8.5); ax.grid(axis="y",alpha=0.3)
fig.tight_layout(); fig.savefig(O+"fig4_grouped.png"); plt.close()
# 5 LOEO by element: GPR pred mean vs true mean
rows=[]
for m in ["gpr","nn"]:
    d=pd.read_csv(R+f"analysis_out/grouped/{m}_preds.csv"); e=d[d.split=="element"]
    g=e.groupby("heldout").agg(y=("y","mean"),mu=("mu","mean")); g["m"]=m; rows.append(g)
fig,axs=plt.subplots(1,2,figsize=(7,3.4))
Lo=pd.read_csv(R+"summary/loeo_mae_by_element.csv",index_col=0).T.sort_values("gpr")
ax=axs[0]; xx=np.arange(len(Lo))
for m in M: ax.plot(xx,Lo[m],MK[m],color=C[m],ms=4,label=LB[m],alpha=0.9)
ax.set_xticks(xx); ax.set_xticklabels(Lo.index,rotation=90,fontsize=6.5); ax.set_ylabel("MAE on held-out element (meV/atom)"); ax.set_title("(a) Error by held-out A element",fontsize=10); ax.legend(frameon=False,fontsize=7); ax.grid(axis="y",alpha=0.3)
ax=axs[1]
for g in rows:
    m=g.m.iloc[0]; ax.scatter(g.y,g.mu,color=C[m],marker=MK[m],s=20,label=LB[m])
ax.plot([0,115],[0,115],"k--",lw=0.8); ax.set_xlabel("True mean E$_{hull}$ of element's phases"); ax.set_ylabel("Predicted mean E$_{hull}$")
for el,off in [("Y",(4,-12)),("Cr",(-14,-12)),("Fe",(4,-10))]:
    r=rows[0].loc[el]; ax.annotate(el,(r.y,r.mu),xytext=off,textcoords="offset points",fontsize=8)
ax.set_title("(b) GPR shrinks toward 0",fontsize=10); ax.legend(frameon=False,fontsize=8); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(O+"fig5_loeo.png"); plt.close()
# 6 calibration
fig,axs=plt.subplots(1,2,figsize=(7,3.4),sharey=True)
from scipy.stats import norm
lv=np.linspace(0.01,0.99,50)
for ax,sp,title in [(axs[0],"random","(a) Random CV"),(axs[1],"element","(b) Leave one A element out")]:
    for m in ["gpr","nn","rf"]:
        d=pd.read_csv(R+f"analysis_out/grouped/{m}_preds.csv"); d=d[d.split==sp]
        z=np.abs((d.mu-d.y)/d.sigma); obs=[(z<=norm.ppf(0.5+l/2)).mean() for l in lv]
        ax.plot(lv,obs,color=C[m],label=LB[m],lw=2)
    ax.plot([0,1],[0,1],"k--",lw=0.8); ax.set_xlabel("Expected coverage of interval"); ax.set_title(title,fontsize=10); ax.grid(alpha=0.3)
axs[0].set_ylabel("Observed coverage"); axs[0].legend(frameon=False,fontsize=8)
fig.tight_layout(); fig.savefig(O+"fig6_calibration.png"); plt.close()
# 7 screen
S=pd.read_csv(R+"summary/screen_2020_all.csv"); sh=pd.read_csv(R+"summary/shortlist_stable.csv")
fig,ax=plt.subplots(figsize=(6.3,3.8))
cm={4:"#2a9d55",0:"#9a9a9a"}
for k,lab,col in [(0,"0 of 4 models stable","#b0b0b0"),(4,"4 of 4 stable","#7fc8a0")]:
    d=S[S.n_models_stable==k]; ax.scatter(d.consensus_mean,d.model_spread,s=6,color=col,label=lab)
d=S[(S.n_models_stable>0)&(S.n_models_stable<4)]; ax.scatter(d.consensus_mean,d.model_spread,s=10,color="#ef7a2e",label="models disagree (1-3 of 4)")
ax.scatter(sh.consensus_mean,sh.model_spread,s=9,facecolor="none",edgecolor="#1f3f8f",lw=0.6,label="confident shortlist (738)")
ax.axvline(50,color="k",ls="--",lw=0.8); ax.set_xlabel("Consensus predicted E$_{hull}$ (meV/atom)"); ax.set_ylabel("Spread across 4 models (meV/atom)")
ax.legend(frameon=False,fontsize=7.5,loc="upper left"); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(O+"fig7_screen.png"); plt.close()
print("ok")
