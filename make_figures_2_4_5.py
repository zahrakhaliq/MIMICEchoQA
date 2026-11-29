import pandas as pd, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys, os
E=(sys.argv[1] if len(sys.argv)>1 else 'analysis_outputs').rstrip('/')+'/'
OUT=(sys.argv[2] if len(sys.argv)>2 else '.').rstrip('/')+'/'
# usage: python make_figures_2_4_5.py <folder with the analysis CSVs> <folder for the PNGs>
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'xtick.labelsize':8.5,'ytick.labelsize':8.5,'legend.fontsize':8.5,'axes.titlesize':9.5,'axes.spines.top':False,'axes.spines.right':False})
COL={'A':'#777777','B':'#009E73','C':'#0072B2','D':'#E69F00'}; MK={'A':'o','B':'D','C':'s','D':'^'}
MN={'qwen':'Qwen2.5-VL','llava':'LLaVA-OV'}
# ---- Figure 2
a=pd.read_csv(E+'accuracy_order_averaged_unrounded.csv')
fig,axs=plt.subplots(1,3,figsize=(6.6,2.9),sharey=True)
for ax,(st,ti) in zip(axs,[('all','All questions (n=622)'),('2-option','Two-option (n=301)'),('4-option only','Four-option (n=320)')]):
    s=a[a.stratum==st]; w=0.2; ch=s.chance_pct.iloc[0]
    for mi,m in enumerate(['qwen','llava']):
        for ci,c in enumerate('ABCD'):
            r=s[(s.model==m)&(s.condition==c)]
            if r.empty: continue
            r=r.iloc[0]; x=mi+(ci-1.5)*w
            ax.bar(x,r.order_avg_acc_pct,w*0.92,color=COL[c],label=c if mi==0 else None)
            ax.errorbar(x,r.order_avg_acc_pct,yerr=[[r.order_avg_acc_pct-r.ci_lo],[r.ci_hi-r.order_avg_acc_pct]],color='k',capsize=1.8,lw=0.8)
    ax.axhline(ch,color='k',ls='--',lw=0.8); ax.set_title(ti); ax.set_ylim(0,100)
    ax.set_xticks([0,1]); ax.set_xticklabels(['Qwen2.5-VL','LLaVA-OV'])
axs[0].set_ylabel('Order-averaged accuracy (%)')
axs[0].legend(title='Condition',ncol=2,frameon=False,loc='upper right',handlelength=1,columnspacing=0.8,title_fontsize=8.5)
fig.tight_layout(w_pad=0.6); fig.savefig(OUT+'figure2.png',dpi=400); plt.close(fig)
print(a[a.stratum=='all'].chance_pct.unique())
# ---- Figure 4
o=pd.read_csv(E+'accuracy_by_ordering.csv'); o=o[o.stratum=='4-option only']
fig,axs=plt.subplots(1,2,figsize=(6.6,3.2),sharey=True)
for ax,m in zip(axs,['qwen','llava']):
    d=o[o.model==m]; A=d[d.condition=='A'].set_index('ordering').acc_pct.sort_values(kind='stable')
    order=list(A.index)
    for c in 'ABCD':
        dc=d[d.condition==c].set_index('ordering').acc_pct.reindex(order)
        if dc.notna().any(): ax.scatter(range(len(order)),dc,s=16,marker=MK[c],color=COL[c],label=c,linewidths=0,zorder=3)
    ax.axhline(25,color='k',ls='--',lw=0.8)
    for lab in ('orig','rev'):
        if lab in order: ax.text(order.index(lab),1.5,lab,ha='center',fontsize=8.5)
        if lab in order: ax.plot(order.index(lab),0.6,'|',color='k',ms=5)
    ax.set_title(MN[m]); ax.set_xticks([]); ax.set_ylim(0,60); ax.set_xlim(-1,24)
    ax.spines['bottom'].set_visible(True)
axs[0].set_ylabel('Accuracy (%), four-option questions')
axs[0].legend(title='Condition',ncol=2,frameon=False,loc='upper left',handletextpad=0.2,columnspacing=0.8,title_fontsize=8.5,borderpad=0.2)
fig.supxlabel('Answer-option orders (24), sorted by text-only accuracy',fontsize=9)
fig.tight_layout(w_pad=0.6); fig.savefig(OUT+'figure4.png',dpi=400); plt.close(fig)
# ---- Figure 5
p=pd.read_csv(E+'position_bias_4option.csv')
rows=[(m,c) for m in ['qwen','llava'] for c in 'ABCD' if not p[(p.model==m)&(p.condition==c)].empty]
LC=['#9CA6B2','#E6C46A','#82B77F','#C95740']
fig,ax=plt.subplots(figsize=(6.4,3.0))
for i,(m,c) in enumerate(rows):
    r=p[(p.model==m)&(p.condition==c)].iloc[0]; left=0
    for k,l in enumerate('ABCD'):
        v=r['pred_%s_pct'%l]; ax.barh(i,v,left=left,color=LC[k],height=0.8,label=l if i==0 else None); left+=v
ax.set_yticks(range(len(rows))); ax.set_yticklabels([f'{MN[m]} {c}' for m,c in rows]); ax.invert_yaxis()
ax.set_xlim(0,100); ax.set_xlabel('Share of answers by letter shown (%); no bias would give 25% each')
ax.legend(title='Letter',ncol=4,loc='lower center',bbox_to_anchor=(0.5,1.0),frameon=False,handlelength=1.2,columnspacing=1.2,title_fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT+'figure5.png',dpi=400); plt.close(fig)
