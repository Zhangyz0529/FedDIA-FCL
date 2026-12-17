"""Standalone scientific figures from new saved calibration/benchmark tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();O=a.output.resolve();D=O/'figures';D.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
bins=pd.read_csv(O/'C04A_RELIABILITY_BINS.csv');fig,axs=plt.subplots(2,2,figsize=(7.4,6.0),sharex=True,sharey=True)
for row,model in enumerate(['M0','H']):
 for col,kind in enumerate(['top_label','binary_attack']):
  ax=axs[row,col];ax.plot([0,1],[0,1],ls='--',color='.6',lw=.9)
  for arm,color,label in [('baseline64','#0072B2','Before scaling'),('temperature64','#D55E00','Temperature scaling')]:
   d=bins[(bins.model==model)&(bins.kind==kind)&(bins.arm==arm)&(bins.n>0)]
   points=[]
   for _,g in d.groupby('bin'):
    points.append((np.average(g.mean_probability,weights=g.n),np.average(g.observed_frequency,weights=g.n)))
   x,y=np.array(points).T;ax.plot(x,y,'o-',color=color,ms=3.5,lw=1.2,label=label)
  ax.set(title=f'{model} · '+('Top-label confidence' if col==0 else 'Attack probability'),xlim=(-.02,1.02),ylim=(-.02,1.02));ax.grid(alpha=.15)
  if row==1:ax.set_xlabel('Mean predicted probability within bin')
  if col==0:ax.set_ylabel('Observed frequency')
handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,-.01));fig.suptitle('Fixed source-test reliability · pooled predictions across three seeds',fontsize=10);fig.tight_layout(rect=(0,.045,1,.96))
for ext in ['pdf','svg','png']:fig.savefig(D/f'C04A_source_reliability.{ext}',dpi=450,bbox_inches='tight')
plt.close(fig)
r=pd.read_csv(O/'C04C_SERVER_SUMMARY.csv');fig,axs=plt.subplots(1,3,figsize=(9,3.1))
for ax,metric,title,unit,scale in zip(axs,['latency_p50_ms','throughput_records_per_second','GPU_board_J_per1000_records'],['Batch-1 latency','Batch-64 throughput','GPU board energy'],['p50 latency (ms)','Records / second','J / 1,000 records'],[1,1,1]):
 d=r[r.metric==metric].set_index('model').loc[['M0','H']];ax.bar([0,1],d['mean']/scale,yerr=d.sample_SD/scale,color=['#0072B2','#D55E00'],capsize=3,width=.55);ax.set(xticks=[0,1],xticklabels=['M0','H'],title=title,ylabel=unit);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('RTX 6000 · five independent process restarts · mean ± sample SD',fontsize=10);fig.tight_layout()
for ext in ['pdf','svg','png']:fig.savefig(D/f'C04C_server_inference.{ext}',dpi=450,bbox_inches='tight')
(D/'CAPTIONS.txt').write_text('C04A: 15 fixed equal-width bins. Curves pool predictions from three seed-specific models on the same4480 source-test records (13440 predictions; not13440 unique observations). Temperature fitted only on dependency-group-held calibration subset; source posthoc analysis. No external generalization claim.\nC04C: Means and sampleSD across five independent process restarts on the sameRTX6000. Latency is the per-process p50 of2048 synchronized batch1 forwards. Throughput uses resident batch64 inputs over5seconds. Energy integrates NVML GPU-board power, excluding whole-system and feature-extraction cost.\n')
print(D)
