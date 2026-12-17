"""Recompute frozen summary statistics and plot available cohorts offline."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--verify-only',action='store_true')
    a=p.parse_args();O=a.output.resolve();O.mkdir(parents=True,exist_ok=True)
    q=pd.read_csv(ROOT/'jnsm/confirmatory/paired_values.csv')
    target=pd.read_csv(ROOT/'jnsm/confirmatory/C03_FINAL_INFERENCE.csv').set_index('question')
    rows=[];alpha=.05/3
    for name,g in q.groupby('question'):
        x=g.difference_pp.to_numpy();n=len(x);mu=x.mean();sd=x.std(ddof=1);se=sd/np.sqrt(n)
        if name=='equivalence':
            raw=max(stats.t.sf((mu+1)/se,n-1),stats.t.cdf((mu-1)/se,n-1));level=1-2*alpha
        else:
            raw=2*stats.t.sf(abs(mu/se),n-1);level=1-alpha
        hw=stats.t.ppf((1+level)/2,n-1)*se
        r=dict(question=name,n=n,mean_pp=mu,sample_SD_pp=sd,CI_low_pp=mu-hw,CI_high_pp=mu+hw,
               CI_level=level,raw_p=raw,Bonferroni_p=min(1,3*raw))
        for col in ['mean_pp','sample_SD_pp','CI_low_pp','CI_high_pp','raw_p','Bonferroni_p']:
            assert np.isclose(r[col],target.loc[name,col],atol=1e-9,rtol=1e-9),(name,col)
        rows.append(r)
    pd.DataFrame(rows).to_csv(O/'CONFIRMATORY_RECOMPUTED.csv',index=False)
    main=pd.read_csv(ROOT/'results/original_93/main_per_seed.csv');assert len(main)==93
    assert len(pd.read_csv(ROOT/'results/original_93/operating_points.csv'))==1674
    support=pd.read_csv(ROOT/'jnsm/analysis/support.csv');assert len(support)==1107
    assert support.groupby(['dataset','num_clients']).sample_count.sum().to_dict()=={('CIC_IDS',3):22366,('CIC_IDS',5):22366,('CIC_IDS',10):22366,('USTC',3):22319}
    assert len(pd.read_csv(ROOT/'jnsm/selection/candidates.csv'))==64
    fixed=pd.read_csv(ROOT/'jnsm/fixed_exposure/PER_RUN_RESULTS.csv');assert len(fixed)==40
    assert fixed.replay_presentations.eq(74700).all()
    resource=pd.read_csv(ROOT/'jnsm/resource_sensitivity/PER_RUN_RESULTS.csv');assert len(resource)==120
    joint=pd.read_csv(ROOT/'jnsm/analysis/M0_ATTACK_CLASSES_15_ROWS.csv');assert len(joint)==15
    assert (joint.correct_type_and_alarm+joint.wrong_type_but_alarm==joint.alarm_detected).all()
    assert (joint.alarm_detected+joint.alarm_missed==joint.support).all()
    for name,d in [('fixed_exposure',fixed),('resource_sensitivity',resource)]:
        keys=['capacity','arm'] if name=='fixed_exposure' else ['condition','arm']
        d.groupby(keys).pooled_f1_percent.agg(['count','mean','std']).to_csv(O/(name+'_SUMMARY.csv'))
    if not a.verify_only:
        plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'svg.fonttype':'none',
                             'axes.spines.top':False,'axes.spines.right':False})
        fig,axs=plt.subplots(1,3,figsize=(10,3.5))
        for ax,name in zip(axs,['advantage','equivalence','interaction']):
            g=q[q.question==name].sort_values('seed');x=g.difference_pp.to_numpy()
            ax.scatter(np.arange(len(x))+1,x,s=15,alpha=.7,color='#0072B2')
            ax.axhline(0,color='.5',lw=.8)
            if name=='equivalence':ax.axhspan(-1,1,color='#009E73',alpha=.12)
            ax.set(xlabel='Pair index (all prespecified seeds)',ylabel='Paired contrast (pp)',title=name)
        fig.tight_layout();export(fig,O/'C03_all_prespecified_contrasts')
        fig,axs=plt.subplots(1,2,figsize=(7.2,3.2))
        for ax,metric,title in zip(axs,['pooled_f1_percent','historical_mean'],['Terminal pooled','Historical Tasks1–2']):
            for arm,color in [('M0','#0072B2'),('M2','#D55E00')]:
                v=fixed[fixed.arm==arm].groupby('capacity')[metric].agg(['mean','std'])
                ax.errorbar(v.index,v['mean'],yerr=v['std'],fmt='o-',capsize=3,color=color,label='FedDIA (Ours)' if arm=='M0' else 'Frozen + ER')
            ax.set(xlabel='Per-client capacity (records)',ylabel='Macro-F1 (%)',title=title)
        axs[0].legend(frameon=False,fontsize=8);fig.tight_layout();export(fig,O/'Fixed_exposure_capacity')
        fig,ax=plt.subplots(figsize=(7.2,3.5))
        for arm,color in [('M0','#0072B2'),('M1','#777777'),('M2','#D55E00'),('M3','#AA4499')]:
            d=resource[resource.condition.isin(['baseline_C3_B240','clients_C5_B240','clients_C10_B240']) & (resource.arm==arm)]
            v=d.groupby('clients').pooled_f1_percent.agg(['mean','std'])
            ax.errorbar(v.index,v['mean'],yerr=v['std'],fmt='o-',capsize=3,color=color,label='FedDIA (Ours)' if arm=='M0' else arm)
        ax.set(xlabel='Logical clients',ylabel='Terminal pooled macro-F1 (%)',xticks=[3,5,10]);ax.legend(frameon=False,ncol=4);fig.tight_layout();export(fig,O/'Logical_client_sensitivity')
        fig,ax=plt.subplots(figsize=(7.2,3.5));labels=joint.label.drop_duplicates().tolist();x=np.arange(len(labels))
        for metric,offset,color,label in [('alarm_rate_percent',-.06,'#0072B2','Alarm recall'),('correct_type_recall_percent',.06,'#D55E00','Correct-type recall')]:
            v=joint.groupby('label')[metric].agg(['mean','std']).loc[labels]
            ax.errorbar(x+offset,v['mean'],yerr=v['std'],fmt='o',capsize=3,color=color,label=label)
        ax.set(xticks=x,xticklabels=labels,ylabel='Recall (%)',ylim=(0,105));ax.legend(frameon=False);fig.tight_layout();export(fig,O/'Attack_alarm_and_type')
    result=dict(status='PASS',original_runs=93,C03_runs=306,C03_pairs=98,resource_executions=120,
                exposure_configurations=40,alarm_points=1674,figures_generated=0 if a.verify_only else 4,
                scope='CSV/statistics verification only; no training, inference or final manuscript asset verification')
    (O/'REPRODUCTION_CHECK.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


def export(fig,stem):
    for ext in ['pdf','svg','png']:fig.savefig(str(stem)+'.'+ext,dpi=600,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':main()
