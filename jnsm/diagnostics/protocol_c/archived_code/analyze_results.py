"""Verify and report the isolated six-run Rbot protocol without model selection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean,median,stdev

import numpy as np
from sklearn.metrics import f1_score


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def rows(p):return list(csv.DictReader(Path(p).open()))
def write(p,rs):
 with Path(p).open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)


def independently_select(y,p):
 # Direct cumulative counts over score groups, independent of sklearn's ROC
 # implementation used in training. Include the no-alarm sentinel and use >=.
 s=p[:,1:].astype(np.float64).sum(1);order=np.argsort(-s,kind='stable');sy=y[order];ss=s[order]
 ends=np.r_[np.flatnonzero(np.diff(ss)!=0),len(ss)-1]
 tp=np.r_[0,np.cumsum(sy!=0)[ends]];fp=np.r_[0,np.cumsum(sy==0)[ends]]
 thresholds=np.r_[float(ss[0])+1,ss[ends]];eligible=np.flatnonzero(fp/(y==0).sum()<=.01)
 best=eligible[tp[eligible]==tp[eligible].max()];best=best[fp[best]==fp[best].min()]
 return float(thresholds[best[0]])


def main(out):
 plan=read(out/'FROZEN_PLAN.json');assert read(out/'TEST_COMPLETE.json')['six_runs_complete']
 for p,h in {**plan['artifact_hashes'],**plan['code_hashes']}.items():assert sha(out/p)==h
 tests={}
 for split in ['val','test']:
  with np.load(out/'data'/f'{split}.npz') as z:tests[split]={k:z[k] for k in z.files}
 checks=[]
 for seed in [42,43,123]:
  for arm in ['front','late']:
   run=out/'runs'/arm/f'seed_{seed}';records=read(run/'client_round_records.json')
   for stage in [1,2,3]:
    saved=read(run/f'task_{stage}/test.json');v=read(run/f'task_{stage}/validation.json')
    for split,filename in [('val','validation_predictions.npz'),('test','test_predictions.npz')]:
     with np.load(run/f'task_{stage}/{filename}') as z:a={k:z[k] for k in z.files}
     data=tests[split];mask=data['task']<=stage
     assert np.array_equal(a['sample_id'],data['sample_id'][mask]);assert np.array_equal(a['y'],data['y'][mask]);assert len(set(a['sample_id']))==len(a['y'])
     assert np.isfinite(a['p']).all() and np.allclose(a['p'].sum(1),1,atol=1e-6)
     logits=a['logits'].astype(np.float64);exp=np.exp(logits-logits.max(1,keepdims=True));soft=exp/exp.sum(1,keepdims=True)
     assert np.allclose(soft,a['p'],atol=1e-7)
     if split=='val':
      t=independently_select(a['y'],a['p']);assert t==v['threshold'],(arm,seed,stage,t,v['threshold'])
     else:
      f1=100*float(f1_score(a['y'],a['p'].argmax(1),labels=[0,1],average='macro',zero_division=0));assert abs(f1-saved['macro_f1_percent'])<1e-10
      attack=a['y']!=0;alarm=a['p'][:,1:].astype(np.float64).sum(1)>=v['threshold']
      c={'TP':int((attack&alarm).sum()),'FP':int((~attack&alarm).sum()),'TN':int((~attack&~alarm).sum()),'FN':int((attack&~alarm).sum())}
      assert all(c[k]==saved['alarm'][k] for k in c)
      assert np.array_equal(alarm,a['alarm'])
    duplex=sum(r['upload_bytes']+r['download_bytes'] for r in records if r['task']<=stage)
    assert duplex==v['cumulative_duplex_bytes'] and duplex<=plan['cap_bytes']
    checks.append(dict(arm=arm,seed=seed,stage=stage,validation_threshold_verified=True,
       test_labels_ids_probabilities_verified=True,classification_and_alarm_verified=True,cumulative_bytes=duplex))
 write(out/'verification_per_stage.csv',checks)
 values=rows(out/'main_per_seed.csv');pairs=rows(out/'paired_differences.csv');fixed=rows(out/'fixed_task_results.csv')
 summary=[]
 metrics=[k for k in values[0] if k not in ['arm','schedule','seed']]
 for arm in ['front','late']:
  rr=[r for r in values if r['arm']==arm]
  for k in metrics:
   a=[float(r[k]) for r in rr];summary.append(dict(arm=arm,metric=k,n=3,mean=mean(a),sample_sd=stdev(a),median=median(a)))
 write(out/'summary.csv',summary)
 paired_summary=[]
 for k in pairs[0]:
  if k in ['seed','direction']:continue
  a=[float(r[k]) for r in pairs];paired_summary.append(dict(metric=k,direction='9/5/5 minus5/7/7',
      n=3,mean=mean(a),median=median(a),sample_sd=stdev(a),positive_seeds=sum(v>0 for v in a),negative_seeds=sum(v<0 for v in a)))
 write(out/'paired_summary.csv',paired_summary)
 # No threshold is changed based on these summaries.
 avg=lambda arm,k:next(r['mean'] for r in summary if r['arm']==arm and r['metric']==k)
 pm=lambda k:next(r['mean'] for r in paired_summary if r['metric']=='delta_'+k)
 title='初期获取—终点取舍' if pm('task1_macro_f1_percent')>0 and pm('final_pooled_f1_percent')<0 else '初期收益及其边界' if pm('task1_macro_f1_percent')>0 else '未复现一致的初期收益'
 table=['| 日程 | Task1 F1/% | Task1 Rbot正确召回/% | Task1告警TPR/FPR/% | Task2获取F1/% | 最终pooled F1/% | Task1/全程MiB |','|---|---:|---:|---|---:|---:|---|']
 for arm,schedule in [('front','9/5/5'),('late','5/7/7')]:
  table.append(f"| {schedule} | {avg(arm,'task1_macro_f1_percent'):.3f} | {avg(arm,'task1_rbot_correct_recall_percent'):.3f} | {avg(arm,'task1_alarm_TPR_percent'):.3f}/{avg(arm,'task1_alarm_FPR_percent'):.3f} | {avg(arm,'task2_acquisition_f1_percent'):.3f} | {avg(arm,'final_pooled_f1_percent'):.3f} | {avg(arm,'task1_duplex_bytes')/2**20:.4f}/{avg(arm,'full_duplex_bytes')/2**20:.4f} |")
 detail=['| seed | ΔTask1 F1/pp | Δ初期告警TPR/pp | Δ初期FPR/pp | Δ终点F1/pp | Δ完整字节 |','|---|---:|---:|---:|---:|---:|']
 for r in pairs:
  detail.append('| '+r['seed']+' | '+' | '.join(f"{float(r[k]):+.3f}" for k in ['delta_task1_macro_f1_percent','delta_task1_alarm_TPR_percent','delta_task1_alarm_FPR_percent','delta_final_pooled_f1_percent'])+f" | {int(r['delta_full_duplex_bytes']):+d} |")
 report=f'''# 独立Rbot协议：六次调度训练与测试

六次完整训练、六次终点评价、十八个阶段验证/测试评价均完成。新输出全部位于本目录；旧CIC/DoH/USTC结果没有修改。

## 协议和范围

用户明确同意采用BENIGN/Rbot二分类。训练capture44、验证45、测试51；三者公布的Argus和ra有效配置匹配。capture42仍未通过原三类协议验收，本轮未使用。样本标签为指定From-Normal/From-Botnet前缀；不是完整流量人口或逐流独立攻击认证。客户端在同训练capture内模拟，不是独立站点。

四维输入Dur/TotPkts/TotBytes/SrcBytes；模型width48、18,198参数，全更新。每类按时间排序后分三段，再按固定输入身份哈希取样。各类时间段可能交叠：这是重复类别的分层时间任务，不是严格时间前推部署，不包含新攻击类别引入。训练3600、验证1200、测试3000条。Task1/train拟合signed-log与标准化。所有7800条选中记录已用独立CSV读取器回读；无跨split标准化输入重复、无标准化标签冲突。

三seed42/43/123，日程9/5/5与5/7/7，AdamW学习率0.001737670720958496、batch64、local_epochs3、ER240/client及权重0.5。共同上限{plan['cap_bytes']:,}字节（{plan['cap_bytes']/2**20:.6f}MiB），按新模型重新核算。六个运行独立初始化，同seed前五轮模型与训练调用逐项核对一致。优化器每客户端轮次重建。所有运行使用CPU确定性训练；记录的耗时只用于执行追溯，不作为工程性能结论。

六次验证运行全部完成后才执行测试。攻击分数为float64概率求和；每检查点在已见验证任务上选经验FPR≤1%的最大TPR阈值，平手先低FPR、再高阈值，测试不重选。Task1验证正常200条，FPR分辨率0.5个百分点；Task1测试正常500条，分辨率0.2个百分点。终点验证正常600条、测试正常1500条。

## 结果

{chr(10).join(table)}

均值来自同一固定测试人口上的三个训练seed；样本SD见summary.csv，不能把三seed当成三个新来源。

{chr(10).join(detail)}

所有差值统一9/5/5减5/7/7。结果定位：{title}。初期F1均值差{pm('task1_macro_f1_percent'):+.3f}个百分点，告警TPR差{pm('task1_alarm_TPR_percent'):+.3f}个百分点，终点F1差{pm('final_pooled_f1_percent'):+.3f}个百分点。均值、中位数和逐seed方向全部保留，未因结果方向改变协议。

固定任务的36个逐seed单元见fixed_task_results.csv（每配置每seed六个已见任务单元）；逐阶段全部预测、logits、阈值及整数计数位于runs/。回放曝光和更新量见main_per_seed.csv及client_round_records.json。两个策略回放机会不同，比较完整策略，不能据此分离单独时点或回放量的因果贡献。

## 复现

```bash
python -B code/independent_schedule.py prepare --output <新的输出目录> --project-root <Paper4_FCL目录>
python -B code/independent_schedule.py train --output <新的输出目录> --device cpu
python -B code/independent_schedule.py test --output <新的输出目录>
python -B code/analyze_results.py --output <新的输出目录>
```

新输出目录的code/需先放置本轮脚本；prepare会保存模型源码。使用原Python3.9、torch2.1.2、numpy1.26.4、sklearn1.2.2。FROZEN_PLAN.json绑定训练前代码/数据、预算和规则。协议数据已用过，后续再调参或改数据必须另建开发版本，不能重新称作未使用确认性测试。

条件性回放量、旧类再现、本地协作、工程测量及双模态训练未触发。本实验不能认证旧双输入配对，也不能作为原六类协议的严格重复。
'''
 (out/'REPORT.md').write_text(report)
 save(out/'VERIFICATION.json',dict(status='PASS_SIX_RUNS_AND_RECONSTRUCTION',training_runs=6,
    seed_pairs=3,checkpoint_evaluations=18,fixed_task_cells=len(fixed),validation_thresholds_independently_verified=True,
    all_test_counts_verified=True,all_caps_satisfied=True,first5_pair_checks=read(out/'VALIDATION_COMPLETE.json')['paired_first5'],
    frozen_plan_sha256=sha(out/'FROZEN_PLAN.json'),test_complete_sha256=sha(out/'TEST_COMPLETE.json')))
 # Standard standalone publication artifacts, not an interactive deployment.
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(9,3.4))
 for ax,metric,label in [(axes[0],'macro_f1_percent','Fixed Task1 macro-F1 (%)'),(axes[1],'alarm_TPR_percent','Fixed Task1 alarm TPR (%)')]:
  for arm,name in [('front','9/5/5'),('late','5/7/7')]:
   means=[];sds=[]
   for stage in [1,2,3]:
    x=[float(r[metric]) for r in fixed if r['arm']==arm and int(r['checkpoint'])==stage and r['test_task']=='1']
    means.append(mean(x));sds.append(stdev(x))
   ax.errorbar([1,2,3],means,yerr=sds,marker='o',capsize=3,label=name)
  ax.set_xticks([1,2,3]);ax.set_xlabel('After training task');ax.set_ylabel(label);ax.legend();ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(out/'fixed_task1_trajectories.png',dpi=180);fig.savefig(out/'fixed_task1_trajectories.pdf');plt.close(fig)
 print(json.dumps(read(out/'VERIFICATION.json'),indent=2))


if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]);a=p.parse_args();main(a.output.resolve())
