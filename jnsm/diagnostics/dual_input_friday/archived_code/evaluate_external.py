"""Frozen external-day inference: unseen attack labels are not forced into source classes."""
import argparse,csv,hashlib,json,pickle,sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_curve

def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def csvout(p,rows):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();O=a.output.resolve();D=O/'training';sys.path.insert(0,str(D/'code'));import run_method_suite as suite
 assert suite.read(D/'TEST_GATE.json')['status']=='OPEN'
 jobs=suite.read(D/'selected_runs.json');assert all((D/'runs'/j['id']/'training_result.json').exists() for j in jobs)
 suite.environment('CIC_IDS',suite.ARMS['M0'],[5,5,5]);import run_federated_cl_v4 as v4
 torch.set_num_threads(2);assert torch.cuda.is_available();device=torch.device('cuda:0');m=suite.read(O/'data/manifest.json');assert suite.sha(m['external_path'])==m['external_sha256']
 source=pickle.load(open(m['data_path'],'rb'));external=pickle.load(open(m['external_path'],'rb'));labels={x:i for i,x in enumerate(m['taxonomy'])};normal=labels['BENIGN'];extlabels=np.asarray([s['label'] for s in external]);extinput=[dict(s,label='BENIGN') for s in external] # dummy loader labels only; real labels saved separately
 with (O/'data/external_sample_manifest.csv').open() as f:ids=np.asarray([r['sample_id'] for r in csv.DictReader(f)])
 original=v4.build_model;results=[]
 def infer(model,samples):
  logits=[];ys=[]
  with torch.no_grad():
   for stat,seq,y in v4.make_loader(samples,labels,64,True,False):logits.append(model(stat.to(device),seq.to(device)).cpu());ys.append(y)
  l=torch.cat(logits).numpy();z=l.astype(np.float64);z-=z.max(1,keepdims=True);prob=np.exp(z);prob/=prob.sum(1,keepdims=True);return np.concatenate(ys),l,prob
 for j in jobs:
  run=D/'runs'/j['id'];v4.build_model=original;suite.model_setup(v4,suite.ARMS[j['arm']]);args=v4.V4Args();args.hidden_dim=48;model=v4.build_model(args,labels,[1]*len(labels),v4.component_flags(),device);rows=[]
  for stage in [1,2,3]:
   model.load_state_dict(torch.load(run/f'task_checkpoints/task_{stage}.pth',map_location=device));model.eval();val=[];vid=[]
   for t in range(stage):
    for c in range(3):
     ss=v4._split(source,c,t,'val');val.extend(ss);vid.extend(f'Client_{chr(65+c)}/Task_{t+1}/val/{i}' for i in range(len(ss)))
   yv,lv,pv=infer(model,val);_,le,pe=infer(model,extinput);sv=pv[:,1:].sum(1);se=pe[:,1:].sum(1)
   np.savez_compressed(run/f'external_stage{stage}.npz',id=ids,true_label=extlabels,logits=le,probabilities=pe,attack_score=se,predicted_source_class=np.asarray(m['taxonomy'])[pe.argmax(1)])
   np.savez_compressed(run/f'external_calibration_stage{stage}.npz',id=np.asarray(vid),y=yv,logits=lv,probabilities=pv,attack_score=sv)
   fp,tp,th=roc_curve(yv!=normal,sv,drop_intermediate=False);th[0]=np.inf
   for cap in [.01,.001]:
    k=min(np.flatnonzero(fp<=cap),key=lambda i:(-tp[i],fp[i],-th[i]));threshold=th[k];pred=se>=threshold;vp=sv>=threshold;vb=yv!=normal
    base=dict(run_id=j['id'],method=j['arm'],seed=j['seed'],stage=stage,target_fpr=cap,threshold=float(threshold) if np.isfinite(threshold) else None,threshold_positive_infinity=bool(np.isposinf(threshold)),val_TP=int((vp&vb).sum()),val_FP=int((vp&~vb).sum()),val_TN=int((~vp&~vb).sum()),val_FN=int((~vp&vb).sum()),val_tpr=float(tp[k]),val_fpr=float(fp[k]))
    for name in ['pooled','BENIGN','DDoS','PortScan']:
     mask=np.ones(len(extlabels),dtype=bool) if name=='pooled' else extlabels==name;b=extlabels[mask]!='BENIGN';p=pred[mask];TP=int((p&b).sum());FP=int((p&~b).sum());TN=int((~p&~b).sum());FN=int((~p&b).sum());rows.append(dict(base,population=name,support=int(mask.sum()),TP=TP,FP=FP,TN=TN,FN=FN,test_tpr=TP/(TP+FN) if TP+FN else None,test_fpr=FP/(FP+TN) if FP+TN else None))
  csvout(run/'external_alarm_counts.csv',rows);save(run/'external_evaluation.json',dict(job=j,score='float64 softmax attack mass; all three source attack classes',closed_set_external_f1_reported=False,rows=rows));results.extend(rows)
 csvout(O/'EXTERNAL_ALARM_COUNTS.csv',results)
 # Absolute means and sample SD; three training seeds are not three independent captures.
 summary=[]
 for method in ['M0','M4']:
  for stage in [1,2,3]:
   for cap in [.01,.001]:
    for population in ['pooled','BENIGN','DDoS','PortScan']:
     rr=[r for r in results if r['method']==method and r['stage']==stage and r['target_fpr']==cap and r['population']==population]
     for metric in ['test_tpr','test_fpr']:
      vals=[r[metric]*100 for r in rr if r[metric] is not None]
      if vals:summary.append(dict(method=method,stage=stage,target_fpr=cap,population=population,metric=metric,n=len(vals),mean_percent=float(np.mean(vals)),sample_sd_pp=float(np.std(vals,ddof=1))))
 csvout(O/'EXTERNAL_SUMMARY.csv',summary)
 paired=[]
 for a0 in [r for r in results if r['method']=='M0']:
  b0=next(r for r in results if r['method']=='M4' and all(r[k]==a0[k] for k in ['seed','stage','target_fpr','population']))
  for metric in ['test_tpr','test_fpr']:
   if a0[metric] is not None:paired.append(dict(seed=a0['seed'],stage=a0['stage'],target_fpr=a0['target_fpr'],population=a0['population'],metric=metric,M0_minus_M4_pp=100*(a0[metric]-b0[metric])))
 csvout(O/'EXTERNAL_PAIRED_DIFFERENCES.csv',paired)
 source_rows=[];batchchecks=[]
 for seed in [42,43,123]:
  records={}
  for method in ['M0','M4']:
   run=D/'runs'/f'CIC_IDS_{method}_5-5-5_s{seed}';r=suite.read(run/'training_result.json');e=suite.read(run/'evaluation.json');records[method]=suite.read(run/'client_records.json');source_rows.append(dict(method=method,seed=seed,source_final_pooled_f1_percent=e['final_pooled_f1_percent'],source_final_task_average_f1_percent=e['final_task_average_f1_percent'],duplex_bytes=r['duplex_bytes'],task1_bytes=r['task1_bytes'],parameters=r['parameter_count'],gpu=r['gpu']))
  for metric in ['current_batches_sha256','replay_batches_sha256']:
   equal=[r[metric] for r in records['M0']]==[r[metric] for r in records['M4']];batchchecks.append(dict(seed=seed,metric=metric,equal=equal))
 csvout(O/'SOURCE_AND_COMMUNICATION_PER_SEED.csv',source_rows);save(O/'PAIRED_BATCH_CHECKS.json',batchchecks)
 save(O/'STATUS.json',dict(status='COMPLETE',training_complete=6,source_evaluation_complete=6,external_evaluation_complete=6,independent_untouched_confirmation=False,scope='working-day holdout with joint date and unseen-attack shift'))
 print('All six external evaluations complete',flush=True)
if __name__=='__main__':main()
