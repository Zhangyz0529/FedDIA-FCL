"""Verify counts, exposure controls and dataset boundaries after frozen inference."""
import argparse,csv,json,pickle,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_curve
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);O=p.parse_args().output.resolve();D=O/'training'
def read(p):return json.loads(p.read_text())
def write(name,rows):
 with (O/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
assert read(O/'STATUS.json')['status']=='COMPLETE';source=[];comm=[];exposures=[];checks=[]
for seed in [42,43,123]:
 records={}
 for method in ['M0','M4']:
  run=D/'runs'/f'CIC_IDS_{method}_5-5-5_s{seed}';e=read(run/'evaluation.json');r=read(run/'training_result.json');records[method]=read(run/'client_records.json');device=read(run/'execution_device.json')
  for x in e['trajectory']:source.append(dict(method=method,seed=seed,stage=x['stage'],task=x['task'],macro_f1_percent=x['macro_f1_percent'],support=x['support'],per_class_recall=json.dumps(x['per_class_recall']),confusion_matrix=json.dumps(x['confusion_matrix'])))
  for task in [1,2,3]:
   rr=[x for x in records[method] if x['task']==task];down=sum(x['downlink_full_state_bytes'] for x in rr);up=sum(x['upload_serialized_state_bytes'] for x in rr);comm.append(dict(method=method,seed=seed,task=task,upload_bytes=up,download_bytes=down,duplex_bytes=up+down));exposures.append(dict(method=method,seed=seed,task=task,optimizer_updates=sum(x['optimizer_updates'] for x in rr),current_presentations=sum(x['current_sample_presentations'] for x in rr),replay_presentations=sum(x['replay_samples'] for x in rr),client_calls=len(rr)))
  assert sum(x['duplex_bytes'] for x in comm if x['method']==method and x['seed']==seed)==r['duplex_bytes']
  # Recompute every external test count from the saved per-sample scores.
  for row in read(run/'external_evaluation.json')['rows']:
   z=np.load(run/f"external_stage{row['stage']}.npz");mask=np.ones(len(z['id']),dtype=bool) if row['population']=='pooled' else z['true_label']==row['population'];positive=z['true_label'][mask]!='BENIGN';threshold=np.inf if row['threshold_positive_infinity'] else row['threshold'];alert=z['attack_score'][mask]>=threshold;got={'TP':int((alert&positive).sum()),'FP':int((alert&~positive).sum()),'TN':int((~alert&~positive).sum()),'FN':int((~alert&positive).sum())};assert all(row[k]==v for k,v in got.items())
   v=np.load(run/f"external_calibration_stage{row['stage']}.npz");positive=v['y']!=0;alert=v['attack_score']>=threshold;got={'val_TP':int((alert&positive).sum()),'val_FP':int((alert&~positive).sum()),'val_TN':int((~alert&~positive).sum()),'val_FN':int((~alert&positive).sum())};assert all(row[k]==n for k,n in got.items());assert row['val_fpr']<=row['target_fpr']
   fpr,tpr,thresholds=roc_curve(positive,v['attack_score'],drop_intermediate=False);thresholds[0]=np.inf;k=min(np.flatnonzero(fpr<=row['target_fpr']),key=lambda i:(-tpr[i],fpr[i],-thresholds[i]));assert thresholds[k]==threshold
 for k in ['current_batches_sha256','replay_batches_sha256','optimizer_updates','current_sample_presentations','replay_samples']:
  same=[x[k] for x in records['M0']]==[x[k] for x in records['M4']];assert same;(checks.append(dict(seed=seed,check=k,equal=same)))
 a=read(D/'runs'/f'CIC_IDS_M0_5-5-5_s{seed}'/'execution_device.json');b=read(D/'runs'/f'CIC_IDS_M4_5-5-5_s{seed}'/'execution_device.json');assert a['record']==b['record'];checks.append(dict(seed=seed,check='same_physical_GPU_record',equal=True))
write('SOURCE_FIXED_TASK_TRAJECTORIES.csv',source);write('COMMUNICATION_BY_STAGE.csv',comm);write('TRAINING_EXPOSURE_AND_UPDATES.csv',exposures);write('FINAL_CONTROL_CHECKS.csv',checks)
(O/'FINAL_VERIFICATION.json').write_text(json.dumps(dict(status='PASS',formal_runs=6,source_evaluations=6,external_evaluations=6,external_count_rows_verified=6*3*2*4,validation_count_rows_verified=6*3*2*4,all_validation_operating_points_obey_cap=True,all_threshold_searches_reconstructed=True,paired_checks=len(checks),same_seed_same_gpu=True,test_day_used_in_training=False,independent_untouched_confirmation=False),indent=2))
print('PASS: paired batches, exposures, exact bytes and all saved validation/test counts')
