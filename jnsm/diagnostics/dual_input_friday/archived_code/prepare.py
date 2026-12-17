"""Freeze and export paired session inputs for the CIC working-day holdout.
No performance-based sampling. Accepted raw arrays are reused, not standardized PKLs.
"""
import argparse,csv,hashlib,heapq,json,pickle,shutil,collections
from pathlib import Path
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

def h(s):return int(hashlib.sha256(s.encode()).hexdigest(),16)
def sha(p):
 d=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):d.update(b)
 return d.hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def main():
 p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();P=a.project.resolve();O=a.output.resolve();D=O/'data';D.mkdir(exist_ok=True)
 if (D/'manifest.json').exists():raise RuntimeError('Already exported: do not overwrite a frozen population')
 R=P.parent/'R1_5_task_role_partitions_v1/partitions/CIC_IDS';old=P/'supplementary_data/session_retraining_20261205_v1/core/code'
 protocol=dict(status='FROZEN_BEFORE_NEW_MODEL_PERFORMANCE',source_days=['Tuesday','Wednesday'],external_day='Friday',source_taxonomy=['BENIGN','FTP-Patator','SSH-Patator','DoS'],unknown_external_attacks=['DDoS','PortScan'],tasks=['BENIGN+FTP-Patator','BENIGN+SSH-Patator','BENIGN+DoS'],clients=3,schedule=[5,5,5],seeds=[42,43,123],methods=['M0','M4'],per_client_task_class={'train':600,'val':150,'test':150},source_group_split='sha256(dayholdout-v1|split_group_id) modulo100: <70 train,<85 val,else source test',assignment='disjoint sample-id hashes select client and (for benign only) task; smallest retain hashes per cell',external_sampling='smallest external-sample-id hashes, at most3000 per BENIGN/DDoS/PortScan class',cross_day_groups='exclude every connected split_group_id spanning more than one day',scaler='Task1 source train only, frozen',selection='fixed final checkpoint; no hyperparameter or schedule selection',alarm='float64 softmax, attack mass; source cumulative task validation only; ROC all distinct candidates + positive infinity; maxTPR then minFPR then largest threshold, inclusive >=; targets1% and0.1%',test_gate='all six training runs complete before source-test and Friday inference',history='Previously studied sources; new run-level day isolation, NOT untouched independent confirmation',primary='Friday per-attack TPR and benign FPR; source multiclass F1 separately; no closed-set Friday multiclass success claim',training_settings='archived shared AdamW settings, batch64/local_epochs3/ER240/weight0.5',sample_unit='accepted CSV-matched observed-session window; inherited accepted source policy, not application-session authentication')
 save(O/'PROTOCOL.json',protocol)
 C=O/'training/code'
 shutil.copytree(old,C,ignore=shutil.ignore_patterns('__pycache__','result'),dirs_exist_ok=False)
 csv.field_size_limit(2**30);groupdays={};counts=collections.Counter()
 with (R/'group_components.csv').open() as f:
  for row in csv.DictReader(f):
   day=next((d for d in ['Monday','Tuesday','Wednesday','Thursday','Friday'] if d in row['csv_path']),None)
   groupdays.setdefault(row['split_group_id'],set()).add(day);counts[day,row['label']]+=1
 conflicts={g for g,days in groupdays.items() if len(days)>1}
 heaps={};quotas={}
 for c in range(3):
  for t,attack in enumerate(protocol['source_taxonomy'][1:],1):
   for s,n in protocol['per_client_task_class'].items():
    for label in ['BENIGN',attack]:quotas[c,t,s,label]=n;heaps[c,t,s,label]=[]
 ext={label:[] for label in ['BENIGN','DDoS','PortScan']};available=collections.Counter();rejected=0
 with (R/'group_components.csv').open() as f:
  for i,row in enumerate(csv.DictReader(f)):
   if row['split_group_id'] in conflicts:rejected+=1;continue
   day=next(d for d in ['Monday','Tuesday','Wednesday','Thursday','Friday'] if d in row['csv_path']);label=row['label'];sid=row['sample_id']
   if day=='Friday' and label in ext:
    key=label;heap=ext[key];n=3000;rank=h('external|'+sid);available['Friday/'+label]+=1
   elif day in protocol['source_days'] and label in protocol['source_taxonomy']:
    num=h('dayholdout-v1|'+row['split_group_id'])%100;s='train' if num<70 else 'val' if num<85 else 'test';c=h('client|'+sid)%3;t=1+h('task|'+sid)%3 if label=='BENIGN' else protocol['source_taxonomy'].index(label);key=(c,t,s,label);heap=heaps[key];n=quotas[key];rank=h('retain|'+sid);available[str(key)]+=1
   else:continue
   item=(-rank,i,row)
   if len(heap)<n:heapq.heappush(heap,item)
   elif rank < -heap[0][0]:heapq.heapreplace(heap,item)
 shortage={str(k):{'required':quotas[k],'available':len(v)} for k,v in heaps.items() if len(v)<quotas[k]}
 save(D/'SUPPORT_GATE.json',dict(status='BLOCKED' if shortage else 'PASS',shortages=shortage,eligible_counts=dict(available),excluded_cross_day_groups=len(conflicts),excluded_records=rejected,raw_accepted_support=[dict(day=d,label=l,n=n) for (d,l),n in counts.items()]))
 if shortage:raise RuntimeError(shortage)
 selected=[(cell,i,row) for cell,heap in sorted(heaps.items()) for _,i,row in sorted(heap,reverse=True)];external=[(label,i,row) for label,heap in ext.items() for _,i,row in sorted(heap,reverse=True)]
 units={'train':[],'val':[],'test':[],'external':[]}
 for cell,i,row in selected:units[cell[2]].append(row)
 units['external']=[r for _,_,r in external];checks={}
 for field in ['sample_id','session_id','source_group_id','split_group_id','content_hash','raw_record_hash']:
  for ai,a0 in enumerate(units):
   for b0 in list(units)[ai+1:]:
    overlap={r[field] for r in units[a0]}&{r[field] for r in units[b0]};checks[field+':'+a0+'-'+b0]=len(overlap)
    if overlap:raise RuntimeError(('Isolation failed',field,a0,b0,len(overlap)))
 stat=np.load(R/'stat_raw.npy',mmap_mode='r');seq=np.load(R/'sequence.npy',mmap_mode='r');fit=np.array([i for cell,i,row in selected if cell[1]==1 and cell[2]=='train']);scaler=StandardScaler().fit(np.asarray(stat[fit]));joblib.dump(scaler,D/'scaler.joblib');np.save(D/'scaler_fit_source_indices.npy',fit)
 data={f'Client_{chr(65+c)}':{f'Task_{t}':{s:[] for s in ['train','val','test']} for t in range(1,4)} for c in range(3)};provenance=[]
 def sample(i,row):
  raw=np.asarray(stat[i],dtype='<f4');q=np.asarray(seq[i],dtype=np.uint8)
  assert hashlib.sha256(raw.tobytes()+q.tobytes()).hexdigest()==row['content_hash']
  return dict(stat_raw=scaler.transform(raw[None])[0].astype(np.float32),seq_feature=q.astype(np.float32),label=row['label'])
 for (c,t,s,label),i,row in selected:
  records=data[f'Client_{chr(65+c)}'][f'Task_{t}'][s];provenance.append(dict(row,client=c,task=t,split=s,position=len(records),source_array_index=i));records.append(sample(i,row))
 ex=[];exmeta=[]
 for label,i,row in external:exmeta.append(dict(row,split='external',position=len(ex),source_array_index=i));ex.append(sample(i,row))
 for name,rows in [('sample_manifest.csv',provenance),('external_sample_manifest.csv',exmeta)]:
  with (D/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 for name,content in [('dataset.pkl',data),('external.pkl',ex)]:
  with (D/name).open('wb') as f:pickle.dump(content,f,protocol=4)
 save(D/'ISOLATION_GATE.json',dict(status='PASS',cross_split_intersections=checks,all_selected_pair_hashes_verified=len(selected)+len(ex),external_day_absent_from_training_validation_scaler=True,previous_development_use=True))
 manifest=dict(dataset='CIC_IDS',data_path=str(D/'dataset.pkl'),data_sha256=sha(D/'dataset.pkl'),taxonomy=protocol['source_taxonomy'],normal_label='BENIGN',samples=len(selected),external_samples=len(ex),external_path=str(D/'external.pkl'),external_sha256=sha(D/'external.pkl'),source_root=str(R),source_files={name:sha(R/name) for name in ['group_components.csv','stat_raw.npy','sequence.npy','PARTITION_GATE.json']},stat_dim=stat.shape[1],sequence_dim=seq.shape[1],development_status=protocol['history'])
 save(D/'manifest.json',manifest);save(O/'training/data_manifests.json',{'CIC_IDS':manifest})
 jobs=[]
 for seed in protocol['seeds']:
  for arm in protocol['methods']:
   j=dict(id=f'CIC_IDS_{arm}_5-5-5_s{seed}',dataset='CIC_IDS',arm=arm,seed=seed,schedule=[5,5,5],role='fixed_day_holdout');run=O/'training/runs'/j['id'];run.mkdir(parents=True);save(run/'job.json',j);jobs.append(j)
 save(O/'training/selected_runs.json',jobs);save(O/'training/code_manifest.json',{str(f.relative_to(C)):sha(f) for f in C.rglob('*.py')});save(O/'STATUS.json',dict(status='DATA_READY_TRAINING_NOT_STARTED',formal_runs=6,training_complete=0,external_test_executed=False));print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
