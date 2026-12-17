"""Check actual input/replay hashes and exposure for completed C02 runs."""
import argparse,json,csv
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();O=a.output.resolve();D=O/'C02A_architecture';jobs=json.loads((D/'selected_runs.json').read_text());checks=[];exposure=[]
for seed in [42,43,123]:
 ref=json.loads((D/'runs'/f'CIC_IDS_M0_5-5-5_s{seed}'/'client_records.json').read_text())
 for j in [j for j in jobs if j['seed']==seed]:
  run=D/'runs'/j['id'];rr=json.loads((run/'client_records.json').read_text());assert len(rr)==len(ref)==45
  architecture=j['arm'] in ['M0','NO_SE','NO_LN1','NO_CORRECTION','NO_LN2'];current=all(r['current_batches_sha256']==s['current_batches_sha256'] for r,s in zip(rr,ref));replay=all(r['replay_batches_sha256']==s['replay_batches_sha256'] for r,s in zip(rr,ref));assert current
  if architecture:assert replay
  fields=['optimizer_updates','current_sample_presentations','replay_samples'];sums={k:sum(r[k] for r in rr) for k in fields};assert all(sums[k]==sum(r[k] for r in ref) for k in fields)
  checks.append(dict(arm=j['arm'],seed=seed,calls=45,current_batches_match=True,replay_batches_match=replay,replay_matching_required=architecture,exposure_matched=True));exposure.append(dict(arm=j['arm'],seed=seed,**sums))
for name,rows in [('C02_ACTUAL_BATCH_MATCHING.csv',checks),('C02_ACTUAL_EXPOSURES.csv',exposure)]:
 with (O/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rows=list(csv.DictReader((O/'C02_FINAL_PER_SEED.csv').open()));index={(r['arm'],int(r['seed'])):r for r in rows};pairs=[]
for description,left,right in [('SE marginal in full M0','M0','NO_SE'),('first LN marginal','M0','NO_LN1'),('bottleneck correction marginal','M0','NO_CORRECTION'),('second LN marginal','M0','NO_LN2'),('quota under recent retention','M0','GRECENT'),('quota under random retention','QRANDOM','GRANDOM'),('recent vs random with quota','M0','QRANDOM'),('recent vs random without quota','GRECENT','GRANDOM')]:
 for metric in ['pooled_f1_percent','task2_acquisition','task3_acquisition','final_task1','final_task2']:
  vals=[float(index[left,seed][metric])-float(index[right,seed][metric]) for seed in [42,43,123]];pairs.append(dict(comparison=description,left=left,right=right,metric=metric,seed42=vals[0],seed43=vals[1],seed123=vals[2],mean=float(np.mean(vals)),sample_SD=float(np.std(vals,ddof=1)),median=float(np.median(vals)),positive_seeds=sum(v>0 for v in vals)))
with (O/'C02_DESCRIPTIVE_PAIRED_EFFECTS.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
(O/'C02_ACTUAL_CONTROL_VERIFICATION.json').write_text(json.dumps(dict(status='PASS',runs=len(checks),training_calls=24*45,current_batch_hashes_matched_all=True,architecture_replay_hashes_matched=True,exposure_matched=True,cache_policy_replay_identities_allowed_to_differ=True,inferential_statistics_performed=False),indent=2));print('C02 actual control verification PASS')
