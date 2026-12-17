"""Add memory-only continuations from each new reference Task-1 prefix."""
import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();O=a.output.resolve();D=O/'C02A_architecture';f=D/'code/run_method_suite.py';s=f.read_text()
# The architecture model hook remains unchanged; append a separate memory hook.
needle='    original=v4.build_model\n'
hook='''    if arm.get('memory_policy'):
        import torch, numpy as np
        original_client=v4.V4Client
        class PolicyClient(original_client):
            def store_replay(self,samples,label_map,model=None):
                task=1+getattr(self,'memory_update_task',0);self.memory_update_task=task
                new=[(torch.tensor(v4.normalize_stat_feature(r['stat_raw']),dtype=torch.float32),torch.tensor(v4.normalize_seq_feature(r['seq_feature']),dtype=torch.float32),label_map[r['label']]) for r in samples]
                pool=self.replay_buffer+new;policy=arm['memory_policy'];seed=arm['run_seed']
                rng=np.random.default_rng(int(hashlib.sha256(f'{seed}|{self.client_id}|{task}|{policy}'.encode()).hexdigest()[:16],16))
                if policy=='quota_random':
                    by={}
                    for item in pool:by.setdefault(item[2],[]).append(item)
                    q=max(1,240//max(1,len(by)));self.replay_buffer=[]
                    for values in by.values():self.replay_buffer.extend(values[i] for i in sorted(rng.choice(len(values),min(q,len(values)),replace=False)))
                    self.replay_buffer=self.replay_buffer[-240:]
                elif policy=='global_recent':self.replay_buffer=pool[-240:]
                elif policy=='global_random':self.replay_buffer=[pool[i] for i in sorted(rng.choice(len(pool),min(240,len(pool)),replace=False))]
                else:raise ValueError(policy)
                assert len(self.replay_buffer)==240,'Dry-run occupancy mismatch; block controlled training'
        v4.V4Client=PolicyClient
'''
assert hook not in s;s=s.replace(needle,hook+needle,1)
s=s.replace("    arm = ARMS[job['arm']]","    arm = dict(ARMS[job['arm']],run_seed=job['seed'])",1)
s=s.replace("job['arm'] in ('M1','M2','M3')","(job['arm'] in ('M1','M2','M3') or arm.get('memory_policy'))",1)
s=s.replace("\ndef read(p):","\nfor _arm,_policy in [('QRANDOM','quota_random'),('GRECENT','global_recent'),('GRANDOM','global_random')]:\n    ARMS[_arm]=dict(width=48,freeze=False,replay=True,memory_policy=_policy)\n\ndef read(p):",1)
f.write_text(s);jobs=json.loads((D/'selected_runs.json').read_text())
for seed in [42,43,123]:
 for arm in ['QRANDOM','GRECENT','GRANDOM']:
  j=dict(id=f'CIC_IDS_{arm}_5-5-5_s{seed}',dataset='CIC_IDS',arm=arm,seed=seed,schedule=[5,5,5],role='memory_control_continuation');jobs.append(j);d=D/'runs'/j['id'];d.mkdir(exist_ok=True);(d/'job.json').write_text(json.dumps(j,indent=2))
(D/'selected_runs.json').write_text(json.dumps(jobs,indent=2));(D/'code_manifest.json').write_text(json.dumps({str(f.relative_to(D/'code')):hashlib.sha256(f.read_bytes()).hexdigest() for f in (D/'code').rglob('*.py')},indent=2));print('Prepared 15 architecture runs + 9 memory continuations; M0 quota_recent reference reused')
