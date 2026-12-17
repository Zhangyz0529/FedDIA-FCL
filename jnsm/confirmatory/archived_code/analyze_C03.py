"""Final-only analysis of the frozen three-test family; no interim testing."""
import argparse,json,csv
from pathlib import Path
import numpy as np
from scipy.stats import t
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();O=a.output.resolve();plan=json.loads((O/'C03_FROZEN_CONFIRMATORY_PLAN.json').read_text());groups=json.loads((O/'C03_confirmatory/GROUPS.json').read_text());records=[];paired={k:[] for k in plan['fresh_seeds']}
for g in groups:
 vals=[]
 for j in g['jobs']:
  run=O/'C03_confirmatory'/j['namespace']/'runs'/j['id'];e=json.loads((run/'evaluation.json').read_text());train=json.loads((run/'training_result.json').read_text());value=e['final_pooled_f1_percent'];vals.append(value);records.append(dict(question=g['question'],seed=g['seed'],namespace=j['namespace'],run=j['id'],pooled_f1_percent=value,duplex_bytes=train['duplex_bytes'],GPU=train.get('gpu',json.loads((run/'execution_device.json').read_text())['GPU_name'] if (run/'execution_device.json').exists() else 'not_recorded_in_original_external_result')))
 effect=vals[0]-vals[1] if len(vals)==2 else (vals[0]-vals[1])-(vals[2]-vals[3]);paired[g['question']].append(dict(seed=g['seed'],effect_pp=effect))
for q,rr in paired.items():assert len(rr)==len(plan['fresh_seeds'][q])
alpha=plan['per_test_alpha'];tests=[]
for q,rr in paired.items():
 x=np.array([r['effect_pp'] for r in rr]);n=len(x);mean=float(x.mean());sd=float(x.std(ddof=1));se=sd/np.sqrt(n);assert se>0,'t inference undefined at zero variance; require explicit analysis amendment'
 if q=='equivalence':
  crit=t.ppf(1-alpha,n-1);raw=max(float(t.sf((mean+1)/se,n-1)),float(t.cdf((mean-1)/se,n-1)));lo,hi=mean-crit*se,mean+crit*se;supports=lo>-1 and hi<1;claim='mean equivalence within[-1,+1]pp'
 else:
  crit=t.ppf(1-alpha/2,n-1);raw=float(2*t.sf(abs(mean/se),n-1));lo,hi=mean-crit*se,mean+crit*se;supports=lo>0;claim='positive mean effect; not universal per-seed/capture stability'
 tests.append(dict(question=q,n=n,mean_pp=mean,sample_SD_pp=sd,positive_seeds=int((x>0).sum()),CI_low_pp=float(lo),CI_high_pp=float(hi),CI_level=1-(2*alpha if q=='equivalence' else alpha),raw_p=raw,Bonferroni_p=min(1,3*raw),claim=claim,supports_prespecified_claim=bool(supports)))
for name,rr in [('C03_FINAL_PER_RUN.csv',records),('C03_FINAL_INFERENCE.csv',tests)]:
 with (O/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
(O/'C03_FINAL_PAIRED_EFFECTS.json').write_text(json.dumps(paired,indent=2));print(json.dumps(tests,indent=2))
