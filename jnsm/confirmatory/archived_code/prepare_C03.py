"""Prepare user-confirmed inference family; amend seed range before execution."""
import argparse,json,hashlib,shutil
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();P=a.project.resolve();O=a.output.resolve();S=P/'supplementary_data';f=O/'C03_FROZEN_CONFIRMATORY_PLAN.json';plan=json.loads(f.read_text())
if plan['fresh_seeds']['advantage'][0]>42949:
 old=f.read_bytes();(O/'C03_SEED_RANGE_INITIAL_NOT_EXECUTED.json').write_bytes(old)
 for key,base in [('advantage',6101),('equivalence',6201),('interaction',6301)]:plan['fresh_seeds'][key]=list(range(base,base+len(plan['fresh_seeds'][key])))
 (O/'C03_PRE_EXECUTION_SEED_AMENDMENT.json').write_text(json.dumps(dict(old_plan_sha256=hashlib.sha256(old).hexdigest(),reason='archived numpy seed formula seed*100000+offset must fit uint32; no C03 run started and no new outcome viewed',changes='610001+ ->6101+;620001+ ->6201+;630001+ ->6301+',other_design_unchanged=True),indent=2));f.write_text(json.dumps(plan,indent=2))
for ns,source in [('core','session_retraining_20261205_v1/core'),('external','session_retraining_20261205_v1/recent_externals')]:
 D=O/'C03_confirmatory'/ns;D.mkdir(parents=True,exist_ok=True)
 if not (D/'code').exists():shutil.copytree(S/source/'code',D/'code',ignore=shutil.ignore_patterns('__pycache__','result'))
 (D/'data_manifests.json').write_text((S/source/'data_manifests.json').read_text())
 if ns=='external':
  # Only FedCLASS is scheduled; no flow or third-party runtime needed by it.
  (D/'vendor').mkdir(exist_ok=True);(D/'vendor_manifest.json').write_text('{}')
 (D/'code_manifest.json').write_text(json.dumps({str(p.relative_to(D/'code')):hashlib.sha256(p.read_bytes()).hexdigest() for p in (D/'code').rglob('*.py')},indent=2))
groups=[];alljobs={'core':[],'external':[]}
def job(ns,question,arm,seed,schedule):
 j=dict(id=f'CIC_IDS_{arm}_{"-".join(map(str,schedule))}_s{seed}',dataset='CIC_IDS',arm=arm,seed=seed,schedule=schedule,role='confirmatory_'+question)
 if arm=='FedCLASS':j['config']=dict(lr=.01,alpha=1.,T_old=5.,T_new=3.)
 if question=='advantage':j['cap_bytes']=37208796
 D=O/'C03_confirmatory'/ns;d=D/'runs'/j['id'];d.mkdir(parents=True,exist_ok=True);(d/'job.json').write_text(json.dumps(j,indent=2));alljobs[ns].append(j);return dict(namespace=ns,id=j['id'])
for question,seeds in plan['fresh_seeds'].items():
 for seed in seeds:
  if question=='advantage':jobs=[job('core',question,'M0',seed,[5,5,10]),job('external',question,'FedCLASS',seed,[5,5,10])]
  elif question=='equivalence':jobs=[job('core',question,'M0',seed,[9,5,5]),job('core',question,'M0',seed,[5,7,7])]
  else:jobs=[job('core',question,arm,seed,[5,5,5]) for arm in ['M0','M1','M2','M3']]
  groups.append(dict(question=question,seed=seed,jobs=jobs))
for ns,jobs in alljobs.items():(O/'C03_confirmatory'/ns/'selected_runs.json').write_text(json.dumps(jobs,indent=2))
(O/'C03_confirmatory/GROUPS.json').write_text(json.dumps(groups,indent=2));print('Prepared groups',len(groups),'executions',sum(len(g['jobs']) for g in groups))
