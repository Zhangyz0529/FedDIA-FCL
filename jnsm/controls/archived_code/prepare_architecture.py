"""Prepare paired ablations with identical full-model initialization before removal."""
import argparse,ast,csv,hashlib,json,shutil,sys,importlib.util
from pathlib import Path
import torch
p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();P=a.project.resolve();O=a.output.resolve();base=P/'supplementary_data/session_retraining_20261205_v1/core/code';D=O/'C02A_architecture';D.mkdir(exist_ok=True);code=D/'code'
if not code.exists():shutil.copytree(base,code,ignore=shutil.ignore_patterns('__pycache__','result'))
s=(base/'run_method_suite.py').read_text();start=s.index('def model_setup(');end=s.index('\ndef prepare(',start)
replacement='''def model_setup(v4, arm):
    # Build the complete reference first, so RNG draws and all surviving
    # parameters match within seed. Remove only the nominated operation.
    original=v4.build_model
    def build(args,labels,counts,components,device):
        import torch
        import torch.nn as nn
        model=original(args,labels,counts,components,device)
        kind=arm.get('ablation','M0')
        if kind=='NO_SE':model.se=None
        elif kind=='NO_LN1':model.fusion_norm=nn.Identity()
        elif kind=='NO_CORRECTION':
            class NormOnly(nn.Module):
                def __init__(self,norm):super().__init__();self.norm=norm
                def forward(self,x):return self.norm(x)
            model.adapter=NormOnly(model.adapter.norm)
        elif kind=='NO_LN2':model.adapter.norm=nn.Identity()
        return model
    v4.build_model=build

'''
s=s[:start]+replacement+s[end:];needle='\ndef read(p):';s=s.replace(needle,"\nfor _arm in ('NO_SE','NO_LN1','NO_CORRECTION','NO_LN2'):\n    ARMS[_arm]=dict(width=48,freeze=False,replay=True,ablation=_arm)\n"+needle,1);(code/'run_method_suite.py').write_text(s)
jobs=[dict(id=f'CIC_IDS_{arm}_5-5-5_s{seed}',dataset='CIC_IDS',arm=arm,seed=seed,schedule=[5,5,5],role='fixed_component_control') for seed in [42,43,123] for arm in ['M0','NO_SE','NO_LN1','NO_CORRECTION','NO_LN2']]
for j in jobs:
 d=D/'runs'/j['id'];d.mkdir(exist_ok=True,parents=True);(d/'job.json').write_text(json.dumps(j,indent=2))
(D/'selected_runs.json').write_text(json.dumps(jobs,indent=2));(D/'data_manifests.json').write_text((P/'supplementary_data/session_retraining_20261205_v1/core/data_manifests.json').read_text());(D/'code_manifest.json').write_text(json.dumps({str(f.relative_to(code)):hashlib.sha256(f.read_bytes()).hexdigest() for f in code.rglob('*.py')},indent=2))
# Validate operations and shared initialization, without running training.
sys.path.insert(0,str(code));from fcl_models_v4 import V4DualBackbone
from types import SimpleNamespace
spec=importlib.util.spec_from_file_location('abl_suite',code/'run_method_suite.py');suite=importlib.util.module_from_spec(spec);spec.loader.exec_module(suite)
checks=[]
for seed in [42,43,123]:
 torch.manual_seed(seed);reference=V4DualBackbone(hidden_dim=48,use_adapter=True,use_se=True,use_cosface=True);rs=reference.state_dict()
 for arm in ['M0','NO_SE','NO_LN1','NO_CORRECTION','NO_LN2']:
  torch.manual_seed(seed)
  fake=SimpleNamespace(build_model=lambda *args,**kw:V4DualBackbone(hidden_dim=48,use_adapter=True,use_se=True,use_cosface=True));suite.model_setup(fake,suite.ARMS[arm]);m=fake.build_model(None,None,None,None,None)
  ms=m.state_dict();shared=[k for k in ms if k in rs];assert all(torch.equal(ms[k],rs[k]) for k in shared)
  if arm=='NO_CORRECTION':assert not hasattr(m.adapter,'up') and hasattr(m.adapter,'norm')
  if arm=='NO_LN2':assert isinstance(m.adapter.norm,torch.nn.Identity) and hasattr(m.adapter,'up')
  checks.append(dict(seed=seed,arm=arm,parameters=sum(p.numel() for p in m.parameters()),shared_tensors=len(shared),shared_initial_tensors_equal=True,model_state_sha256=hashlib.sha256(b''.join(k.encode()+v.detach().cpu().numpy().tobytes() for k,v in ms.items())).hexdigest()))
with (O/'C02A_INITIALIZATION_CHECKS.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(checks[0]));w.writeheader();w.writerows(checks)
print('Prepared',len(jobs),'GPU-only runs; shared initialization checks passed')
