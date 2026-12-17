import argparse,os,subprocess,sys,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();O=a.output.resolve();D=O/'C04C_server';D.mkdir(exist_ok=True);jobs=[]
for repeat in range(5):
 for model in (['M0','H'] if repeat%2==0 else ['H','M0']):
  jobs.append(dict(model=model,repeat=repeat))
  if (D/f'{model}_repeat{repeat}.json').exists():continue
  subprocess.run([sys.executable,str(O/'code/benchmark_server.py'),'--project',str(a.project.resolve()),'--output',str(D),'--model',model,'--repeat',str(repeat)],env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1'),check=True)
(D/'STATUS.json').write_text(json.dumps(dict(status='COMPLETE',independent_processes=len(jobs),same_GPU='RTX6000',whole_system_energy_measured=False,feature_preparation_timing_measured=False),indent=2))
