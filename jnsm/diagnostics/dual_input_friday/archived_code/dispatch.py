"""Run same-seed M0/M4 on the same physical GPU; one extra worker per GPU.
All training finishes before test inference. Existing C03 processes are left running.
"""
import argparse,hashlib,json,os,pickle,subprocess,sys,threading,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();O=a.output.resolve();D=O/'training';lock=threading.Lock();errors=[]
def save(p,x):
 with lock:
  tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
# Validate the archived protocol's public client-key convention before any GPU run.
f=O/'data/dataset.pkl';data=pickle.load(open(f,'rb'))
if set(data)=={'Client_0','Client_1','Client_2'}:
 before=sha(f);data={f'Client_{chr(65+i)}':data[f'Client_{i}'] for i in range(3)}
 with f.open('wb') as h:pickle.dump(data,h,protocol=4)
 m=json.loads((O/'data/manifest.json').read_text());m['data_sha256']=sha(f);save(O/'data/manifest.json',m);save(D/'data_manifests.json',{'CIC_IDS':m});save(O/'CLIENT_KEY_NORMALIZATION.json',dict(reason='Match archived fcl_protocol CLIENTS A/B/C; numeric-to-letter keys only before first training',before_sha256=before,after_sha256=m['data_sha256'],sample_order_arrays_labels_unchanged=True))
assert set(data)=={'Client_A','Client_B','Client_C'}
del data
jobs=json.loads((D/'selected_runs.json').read_text())
def call(cmd,gpu,log):
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
 with log.open('a') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,cwd=D/'code')
def worker(gpu,seeds):
 try:
  for seed in seeds:
   for j in [x for x in jobs if x['seed']==seed]:
    run=D/'runs'/j['id']
    if (run/'training_result.json').exists():continue
    # Avoid adding a fourth task while an earlier queue occupies three slots.
    while True:
     apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True).splitlines();uuid=subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
     if apps.count(uuid)<3:break
     time.sleep(10)
    info=subprocess.check_output(['nvidia-smi','--id='+str(gpu),'--query-gpu=name,uuid,driver_version','--format=csv,noheader'],text=True).strip();save(run/'execution_device.json',dict(index=gpu,record=info));print('START',gpu,j['id'],flush=True)
    call([sys.executable,'-B',str(D/'code/run_method_suite.py'),'worker','--output',str(D),'--job',str(run/'job.json')],gpu,run/'console.log')
    n=sum((D/'runs'/x['id']/'training_result.json').exists() for x in jobs);save(O/'STATUS.json',dict(status='TRAINING_VALIDATION_ONLY',training_complete=n,formal_runs=6,external_test_executed=False));print('DONE',j['id'],flush=True)
 except Exception as e:errors.append(str(e));save(O/'FAILURES.json',errors)
threads=[threading.Thread(target=worker,args=(0,[42,123])),threading.Thread(target=worker,args=(1,[43]))]
for t in threads:t.start()
for t in threads:t.join()
if errors:raise SystemExit('Training failed; external test remains closed')
assert all((D/'runs'/j['id']/'training_result.json').exists() for j in jobs)
save(D/'TEST_GATE.json',dict(status='OPEN',all_six_training_complete=True,selection='pre-fixed final checkpoints',protocol_sha256=sha(O/'PROTOCOL.json')))
call([sys.executable,'-B',str(D/'code/run_method_suite.py'),'evaluate','--output',str(D),'--dataset','CIC_IDS'],0,O/'source_evaluation.log')
call([sys.executable,'-B',str(O/'code/evaluate_external.py'),'--output',str(O)],0,O/'external_evaluation.log')
subprocess.run([sys.executable,'-B',str(O/'code/report.py'),'--output',str(O)],check=True)
print('COMPLETE',flush=True)
