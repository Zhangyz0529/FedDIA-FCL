"""Independent-process same-GPU M0/H inference and GPU-board-energy benchmark.
No training, no end-to-end feature extraction or analyst evaluation.
"""
import argparse,csv,json,os,pickle,resource,sys,time,threading,platform
from pathlib import Path
import numpy as np
import torch
import pynvml as nv
p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',choices=['M0','H'],required=True);p.add_argument('--repeat',type=int,required=True);p.add_argument('--latency-records',type=int,default=2048);p.add_argument('--throughput-seconds',type=float,default=5.);a=p.parse_args();P=a.project.resolve();O=a.output.resolve();O.mkdir(parents=True,exist_ok=True)
assert torch.cuda.is_available();torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
nv.nvmlInit();handle=nv.nvmlDeviceGetHandleByUUID('GPU-UUID-REDACTED');uuid=nv.nvmlDeviceGetUUID(handle);assert torch.cuda.get_device_name(0)=='Quadro RTX 6000'
other=[x.pid for x in nv.nvmlDeviceGetComputeRunningProcesses(handle) if x.pid!=os.getpid()];assert not other,('Dedicated RTX6000 required',other)
S=P/'supplementary_data';sys.path.insert(0,str(S/'session_retraining_20261205_v1/core/code'));from fcl_models_v4 import V4DualBackbone
model=V4DualBackbone(hidden_dim=48,use_adapter=a.model=='M0',use_se=a.model=='M0',use_cosface=True)
if a.model=='H':model.fusion_norm=torch.nn.Identity()
root=S/('session_retraining_20261205_v1/core' if a.model=='M0' else 'head_and_capture_followup_20261206_v1');run=root/'runs'/f'CIC_IDS_{a.model}_5-5-5_s42';model.load_state_dict(torch.load(run/'task_checkpoints/task_3.pth',map_location='cpu'));torch.cuda.reset_peak_memory_stats();model.cuda().eval()
# Read same immutable source-test samples for both methods; array construction
# and transfers are outside timed model windows and explicitly excluded.
data=pickle.load((S/'session_retraining_20261205_v1/data/CIC_IDS/dataset.pkl').open('rb'));samples=[s for task in [1,2,3] for c in ['Client_A','Client_B','Client_C'] for s in data[c][f'Task_{task}']['test']];x=torch.tensor(np.array([s['stat_raw'] for s in samples],np.float32));q=torch.tensor(np.array([s['seq_feature'] for s in samples],np.float32));del data,samples
ix=np.random.default_rng(73000+a.repeat).choice(len(x),64,replace=False);gx=x[ix].cuda();gq=q[ix].cuda();one=(gx[:1],gq[:1]);telemetry=[];stop=threading.Event();phase={'name':'idle'}
def sampler():
 while not stop.is_set():
  try:telemetry.append(dict(t=time.monotonic(),phase=phase['name'],watts=nv.nvmlDeviceGetPowerUsage(handle)/1000,used_GPU_bytes=nv.nvmlDeviceGetMemoryInfo(handle).used))
  except nv.NVMLError:pass
  stop.wait(.1)
thread=threading.Thread(target=sampler,daemon=True);thread.start()
phase['name']='idle';time.sleep(2.)
phase['name']='warmup'
with torch.inference_mode():
 for _ in range(100):model(*one)
 torch.cuda.synchronize();phase['name']='latency_batch1';lat=[]
 for _ in range(a.latency_records):
  t=time.perf_counter();model(*one);torch.cuda.synchronize();lat.append((time.perf_counter()-t)*1000)
 phase['name']='throughput_batch64';torch.cuda.synchronize();start=time.monotonic();batches=0
 while time.monotonic()-start<a.throughput_seconds:
  model(gx,gq);torch.cuda.synchronize();batches+=1
 end=time.monotonic();phase['name']='finished';torch.cuda.synchronize()
stop.set();thread.join();power=[r for r in telemetry if start<=r['t']<=end];idle=[r['watts'] for r in telemetry if r['phase']=='idle'];idleW=float(np.mean(idle)) if idle else None
# Trapezoid with endpoint extension; report sample count/cadence and board scope.
energy=None
if len(power)>=2:
 ts=[start]+[r['t'] for r in power]+[end];ws=[power[0]['watts']]+[r['watts'] for r in power]+[power[-1]['watts']];energy=float(np.trapz(ws,ts))
result=dict(model=a.model,repeat=a.repeat,pid=os.getpid(),GPU_name=torch.cuda.get_device_name(0),GPU_UUID=str(uuid),torch=torch.__version__,CUDA=torch.version.cuda,cuDNN=torch.backends.cudnn.version(),driver=nv.nvmlSystemGetDriverVersion(),python=platform.python_version(),threads=2,precision='float32 no autocast',TF32_matmul=torch.backends.cuda.matmul.allow_tf32,TF32_cudnn=torch.backends.cudnn.allow_tf32,warmup=100,latency_n=len(lat),latency_p50_ms=float(np.percentile(lat,50)),latency_p95_ms=float(np.percentile(lat,95)),latency_p99_ms=float(np.percentile(lat,99)),throughput_batch=64,throughput_records=batches*64,throughput_seconds=end-start,throughput_records_per_second=batches*64/(end-start),GPU_peak_allocated_bytes=torch.cuda.max_memory_allocated(),GPU_peak_reserved_bytes=torch.cuda.max_memory_reserved(),host_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_board_energy_J=energy,idle_GPU_board_power_W=idleW,incremental_above_idle_J=energy-idleW*(end-start) if energy is not None and idleW is not None else None,GPU_board_J_per1000_records=energy*1000/(batches*64) if energy is not None else None,power_samples=len(power),power_sampling_requested_seconds=.1,energy_scope='NVML whole GPU board; not whole server; throughput window only',timing_scope='GPU-resident preconstructed input model forward plus host launch and synchronization; excludes data loading, H2D, extraction, queueing, networking',training=False,source_test_population_reused=True)
for n,records in [('telemetry',telemetry),('latency',[dict(index=i,ms=v) for i,v in enumerate(lat)])]:
 with (O/f'{a.model}_repeat{a.repeat}_{n}.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
(O/f'{a.model}_repeat{a.repeat}.json').write_text(json.dumps(result,indent=2));print(json.dumps(result));nv.nvmlShutdown()
