"""Isolated manuscript addendum and checksum-verified independent-run package."""
import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from statistics import mean,stdev


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def rows(p):return list(csv.DictReader(Path(p).open()))


def main(root,out):
 assert read(out/'VERIFICATION.json')['training_runs']==6
 plan=read(out/'FROZEN_PLAN.json');base=root/'FedDIA_JISA_revised_20261112_core_v4.tex'
 assert sha(base)==read(out/'REQUEST.json')['baseline_sha256']
 doc=out/'manuscript';doc.mkdir(exist_ok=True);fig=doc/'figures';fig.mkdir(exist_ok=True)
 shutil.copy2(root/'supplementary_data/core_evidence_completion_20261111_v1/low_fpr_score_sensitivity.png',fig/'legacy_low_fpr_score_sensitivity.png')
 shutil.copy2(out/'fixed_task1_trajectories.png',fig/'rbot_fixed_task1_trajectories.png')
 source=base.read_text();text=source.replace('supplementary_data/core_evidence_completion_20261111_v1/low_fpr_score_sensitivity.png','figures/legacy_low_fpr_score_sensitivity.png')
 values=rows(out/'main_per_seed.csv');pairs=rows(out/'paired_differences.csv')
 avg=lambda arm,k:mean(float(r[k]) for r in values if r['arm']==arm)
 sd=lambda arm,k:stdev(float(r[k]) for r in values if r['arm']==arm)
 pm=lambda k:mean(float(r['delta_'+k]) for r in pairs)
 main_rows=[];pair_rows=[]
 for arm,name in [('front','9/5/5'),('late','5/7/7')]:
  main_rows.append(f"${name}$ & ${avg(arm,'task1_macro_f1_percent'):.3f}\\pm{sd(arm,'task1_macro_f1_percent'):.3f}$ & {avg(arm,'task1_alarm_TPR_percent'):.3f} / {avg(arm,'task1_alarm_FPR_percent'):.3f} & ${avg(arm,'task2_acquisition_f1_percent'):.3f}\\pm{sd(arm,'task2_acquisition_f1_percent'):.3f}$ & ${avg(arm,'final_pooled_f1_percent'):.3f}\\pm{sd(arm,'final_pooled_f1_percent'):.3f}$ & {avg(arm,'task1_duplex_bytes')/2**20:.4f} & {avg(arm,'full_duplex_bytes')/2**20:.4f}\\\\")
 for r in pairs:
  pair_rows.append(r['seed']+' & '+' & '.join(f"{float(r[k]):+.3f}" for k in ['delta_task1_macro_f1_percent','delta_task1_alarm_TPR_percent','delta_task1_alarm_FPR_percent','delta_final_pooled_f1_percent'])+f" & {int(r['delta_full_duplex_bytes']):+d}\\\\")
 protocol=r'''
\subsection{Protocol C: independent Rbot capture holdout}
\label{sec:rbot-protocol}

An independently constructed statistics-only binary protocol uses CTU-13 captures 44, 45, and 51 for training, validation, and testing, respectively \cite{ctu13}. All three are documented as Rbot captures and have matching supplied Argus and ra configurations. Capture 42 is excluded; the unresolved construction evidence for that Neris capture is not treated as accepted. Only labels starting with \texttt{flow=From-Normal} and \texttt{flow=From-Botnet} are retained and mapped to BENIGN and Rbot. Background and other labels are excluded. Labels represent the provider's normal-host and infected-host traffic cohorts; they are not independent per-flow adjudications.

Inputs are Dur, TotPkts, TotBytes, and SrcBytes. Identifiers, endpoint addresses, time, capture, and labels are provenance fields rather than model inputs. Cross-capture exact vectors and conflicting-label groups are quarantined before sampling. Each class within a capture is divided into chronological thirds, followed by identity-hash-based selection. Thus both classes recur in all three tasks. Class-specific time intervals can overlap: the protocol is a class-stratified repeated-class sequence, not new-class introduction or a strictly chronological online stream. Three simulated clients share the training capture; they do not represent independent institutions.

The selected data contain 3,600 training, 1,200 validation, and 3,000 test records. Each task has 600 training, 200 validation, and 500 test records per class. All 7,800 selected source rows were independently reread. Signed-log transformation and standardization are fitted only on Task~1 training records. Final float32 inputs have neither cross-split duplicates nor label conflicts. The model is the statistical branch, SE gate, residual adapter, and cosine classifier at width 48, with 18,198 parameters and two outputs. Learning rate, weight decay, batch size, local epochs, and ordinary replay rules follow the shared settings above; all parameters remain trainable.

The two 19-round policies are independently initialized for seeds 42, 43, and 123. Same-seed initial states and the first five Task~1 rounds are verified identical. A model-specific cap of 9,053,754 bytes (8.634344 MiB) is frozen before training. Actual serialized full-state uploads and downloads are counted, including Task~1. Both policies have the same current-example presentations and update counts, but different replay exposure. All six validation runs finish before test inference. At each checkpoint, a float64 sum of attack-class probabilities is calibrated on pooled seen-task validation records at an empirical 1\% FPR cap; the fixed threshold is then applied to testing. Task~1 normal support is 200 for validation and 500 for test, with FPR resolutions of 0.5 and 0.2 percentage points. No model performance is used in source eligibility or resampling.

'''
 # Derive the cap from the frozen artifact instead of relying on a prose literal.
 protocol=protocol.replace('9,053,754 bytes (8.634344 MiB)',f"{plan['cap_bytes']:,} bytes ({plan['cap_bytes']/2**20:.6f} MiB)")
 text=text.replace('\\section{Results}',protocol+'\\section{Results}',1)
 result=r'''
\subsection{Independent assessment on repeated Rbot classes}
\label{sec:rbot-results}

\begin{table}[htbp]
\centering\small
\caption{Protocol C: six independent schedule runs. F1 and alarm rates are percentages; F1 entries show three-seed mean and sample SD. Test alarms use validation-fixed thresholds. Communication includes the complete sequence and is serialized state traffic.}
\label{tab:rbot-independent}
\begin{tabularx}{\linewidth}{@{}lXXXXrr@{}}
\toprule
Schedule & Task 1 F1 & Task 1 alarm TPR/FPR & Task 2 acquisition F1 & Final pooled F1 & Initial MiB & Total MiB\\
\midrule
'''+ '\n'.join(main_rows)+r'''
\bottomrule
\end{tabularx}
\end{table}

\begin{table}[htbp]
\centering\small
\caption{Protocol C seed-paired differences, 9/5/5 minus 5/7/7. F1 and alarm differences are percentage points.}
\label{tab:rbot-paired}
\begin{tabular}{@{}rrrrrr@{}}
\toprule
Seed & Initial F1 & Initial TPR & Initial FPR & Final F1 & Total bytes\\
\midrule
'''+ '\n'.join(pair_rows)+r'''
\bottomrule
\end{tabular}
\end{table}

All six runs complete within the newly frozen cap. Initial calibrated test attack recall is zero for both policies in every seed. Initial macro-F1 differences vary in direction across seeds, and the terminal means remain near one-third despite much higher final validation F1. This protocol therefore provides a failure boundary rather than confirmation of the diagnostic acquisition--catch-up pattern. It does not show an effective detector with a small scheduling trade-off. Source-held-out performance and validation constraints must be assessed together; an empirical validation FPR cap is not a test guarantee.

The current-example count is 68,400 and the update count is 1,197 for both policies per seed. Replay presentations are 40,320 for 9/5/5 and 56,448 for 5/7/7. These complete-policy comparisons do not isolate replay quantity or task timing as a single mechanism. The result is limited to one attack family, three CTU captures, and the frozen balanced sampling. It cannot validate new-attack introduction, institution-level generalization, or the original dual-input pairing.

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/rbot_fixed_task1_trajectories.png}
\caption{Protocol C fixed Task~1 trajectories. Error bars show sample SD over three training seeds. Each policy uses the same fixed Task~1 test records throughout. Thresholds are separately validation-calibrated at each stage.}
\label{fig:rbot-trajectories}
\end{figure}

'''
 text=text.replace('\\subsection{RQ3: failure at low false-positive rates under capture-day holdout}',result+'\\subsection{RQ3: failure at low false-positive rates under capture-day holdout}',1)
 text=text.replace('Two protocols serve these questions.','The diagnostic and capture-day protocols serve these questions; an additional independent Rbot capture holdout tests schedule behavior under repeated binary classes.')
 text=text.replace('The findings motivate evaluating initial acquisition, fixed-task trajectories, and calibrated alarms alongside final classification when allocating communication budgets.',
  'A separately frozen six-run Rbot capture holdout also yields zero initial calibrated attack recall for both schedules in all seeds, without a consistent initial classification benefit. The findings motivate evaluating acquisition, fixed-task trajectories, and alarms alongside terminal classification, with source-specific limits.')
 text=text.replace('Independent confirmation on an unused, traceable source split remains the principal next experiment.',
  'The newly frozen Rbot capture holdout supplies an independent repeated-class assessment, but its zero initial test attack recall does not confirm the diagnostic scheduling benefit. An independent multiclass new-attack protocol remains untested.')
 text=text.replace('Communication allocation changes when a federated continual detector acquires useful attack recognition.',
  'On the evaluated CIC-IDS2017 diagnostic partition, communication allocation changes when the detector acquires useful attack recognition.')
 text=text.replace('These findings support reporting initial acquisition, subsequent task performance, calibrated alarms, and cumulative bytes together when comparing training policies.',
  'The independent Rbot repeated-class protocol does not reproduce a consistent initial classification advantage and yields zero initial calibrated attack recall for both policies. These findings support reporting acquisition, subsequent task performance, alarms, and cumulative bytes together while keeping conclusions specific to the tested protocols.')
 text=text.replace('Independent replication & Eligibility plan retained & Obtain an unused eligible source split and execute the paired schedule experiment',
  'Independent protocol & Six Rbot binary capture-holdout runs completed & Multiclass new-attack replication and broader source coverage remain untested')
 text=text.replace('Portable from-scratch training and independent-source replication remain unverified.',
  'Portable historical from-scratch training remains unverified. The additional six-run Rbot binary protocol is separately documented in Section~\\ref{sec:rbot-protocol}; it is not included in the historical table cohorts above.')
 text=text.replace('% Independent replication awaits an accepted unused source split and a frozen\n% six-run protocol. No independent training is claimed in this manuscript.',
  '% Six independent Rbot binary runs are now reported; historical multiclass\n% independent-source replication remains unverified.')
 text=text.replace('No public repository URL or DOI has yet been assigned.',
  'The separate \\path{Rbot_independent_schedule_20261113_v1.zip} contains the independent data manifests, selected arrays, frozen code and plan, all six runs, checkpoints, predictions, and verification outputs. No public repository URL or DOI has yet been assigned.')
 bib=r'''\bibitem{ctu13}
S. Garcia, M. Grill, J. Stiborek, A. Zunino,
An empirical comparison of botnet detection methods,
Computers \& Security 45 (2014) 100--123.
\url{https://doi.org/10.1016/j.cose.2014.05.011}.
'''
 text=text.replace('\\end{thebibliography}',bib+'\n\\end{thebibliography}')
 target=doc/'core_v4_with_independent_Rbot_20261113.tex';target.write_text(text)
 # Bind all original numeric tables by source-text identity. The descriptive
 # reconstruction-scope row is intentionally updated and separately recorded.
 blocks=lambda s:{re.search(r'\\label\{([^}]+)\}',m.group(1)).group(1):m.group(1) for m in re.finditer(r'\\begin\{table\}(.*?)\\end\{table\}',s,re.S)}
 old=blocks(source);new=blocks(text)
 unchanged=[k for k in old if old[k]==new[k]]
 changed=[k for k in old if old[k]!=new[k]]
 assert changed==['tab:reproduction-scope'],changed
 refs=set(re.findall(r'\\(?:ref|eqref)\{([^}]+)\}',text));labels=set(re.findall(r'\\label\{([^}]+)\}',text));assert not refs-labels
 for f in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',text):assert (doc/f).exists()
 save(doc/'table_binding.json',dict(baseline_sha256=sha(base),revised_sha256=sha(target),
     original_tables_unchanged=unchanged,intentionally_updated_descriptive_tables=changed,
     new_tables={'tab:rbot-independent':'../main_per_seed.csv','tab:rbot-paired':'../paired_differences.csv'},
     original_numeric_tables_verified=16,new_tables_generated_from_verified_csv=True,pdf_compiled=False))
 # Recheck existing baseline in this new batch, without altering old output.
 subprocess.run([sys.executable,'-B',str(root/'finalize_manuscript_tables.py'),'--tex',str(base),'--output',str(out/'baseline_table_binding')],cwd=root,check=True)
 save(out/'baseline_checks.json',dict(label_vocabulary=read(root/'supplementary_data/label_vocabulary_audit_20261112_v1/verification.json'),
    label_audit_hash=sha(root/'supplementary_data/label_vocabulary_audit_20261112_v1/vocabulary_equivalence.json'),
    label_result='Reused completed audit; no mapping or model-output change, no repeated training needed',
    baseline_tex_sha256=sha(base),baseline_numbers_rechecked=True))
 (out/'README.md').write_text('''# 独立输出：20261113 Rbot六次调度实验

本目录为独立批次，不替换20261112或历史结果。用户已同意从受阻的Neris/Rbot三类方案改为BENIGN/Rbot二分类；采用capture44训练、45验证、51测试。新攻击类别引入不在本实验范围。

先读REPORT.md；六运行逐seed结果见main_per_seed.csv，差值见paired_differences.csv，固定人口见fixed_task_results.csv。FROZEN_PLAN.json是训练前冻结配置，PREFLIGHT.json记录全部7800条选中原始行的独立回读。VERIFICATION.json核对全部18个阶段和验证阈值。

code/independent_schedule.py提供prepare/train/test三个独立入口，code/analyze_results.py复算结果。训练阶段不加载test.npz，六个validation_complete全部产生后才执行test。prepare仅在本目录内写入数据和冻结配置；原始流文件从原项目读取并核对SHA256。新目录复现时先复制code/，通过--project-root指向Paper4_FCL，--output指向新目录。

manuscript/core_v4_with_independent_Rbot_20261113.tex以20261112_core_v4为基线，新增Protocol C和失败结果，不覆盖基线稿。旧16张数值表保持原文，描述性复现范围表更新。图在manuscript/figures/。没有编译PDF声明。

压缩包包含本轮选中数据、清单、预处理、计划、全部模型权重、预测和代码，未包含约1GB的三份原始全量流文件；其原路径与哈希保存在data/source_hashes.json。需用提供者原文件进行从原始记录的数据重建。材料尚未公共上传或分配DOI。
''')
 # Snapshot all relevant sources needed to audit the independent data gate.
 meta=out/'source_metadata';meta.mkdir(exist_ok=True)
 prior=root/'supplementary_data/e4_source_acquisition_20261111_v1'
 for cap in [44,45,51]:
  for suffix in ['README.md','argus.conf','ra.conf']:shutil.copy2(prior/'official_metadata'/f'{cap}_{suffix}',meta/f'{cap}_{suffix}')
 for name in ['external_source_manifest.json','independent_class_source_support.csv','source_time_overlap_checks.csv']:
  shutil.copy2(prior/name,meta/name)
 files=[p for p in out.rglob('*') if p.is_file() and p.suffix not in ['.zip','.pyc'] and p.name not in ['OUTPUT_SHA256.json','PACKAGE_VERIFICATION.json']]
 manifest={str(p.relative_to(out)):sha(p) for p in files};save(out/'OUTPUT_SHA256.json',manifest)
 path=out/'Rbot_independent_schedule_20261113_v1.zip'
 with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(files+[out/'OUTPUT_SHA256.json']):z.write(p,str(p.relative_to(out)))
 with zipfile.ZipFile(path) as z:
  assert z.testzip() is None
  for name,digest in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
 save(out/'PACKAGE_VERIFICATION.json',dict(files=len(files)+1,sha256=sha(path),bytes=path.stat().st_size,
    all_checksums_match=True,six_runs_included=True,baseline_unchanged=sha(base)==read(out/'REQUEST.json')['baseline_sha256']))
 print('DELIVERED',target,path,flush=True)


if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1])
 p.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[3]);a=p.parse_args();main(a.project_root.resolve(),a.output.resolve())
