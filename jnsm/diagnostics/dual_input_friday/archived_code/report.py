"""Create a factual closeout report from the six frozen executions."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);O=p.parse_args().output.resolve()
assert json.loads((O/'STATUS.json').read_text())['status']=='COMPLETE'
def rows(name):
 with (O/name).open() as f:return list(csv.DictReader(f))
s=rows('SOURCE_AND_COMMUNICATION_PER_SEED.csv');e=rows('EXTERNAL_SUMMARY.csv');paired=rows('EXTERNAL_PAIRED_DIFFERENCES.csv');lines=['# 完整双输入按日留出结果','', '六次M0/M4固定5/5/5运行已完成。源端周二/周三、测试周五；三个配对训练种子42/43/123。','', '这是此前已研究来源上的新运行按日留出，日期与攻击类别联合变化，不是未开发独立盲测。测试BENIGN/DDoS/PortScan各最多3000，属于冻结抽样人口；不能将其精确率解释为完整周五或真实部署先验下的精确率。','', '|方法|源测试终点pooled F1 (%)|双向通信 MiB|','|---|---:|---:|']
for method in ['M0','M4']:
 rr=[x for x in s if x['method']==method];v=np.array([float(x['source_final_pooled_f1_percent']) for x in rr]);b=np.array([int(x['duplex_bytes'])/(1<<20) for x in rr]);lines.append(f'|{method}|{v.mean():.4f} ± {v.std(ddof=1):.4f}|{b.mean():.6f}|')
lines+=['','## 周五终点告警：1%源验证FPR约束','', '|方法|人口|指标|均值±样本SD (%)|','|---|---|---|---:|']
for r in e:
 if r['stage']=='3' and float(r['target_fpr'])==.01 and ((r['population']=='BENIGN' and r['metric']=='test_fpr') or (r['population'] in ['DDoS','PortScan','pooled'] and r['metric']=='test_tpr')):lines.append(f"|{r['method']}|{r['population']}|{r['metric']}|{float(r['mean_percent']):.4f} ± {float(r['sample_sd_pp']):.4f}|")
lines+=['','## 文件入口','', '- PROTOCOL.json：预先冻结规则。','- data/manifest.json、ISOLATION_GATE.json：数组身份、划分及输入核验。','- EXTERNAL_ALARM_COUNTS.csv：逐种子逐阶段阈值、源验证及测试整数计数。','- EXTERNAL_PAIRED_DIFFERENCES.csv：M0−M4逐种子差，百分点。','- SOURCE_AND_COMMUNICATION_PER_SEED.csv：源端表现及实际字节。','- training/runs/*：配置、代码身份、三阶段检查点、源/外部逐样本logits和概率。','- PAIRED_BATCH_CHECKS.json：同种子当前及回放批次核对。','', '误差为三个训练种子的样本标准差，不代表三个独立测试采集；没有进行显著性或等效性推断。新输出词表只有源端四类，因此不将DDoS和PortScan强行计为闭集类型识别成功。']
lines.append('\n## 结果解释\n\n源端隔离测试上两个方法均达到约99%的终点四类宏F1，说明本协议下源端学习充分。周五未知攻击告警召回明显降低，尤其PortScan，显示源内表现不能直接外推为跨日期未知攻击检测能力。\n\n在1%源验证FPR约束下，M0相对M4的终点合并攻击TPR配对均值差为+1.8056个百分点，同时正常FPR均值高0.1333个百分点；DDoS平均TPR反而低1.3333个百分点，PortScan平均TPR高4.9444个百分点。这不是一致全面领先，也没有显著性检验。\n\n本结果应作为完整双输入的“日期+未知攻击联合变化”证据，不能替代相同已见攻击类型的迁移验证，亦不能恢复此前已开发来源的独立盲测身份。\n')
(O/'RESULTS_REPORT_CN.md').write_text('\n'.join(lines)+'\n')
manifest={str(f.relative_to(O)):hashlib.sha256(f.read_bytes()).hexdigest() for f in O.rglob('*') if f.is_file() and f.suffix in ['.py','.json','.csv','.md'] and f.name!='FINAL_FILE_HASHES.json'}
(O/'FINAL_FILE_HASHES.json').write_text(json.dumps(manifest,indent=2))
