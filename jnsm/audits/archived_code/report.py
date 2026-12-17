"""Write audit conclusions and standalone figures from audited CSV tables."""

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--output", type=Path, required=True)
O = p.parse_args().output.resolve()
d = pd.read_csv(O / "OVERLAP_12_CONFIGURATIONS.csv")
s = pd.read_csv(O / "CACHE_SYSTEM_SUMMARY.csv")
m = pd.read_csv(O / "CACHE_OCCUPANCY_PER_CLIENT_STAGE.csv")
c = pd.read_csv(O / "CHECKPOINT_TENSOR_COMPARISON.csv")
old = pd.read_csv(O / "ORIGINAL_THREE_SEED_POLICY_COVERAGE.csv")
F = O / "figures"
F.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.4))
for i, arm in enumerate(["M0", "M1", "M2", "M3"]):
    g = d[d.arm == arm].sort_values("seed")
    axs[0].plot(g.seed.astype(str), g.new_minus_old_pp, "o-", label=arm)
axs[0].axhline(0, color=".5", lw=0.7)
axs[0].set(
    xlabel="Training seed",
    ylabel="New minus original F1 (pp)",
    title="(a) All12 repeated configurations",
)
axs[0].legend(ncol=2, frameon=False)
for same, color, label in [
    (True, "#0072B2", "Same GPU model"),
    (False, "#D55E00", "Different GPU model"),
]:
    g = d[d.same_gpu_model == same]
    axs[1].scatter(g.old_f1, g.new_f1, color=color, label=label)
axs[1].plot([35, 100], [35, 100], ls="--", color=".6", lw=0.8)
axs[1].set(
    xlabel="Original terminal F1 (%)",
    ylabel="New terminal F1 (%)",
    title="(b) Observed device assignments",
)
axs[1].legend(frameon=False, fontsize=8)
for ax in axs:
    ax.grid(alpha=0.15)
fig.tight_layout()
for ext in ["pdf", "svg", "png"]:
    fig.savefig(F / f"A01_cross_batch_overlap.{ext}", dpi=600, bbox_inches="tight")
plt.close(fig)
fig, axs = plt.subplots(2, 2, figsize=(8.5, 6.2))
base = s[(s.arm == "M0") & (s.clients == 3)]
for task, color in [(1, "#0072B2"), (2, "#009E73"), (3, "#D55E00")]:
    g = base[base.task == task].sort_values("capacity")
    axs[0, 0].plot(
        g.capacity,
        g.system_occupancy_percent_mean,
        "o-",
        color=color,
        label=f"After Task{task}",
    )
axs[0, 0].set(
    xlabel="Per-client capacity (records)",
    ylabel="System occupancy (%)",
    ylim=(90, 101),
    title="(a) Capacity utilization, K=3",
)
axs[0, 0].legend(frameon=False, fontsize=8)
g = base[base.task == 3].sort_values("capacity")
axs[0, 1].plot(
    g.capacity, g.serialized_MiB_mean, "o-", label="Serialized cache", color="#0072B2"
)
axs[0, 1].plot(
    g.capacity,
    g.packed_payload_MiB_mean,
    "s--",
    label="Packed tensor+label payload",
    color="#D55E00",
)
axs[0, 1].set(
    xlabel="Per-client capacity (records)",
    ylabel="Total system storage (MiB)",
    title="(b) Terminal cache storage, K=3",
)
axs[0, 1].legend(frameon=False, fontsize=8)
cov = (
    old.groupby(["arm", "seed"])[["seen_classes", "missing_seen_classes"]]
    .sum()
    .reset_index()
)
cov["coverage"] = 100 * (1 - cov.missing_seen_classes / cov.seen_classes)
stats = (
    cov.groupby("arm").coverage.agg(["mean", "std"]).loc[["M0", "FIFO", "RESERVOIR"]]
)
axs[1, 0].bar(
    range(3),
    stats["mean"],
    yerr=stats["std"],
    color=["#0072B2", "#D55E00", "#009E73"],
    capsize=3,
)
axs[1, 0].set(
    xticks=range(3),
    xticklabels=["FedDIA", "FIFO", "Reservoir"],
    ylabel="Seen-class event coverage (%)",
    ylim=(0, 105),
    title="(c) Original three-seed memory policies",
)
for i, v in enumerate(stats["mean"]):
    axs[1, 0].text(i, v + 1, f"{v:.2f}", ha="center", fontsize=8)
g = s[(s.condition == "clients_C10_B240") & (s.arm == "M0")].sort_values("task")
axs[1, 1].bar(g.task, g.system_occupancy_percent_mean, color="#0072B2", width=0.5)
axs[1, 1].set(
    xlabel="Completed task",
    ylabel="System occupancy (%)",
    xticks=[1, 2, 3],
    ylim=(0, 105),
    title="(d) Class-support limit, K=10 / B=240",
)
for r in g.itertuples():
    axs[1, 1].text(
        r.task,
        r.system_occupancy_percent_mean + 1,
        f"{r.system_occupancy_percent_mean:.2f}",
        ha="center",
        fontsize=8,
    )
for ax in axs.flat:
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)
fig.tight_layout()
for ext in ["pdf", "svg", "png"]:
    fig.savefig(
        F / f"A02_cache_occupancy_and_coverage.{ext}", dpi=600, bbox_inches="tight"
    )
plt.close(fig)
report = [
    "# 12组重复配置差异与实际缓存分析",
    "",
    "## 1. 跨批次结果核查",
    "",
    "12组配对的终点F1已经从保存的逐样本预测重新计算。旧文件按位置ID、新文件按样本哈希排序，先用同一数据manifest完成逐样本对齐，标签与人口一致；5组差异不是简单行序或汇总计算错误。",
    "",
    "|Seed|方法|原F1（%）|新F1（%）|新−原（pp）|原/新GPU|最早不同的阶段检查点|",
    "|---:|---|---:|---:|---:|---|---|",
]
for r in d.itertuples():
    report.append(
        f"|{r.seed}|{r.arm}|{r.old_f1:.6f}|{r.new_f1:.6f}|{r.new_minus_old_pp:+.6f}|{r.old_gpu} / {r.new_gpu}|{r.first_different_checkpoint_stage}|"
    )
report += [
    "",
    "### 已排除或已定位的因素",
    "",
    "- 12组原/新数据PKL字节哈希完全相同；记录的模型组件、宽度、冻结规则、标签编号、日程、回放方法等关键配置一致。540次客户端调用的当前/回放批次哈希、更新数与呈现数一致。",
    "- 44份旧执行快照Python文件中43份与新engine逐字节相同；唯一不同是runner。改动为线程安全临时文件与调度线程数、容量/客户端数量参数化、显式续训前缀以及推理ID/排序；在本次K3/B240配对中没有发现改变损失或优化器公式的改动。详细diff已保存。",
    "- 旧运行training_result记录的runner哈希为d7671ab3…，当前旧core/code文件已经是后续归档版44ffc0a7…。已在public_code_preparation_20261209/FedDIA-code/snapshots/M4_original找回精确执行版，对12组逐一验证哈希匹配；没有用后续归档版冒充执行版本。",
    "- 同GPU型号的6组，Task1/2/3张量全部逐值相同；GPU型号改变的6组，均有检查点张量差异，其中5组终点F1变化。seed42的M3虽然终点预测和F1相同，Task2起参数已经不同，故“7组F1相同”不等于“7组执行完全一致”。",
    "- seed123的M0在Task1末已不同，最大参数绝对差约0.0534；M1/M2/M3分别继承本批M0的不同Task1状态。因此这四条终点差异并非四个相互独立的起点异常。",
    "- seed43的M3具有相同Task1张量；Task2末7个张量不同，最大误差约4.917×10⁻⁷；Task3末最大误差约0.02744，终点13条预测不同，宏F1增加1.349206pp。该轨迹显示微小数值差异可在后续训练扩大。",
    "- 原始初始化参数哈希、每轮完整模型状态及旧训练逐进程PyTorch/CUDA/cuDNN环境没有在本轮审阅记录中建立完整证据。代码设置了cudnn.deterministic=True和benchmark=False，这仍不构成跨GPU逐位一致保证。不能断言差异“只由GPU导致”，也不能据此认定实现错误。",
    "",
    "### 结果如何保留",
    "",
    "两个批次保持分列；不择优替换，不把重叠seed作为独立重复合并样本量。新敏感性比较使用同一批次、同seed固定GPU的数据。原C03检验及原93条结果不改。当前记录支持“与改变设备执行条件相伴的跨批次数值轨迹差异”，没有发现需要据此重训全部实验的具体配置/损失错误。",
    "",
    "## 2. 实际缓存占用",
    "",
    "占用率=实际记录数/容量上限；系统占用率=所有客户端实际记录数之和/(K×L)。对1350个客户端×阶段缓存记录，使用实际训练类支持与正式保留规则重新构造计数，全部一致；M0/M2的缓存计数相同。",
    "",
    "|条件（终点，M0；M2计数相同）|实际系统记录|系统占用率|序列化MiB|紧凑payload MiB|",
    "|---|---:|---:|---:|---:|",
]
for r in s[(s.task == 3) & (s.arm == "M0")].itertuples():
    report.append(
        f"|{r.condition}|{r.actual_samples_mean:.0f}|{r.system_occupancy_percent_mean:.4f}%|{r.serialized_MiB_mean:.6f}|{r.packed_payload_MiB_mean:.6f}|"
    )
report += [
    "",
    "### 未填满的两个条件",
    "",
    "1. K3/B30：Task1/2系统都保留90条；Task3每客户端已见4类，floor(30/4)=7，故每客户端28条，系统84/90=93.3333%，共6个未用槽位。此处是整数配额，不是历史类丢失。",
    "2. K10/B240：Task1系统实际2224/2400条，占用92.6667%，176个空槽位来自部分客户端类别可用记录不足，而不是整数取整。Task2/3恢复为满容量。",
    "",
    "## 3. 类别覆盖",
    "",
    "新敏感性全部1350个客户端×阶段缓存、4050个“本地已见类别×客户端×阶段×种子×条件/方法”事件，缺失已见类为0，覆盖100%。这不是全局6类在每个客户端都出现；未见过的类别不纳入覆盖分母。覆盖相同不能说明样本质量、类内多样性或性能相同。",
    "",
    "原三种子保留策略比较单独报告：M0缺失0/81，reservoir缺失0/81，FIFO缺失54/81。FIFO在Task1/2/3分别缺失9/18、18/27、27/36个本地已见类事件。81是重复条件事件总数，不是81个不同类别。不能用新五种子容量组替代这套旧三种子比较，也不能凭覆盖表把全部性能差归因于配额。",
    "",
    "## 4. 存储指标的解释",
    "",
    "serialized_bytes是保存缓存文件的实际大小；packed_payload_bytes是stat/sequence张量及标签的紧凑字节和，不含完整Python/序列化对象开销。二者都不是运行时CPU/GPU峰值内存。固定720条记录时，K3/K5/K10的序列化大小仍有轻微差别，因此只能称固定记录容量，不称精确固定字节内存。",
    "",
    "## 5. 文件入口",
    "",
    "OVERLAP_12_CONFIGURATIONS.csv：全部12组差异；CHECKPOINT_TENSOR_COMPARISON.csv：36个阶段检查点逐张量比较；BATCH_COMPARISON_540_CALLS.csv：批次与更新一致性；ALIGNED_PREDICTION_COMPARISON.csv：逐人口对齐后的预测差异；EXECUTED_RUNNER_BINDINGS.csv：精确执行版绑定。",
    "",
    "CACHE_OCCUPANCY_PER_CLIENT_STAGE.csv：逐客户端占用、空槽位原因、类覆盖与字节；CACHE_SYSTEM_OCCUPANCY_PER_SEED_STAGE.csv：逐seed系统占用；CACHE_SYSTEM_SUMMARY.csv：均值、样本SD、最小最大值；ORIGINAL_THREE_SEED_POLICY_COVERAGE.csv：旧保留策略对照；figures/：两幅独立PDF/SVG/PNG。",
    "",
    "本报告未改论文或既有实验。固定回放30条/更新的新控制在同级fixed_replay_exposure_20261216_v1单独记录，不能用其结果覆盖本轮跨批次核查。",
]
(O / "AUDIT_AND_MEMORY_REPORT_CN.md").write_text("\n".join(report) + "\n")
(O / "MANUSCRIPT_ADDITION_EN.txt").write_text(
    "Cross-batch execution audit. Among twelve overlapping method--seed configurations, five had different terminal pooled macro-F1 values. The data bytes, recorded model settings, current and replay batch hashes, and update counts agreed. All six pairs executed on the same GPU model had identical task-end model tensors. The six pairs with changed GPU models had tensor differences, although one retained identical terminal predictions. For seed123, divergence was already present at the shared Task1 state; for the frozen no-replay seed43 branch, a small Task2 tensor discrepancy grew during Task3. These observations associate the differences with changed execution conditions but do not isolate hardware as the sole cause. The batches remain separately reported.\n\nActual replay storage. Class counts reconstructed from the recorded training supports and retention rule agreed with all1350 client-stage cache records. At capacity30, four terminal locally seen classes received seven records each, yielding28/30 records per client (93.33% occupancy). At ten clients with capacity240, limited local class support yielded92.67% system occupancy after Task1 and100% subsequently. All4050 locally seen-class events in the new sensitivity cohort remained represented; this coverage measure does not imply identical memory diversity or predictive performance. Serialized cache files and packed tensor/label payloads are reported separately and are not measurements of peak runtime memory.\n"
)
(O / "FIGURE_CAPTIONS.txt").write_text(
    "A01: Original and new repeated configurations on the identical evaluation population; panel(b) groups observed device model assignments, without causal attribution to hardware. No results selected or replaced.\nA02: Panels(a,b,d) use the new five-seed sensitivity cohort; M0/M2 buffer counts coincide. Panel(c) separately uses the original three-seed retention-policy cohort, pooling local seen-class events within each seed; bars are mean and sampleSD. Serialized file size and packed payload are not peakRAM.\n"
)
print(O / "AUDIT_AND_MEMORY_REPORT_CN.md")
