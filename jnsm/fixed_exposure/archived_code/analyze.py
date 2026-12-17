"""Verify all40 controls (30 new,10 reused), report matched exposure and outcomes."""

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--output", type=Path, required=True)
O = p.parse_args().output.resolve()
R = O.parent / "resource_sensitivity_20261216_v1"
F = O / "figures"
F.mkdir(exist_ok=True)


def read(p):
    return json.loads(p.read_text())


rows = []
controls = []
cache = []
classes = []
alarms = []
popids = {}
for j in read(O / "JOBS.json"):
    capacity = j["capacity"]
    cond = j.get("comparison_condition", j["condition"])
    run = O / "conditions" / cond / "runs" / j["id"]
    t = read(run / "training_result.json")
    e = read(run / "evaluation.json")
    rec = read(run / "client_records.json")
    later = [r for r in rec if r["task"] > 1]
    assert all(r["replay_samples"] == 30 * r["optimizer_updates"] for r in later)
    assert sum(r["replay_samples"] for r in later) == 74700
    source = (
        R
        / "conditions/baseline_C3_B240/runs"
        / f"CIC_IDS_{j['arm']}_5-5-5_s{j['seed']}"
    )
    sr = read(source / "client_records.json")
    assert all(
        x["current_batches_sha256"] == y["current_batches_sha256"]
        and x["optimizer_updates"] == y["optimizer_updates"]
        for x, y in zip(rec, sr)
    )
    assert t["data_sha256"] == read(R / "data/C3/manifest.json")["data_sha256"]
    a = torch.load(run / "task_checkpoints/task_1.pth", map_location="cpu")
    b = torch.load(source / "task_checkpoints/task_1.pth", map_location="cpu")
    assert all(torch.equal(a[k], b[k]) for k in a)
    tr = {(x["stage"], x["task"]): x for x in e["trajectory"]}
    pooled_y = []
    pooled_pred = []
    for stage in [1, 2, 3]:
        for task in range(1, stage + 1):
            with np.load(
                run / f"stage{stage}_task{task}_test.npz", allow_pickle=False
            ) as z:
                key = (stage, task)
                ids = z["id"].tolist()
                if key not in popids:
                    popids[key] = ids
                assert popids[key] == ids
                if stage == 3:
                    pooled_y.extend(z["y"])
                    pooled_pred.extend(z["prediction"])
    f1 = 100 * f1_score(pooled_y, pooled_pred, average="macro", zero_division=0)
    assert abs(f1 - e["final_pooled_f1_percent"]) < 1e-9
    assert (
        sum(
            r["upload_serialized_state_bytes"] + r["downlink_full_state_bytes"]
            for r in rec
        )
        == t["duplex_bytes"]
    )
    alarm = next(
        x
        for x in e["alerts"]
        if x["stage"] == 3 and x["population"] == "pooled" and x["target_fpr"] == 0.01
    )
    row = dict(
        capacity=capacity,
        arm=j["arm"],
        seed=j["seed"],
        reused=capacity == 30,
        pooled_f1_percent=f1,
        task_average_f1_percent=e["final_task_average_f1_percent"],
        task1_acquisition=tr[1, 1]["macro_f1_percent"],
        task2_acquisition=tr[2, 2]["macro_f1_percent"],
        task3_acquisition=tr[3, 3]["macro_f1_percent"],
        final_task1=tr[3, 1]["macro_f1_percent"],
        final_task2=tr[3, 2]["macro_f1_percent"],
        historical_mean=(tr[3, 1]["macro_f1_percent"] + tr[3, 2]["macro_f1_percent"])
        / 2,
        replay_presentations=sum(r["replay_samples"] for r in rec),
        current_presentations=sum(r["current_sample_presentations"] for r in rec),
        optimizer_updates=sum(r["optimizer_updates"] for r in rec),
        duplex_bytes=t["duplex_bytes"],
        duplex_MiB=t["duplex_bytes"] / 2**20,
        gpu=t["gpu"],
        terminal_TPR_percent=100 * alarm["test_tpr"],
        terminal_FPR_percent=100 * alarm["test_fpr"],
        run_directory=str(run.resolve()),
    )
    rows.append(row)
    alarms.extend(
        dict(capacity=capacity, arm=j["arm"], seed=j["seed"], **x) for x in e["alerts"]
    )
    controls.append(
        dict(
            capacity=capacity,
            arm=j["arm"],
            seed=j["seed"],
            equal_Task1_tensors=True,
            equal_current_batch_hashes=True,
            all_replay_batches_size30=True,
            replay_presentations=74700,
            population_ids_equal=True,
        )
    )
d = pd.DataFrame(rows)
replay_matching = []
for capacity in [30, 60, 120, 240]:
    for seed in [42, 43, 123, 2026, 3407]:
        records = [read(O / 'conditions' / f'fixed30_C3_B{capacity}' / 'runs' /
                        f'CIC_IDS_{arm}_5-5-5_s{seed}' / 'client_records.json')
                   for arm in ['M0', 'M2']]
        assert all(x['replay_batches_sha256'] == y['replay_batches_sha256']
                   for x, y in zip(*records))
        if capacity == 30:
            assert all(r['buffer_samples_at_train_end'] == 30
                       for rr in records for r in rr if r['task'] > 1)
        replay_matching.append(dict(capacity=capacity, seed=seed,
                                    matched_M0_M2_replay_batches=True))
pd.DataFrame(replay_matching).to_csv(O / 'REPLAY_BATCH_MATCHING_M0_M2.csv', index=False)
d.to_csv(O / "PER_RUN_RESULTS.csv", index=False)
pd.DataFrame(controls).to_csv(O / "CONTROL_CHECKS.csv", index=False)
pd.DataFrame(alarms).to_csv(O / "ALARM_THRESHOLDS_AND_COUNTS.csv", index=False)
summ = d.groupby(["capacity", "arm"])[
    [
        "pooled_f1_percent",
        "historical_mean",
        "task2_acquisition",
        "task3_acquisition",
        "terminal_TPR_percent",
        "terminal_FPR_percent",
        "replay_presentations",
    ]
].agg(["mean", "std"])
summ.columns = ["_".join(c) for c in summ.columns]
summ = summ.reset_index()
summ.to_csv(O / "SUMMARY.csv", index=False)
old = pd.read_csv(R / "PER_RUN_RESULTS.csv")
old = old[
    (old.clients == 3)
    & (old.arm.isin(["M0", "M2"]))
    & ~old.condition.str.startswith("system")
].copy()
old = old[old.capacity.isin([30, 60, 120, 240])]
assert len(old) == 40
pair = d.merge(
    old,
    on=["capacity", "arm", "seed"],
    suffixes=("_fixed30", "_original"),
    validate="one_to_one",
)
pair["fixed30_minus_original_pp"] = (
    pair.pooled_f1_percent_fixed30 - pair.pooled_f1_percent_original
)
pair.to_csv(O / "PAIRED_VS_ORIGINAL_EXPOSURE.csv", index=False)
effects = []
for arm in ["M0", "M2"]:
    wide = d[d.arm == arm].pivot(
        index="seed", columns="capacity", values="pooled_f1_percent"
    )
    for hi, lo in [(60, 30), (120, 60), (240, 120), (240, 30)]:
        delta = wide[hi] - wide[lo]
        effects.append(
            dict(
                arm=arm,
                contrast=f"{hi}-{lo}",
                n=5,
                mean_pp=delta.mean(),
                sample_SD_pp=delta.std(ddof=1),
                median_pp=delta.median(),
                positive_seeds=int((delta > 0).sum()),
            )
        )
pd.DataFrame(effects).to_csv(O / "DESCRIPTIVE_CAPACITY_EFFECTS.csv", index=False)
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
fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
for ax, metric, title in zip(
    axs,
    ["pooled_f1_percent", "historical_mean", "task3_acquisition"],
    ["Terminal pooled", "Historical Tasks 1–2", "Task 3 acquisition"],
):
    for arm, color, label in [
        ("M0", "#0072B2", "FedDIA (Ours)"),
        ("M2", "#D55E00", "Frozen + ER"),
    ]:
        g = d[d.arm == arm].groupby("capacity")[metric].agg(["mean", "std"])
        ax.errorbar(
            g.index,
            g["mean"],
            yerr=g["std"],
            fmt="o-",
            color=color,
            label=label,
            capsize=3,
        )
        for cap, ss in d[d.arm == arm].groupby("capacity"):
            ax.scatter(
                np.repeat(cap, len(ss)), ss[metric], color=color, alpha=0.25, s=12
            )
    ax.set(
        xlabel="Per-client capacity (records)",
        ylabel="Macro-F1 (%)",
        title=title,
        xticks=[30, 60, 120, 240],
    )
    ax.grid(axis="y", alpha=0.2)
axs[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
for ext in ["pdf", "svg", "png"]:
    fig.savefig(F / f"F01_equal_replay_exposure.{ext}", dpi=600, bbox_inches="tight")
plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
for ax, arm in zip(axs, ["M0", "M2"]):
    for dd, ls, label in [
        (d, "-", "Fixed 30 / update"),
        (old, "--", "Original replay rule"),
    ]:
        g = dd[dd.arm == arm].groupby("capacity").pooled_f1_percent.agg(["mean", "std"])
        ax.errorbar(
            g.index, g["mean"], yerr=g["std"], fmt="o" + ls, label=label, capsize=3
        )
    ax.set(
        xlabel="Per-client capacity (records)",
        ylabel="Terminal macro-F1 (%)",
        title="FedDIA (Ours)" if arm == "M0" else "Frozen + ER",
        xticks=[30, 60, 120, 240],
    )
    ax.grid(axis="y", alpha=0.2)
axs[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
for ext in ["pdf", "svg", "png"]:
    fig.savefig(
        F / f"F02_original_vs_fixed_exposure.{ext}", dpi=600, bbox_inches="tight"
    )
plt.close(fig)
report = [
    "# 固定回放曝光量对照结果",
    "",
    "40个比较配置：30次新增Task2–3续训，10次容量30的执行等价复用。所有配置共享对应种子的已保存Task1状态；五种子42/43/123/2026/3407。每个当前更新回放30条，共74700次呈现。该分析为探索性，不替代原C03。",
    "",
    "|容量|FedDIA终点F1（%）|冻结+ER终点F1（%）|",
    "|---:|---:|---:|",
]
for cap in [30, 60, 120, 240]:
    values = []
    for arm in ["M0", "M2"]:
        v = d[(d.capacity == cap) & (d.arm == arm)].pooled_f1_percent
        values.append(f"{v.mean():.4f}±{v.std(ddof=1):.4f}")
    report.append("|" + str(cap) + "|" + "|".join(values) + "|")
report += [
    "",
    "误差为五种子样本标准差。每步回放条数、总呈现次数和当前批次已匹配；不同缓存大小仍改变抽到的记录与重复程度。本对照检验固定曝光下的完整容量策略，不是对所有存储机制的纯因果分解。",
    "",
    "固定容量30的10条源运行仍保持原目录及元数据，REUSE_PROOF.json绑定复用依据；新运行不覆盖原结果。采样仍是每更新构造打乱的缓存loader、取首批，不引入replacement采样。",
    "",
    "图件：figures/F01_equal_replay_exposure与F02_original_vs_fixed_exposure，各有PDF/SVG/PNG。表：PER_RUN_RESULTS.csv、SUMMARY.csv、PAIRED_VS_ORIGINAL_EXPOSURE.csv、DESCRIPTIVE_CAPACITY_EFFECTS.csv。",
]
report += ['', '## 结果解释', '']
for r in pd.DataFrame(effects).query("contrast == '240-30'").itertuples():
    report.append(f'{r.arm}固定曝光下容量240−30的配对差为{r.mean_pp:.4f}±{r.sample_SD_pp:.4f}个百分点；{r.positive_seeds}/5种子正向。')
report += ['', 'FedDIA容量120与240的终点均值接近，历史任务均值仍由98.3664%升至99.0871%。容量收益与新任务获取/旧任务识别可以不同，不能仅凭终点F1断言容量完全无作用。',
           '', '固定30相对原回放规则的终点配对差：', '', '|容量|M0（pp）|M2（pp）|', '|---:|---:|---:|']
for capacity, group in pair.groupby('capacity'):
    v=[group[group.arm == arm].fixed30_minus_original_pp.mean() for arm in ['M0', 'M2']]
    report.append(f'|{capacity}|{v[0]:+.4f}|{v[1]:+.4f}|')
report += ['', '以上均为描述性分析，没有追加确认性显著性检验。固定曝光对照解决特定曝光混杂，仍不隔离采样多样性或记录重复程度。']
(O / "RESULTS_REPORT_CN.md").write_text("\n".join(report) + "\n")
(O / "VERIFICATION.json").write_text(
    json.dumps(
        dict(
            status="PASS",
            comparisons=40,
            new_training=30,
            reused=10,
            all_replay_presentations=74700,
            shared_Task1_verified=True,
            current_batches_match_original=True,
            terminal_F1_recomputed=True,
            new_confirmatory_tests=False,
            M0_M2_replay_batch_hashes_equal=True,
            capacity30_reused_prior_buffer_exactly30=True,
        ),
        indent=2,
    )
    + "\n"
)
(O / "STATUS.json").write_text(
    json.dumps(
        dict(
            status="COMPLETE",
            comparisons=40,
            new_training_complete=30,
            reused=10,
            test_complete=40,
            verification="PASS",
        ),
        indent=2,
    )
    + "\n"
)
print(summ.to_string(index=False))
print("COMPLETE40:30 new and10 reused")
