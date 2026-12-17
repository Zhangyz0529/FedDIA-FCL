"""Verify all executions and summarize resource sensitivity without seed selection."""

import argparse, csv, hashlib, json, pickle, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve, f1_score, confusion_matrix
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--output", type=Path, required=True)
O = p.parse_args().output.resolve()
F = O / "figures"
F.mkdir(exist_ok=True)


def read(p):
    return json.loads(p.read_text())


def write(name, rows):
    pd.DataFrame(rows).to_csv(O / name, index=False)


rows = []
trajectories = []
alarmrows = []
cache = []
coverage = []
recalls = []
device = []
controls = []
population_hashes = {}
input_data = {}
input_seen = {}
same_ids = True
jobs = read(O / "JOBS.json")
assert len(jobs) == 120
for j in jobs:
    N = O / "conditions" / j["condition"]
    run = N / "runs" / j["id"]
    t = read(run / "training_result.json")
    e = read(run / "evaluation.json")
    assert t["job"] == j and e["job"] == j
    m = read(N / "data_manifests.json")["CIC_IDS"]
    assert t["data_sha256"] == m["data_sha256"]
    calls = read(run / "client_records.json")
    tr = {(x["stage"], x["task"]): x for x in e["trajectory"]}
    alarm = next(
        x
        for x in e["alerts"]
        if x["stage"] == 3 and x["population"] == "pooled" and x["target_fpr"] == 0.01
    )
    row = dict(
        condition=j["condition"],
        regime=j["regime"],
        clients=j["clients"],
        capacity=j["capacity"],
        arm=j["arm"],
        seed=j["seed"],
        pooled_f1_percent=e["final_pooled_f1_percent"],
        task_average_f1_percent=e["final_task_average_f1_percent"],
        task1_acquisition=tr[1, 1]["macro_f1_percent"],
        task2_acquisition=tr[2, 2]["macro_f1_percent"],
        task3_acquisition=tr[3, 3]["macro_f1_percent"],
        final_task1=tr[3, 1]["macro_f1_percent"],
        final_task2=tr[3, 2]["macro_f1_percent"],
        historical_mean=(tr[3, 1]["macro_f1_percent"] + tr[3, 2]["macro_f1_percent"])
        / 2,
        duplex_bytes=t["duplex_bytes"],
        duplex_MiB=t["duplex_bytes"] / 2**20,
        task1_MiB=t["task1_bytes"] / 2**20,
        terminal_TPR_percent=alarm["test_tpr"] * 100,
        terminal_FPR_percent=alarm["test_fpr"] * 100,
        optimizer_updates=sum(c["optimizer_updates"] for c in calls),
        current_presentations=sum(c["current_sample_presentations"] for c in calls),
        replay_presentations=sum(c["replay_samples"] for c in calls),
        gpu=t["gpu"],
        shared_Task1_prefix=j.get("prefix", ""),
        evaluation_file=str(run / "evaluation.json"),
    )
    assert (
        sum(
            c["upload_serialized_state_bytes"] + c["downlink_full_state_bytes"]
            for c in calls
        )
        == t["duplex_bytes"]
    )
    rows.append(row)
    device.append(
        dict(
            condition=j["condition"],
            seed=j["seed"],
            arm=j["arm"],
            **read(run / "execution_device.json"),
        )
    )
    for x in e["trajectory"]:
        trajectories.append(
            dict(
                condition=j["condition"],
                seed=j["seed"],
                arm=j["arm"],
                **{
                    k: json.dumps(v) if isinstance(v, (list, dict)) else v
                    for k, v in x.items()
                },
            )
        )
    for x in e["alerts"]:
        alarmrows.append(
            dict(condition=j["condition"], seed=j["seed"], arm=j["arm"], **x)
        )
    terminal = {"val": [], "test": []}
    for stage in [1, 2, 3]:
        for task in range(1, stage + 1):
            for split in ["val", "test"]:
                z = np.load(run / f"stage{stage}_task{task}_{split}.npz")
                ids = z["id"]
                if stage == 3:
                    terminal[split].append((z["y"], z["probabilities"]))
                assert len(ids) == len(set(ids))
                digest = hashlib.sha256(ids.tobytes()).hexdigest()
                key = f"{stage}/{task}/{split}"
                old = population_hashes.setdefault(key, digest)
                assert old == digest, "Evaluation population/order changed"
                if split == "test":
                    cm = tr[stage, task]["confusion_matrix"]
                    assert np.array_equal(
                        confusion_matrix(
                            z["y"],
                            z["prediction"],
                            labels=list(range(len(t["label_map"]))),
                        ),
                        cm,
                    )
                    for label, ix in t["label_map"].items():
                        support = sum(cm[ix])
                        recalls.append(
                            dict(
                                condition=j["condition"],
                                seed=j["seed"],
                                arm=j["arm"],
                                stage=stage,
                                task=task,
                                label=label,
                                support=support,
                                correct=cm[ix][ix],
                                recall_percent=100 * cm[ix][ix] / support
                                if support
                                else None,
                            )
                        )
    # Reconstruct terminal pooled F1 and both threshold choices from NPZ.
    normal = t["label_map"]["BENIGN"]
    mass = {}
    for split, arrays in terminal.items():
        yy = np.concatenate([q[0] for q in arrays])
        pp = np.concatenate([q[1] for q in arrays])
        mass[split] = (
            yy,
            pp[:, [i for i in range(len(t["label_map"])) if i != normal]].sum(1),
        )
        if split == "test":
            assert np.isclose(
                100
                * f1_score(
                    yy,
                    pp.argmax(1),
                    labels=np.unique(yy),
                    average="macro",
                    zero_division=0,
                ),
                e["final_pooled_f1_percent"],
                rtol=0,
                atol=1e-10,
            )
    yy, ss = mass["val"]
    fpr, tpr, thresholds = roc_curve(yy != normal, ss, drop_intermediate=False)
    thresholds[0] = np.inf
    for cap0 in [0.01, 0.001]:
        record = next(
            q
            for q in e["alerts"]
            if q["stage"] == 3
            and q["population"] == "pooled"
            and q["target_fpr"] == cap0
        )
        ix = min(
            np.flatnonzero(fpr <= cap0), key=lambda i: (-tpr[i], fpr[i], -thresholds[i])
        )
        threshold = (
            np.inf if record["threshold_positive_infinity"] else record["threshold"]
        )
        assert threshold == thresholds[ix]
        yy, ss = mass["test"]
        positive = yy != normal
        pred = ss >= threshold
        got = dict(
            TP=int((pred & positive).sum()),
            FP=int((pred & ~positive).sum()),
            TN=int((~pred & ~positive).sum()),
            FN=int((~pred & positive).sum()),
        )
        assert all(record[k] == v for k, v in got.items())
    # Task-boundary memory, not an implementation-mirroring synthetic buffer.
    n = j["clients"]
    cap = j["capacity"]
    data_key = n
    if n not in input_data:
        input_data[n] = pickle.load(open(m["data_path"], "rb"))
        input_seen[n] = {}
        for ci in range(n):
            seen = set()
            for task in [1, 2, 3]:
                seen |= {
                    x["label"]
                    for x in input_data[n][f"Client_{chr(65 + ci)}"][f"Task_{task}"][
                        "train"
                    ]
                }
                input_seen[n][ci, task] = seen.copy()
    for bf in sorted((run / "buffers").glob("task*_client*.pth")):
        match = re.match(r"task(\d+)_client(\d+)\.pth", bf.name)
        task, client = map(int, match.groups())
        b = torch.load(bf, map_location="cpu")["buffer"]
        assert len(b) <= cap
        if j["arm"] in ["M1", "M3"]:
            assert len(b) == 0
        cc = {}
        for item in b:
            cc[int(item[2])] = cc.get(int(item[2]), 0) + 1
        payload = sum(
            sum(x.numel() * x.element_size() for x in item[:2]) + 8 for item in b
        )
        cache.append(
            dict(
                condition=j["condition"],
                seed=j["seed"],
                arm=j["arm"],
                clients=n,
                capacity=cap,
                task=task,
                client=client,
                actual_samples=len(b),
                serialized_bytes=bf.stat().st_size,
                packed_payload_bytes=payload,
            )
        )
        for label, ix in t["label_map"].items():
            coverage.append(
                dict(
                    condition=j["condition"],
                    seed=j["seed"],
                    arm=j["arm"],
                    task=task,
                    client=client,
                    label=label,
                    seen=label in input_seen[n][client, task],
                    count=cc.get(ix, 0),
                )
            )
# Within-condition controls and same physical device across all conditions/arms.
for seed in [42, 43, 123, 2026, 3407]:
    identities = {x["identity"] for x in device if x["seed"] == seed}
    assert len(identities) == 1
for N in sorted((O / "conditions").iterdir()):
    for seed in [42, 43, 123, 2026, 3407]:
        listed = [j for j in jobs if j["condition"] == N.name and j["seed"] == seed]
        rs = {
            j["arm"]: read(N / "runs" / j["id"] / "client_records.json") for j in listed
        }
        ref = rs["M0"]
        prefix = torch.load(
            N
            / "runs"
            / next(j["id"] for j in listed if j["arm"] == "M0")
            / "task_checkpoints/task_1.pth",
            map_location="cpu",
        )
        for j in listed:
            actual = torch.load(
                N / "runs" / j["id"] / "task_checkpoints/task_1.pth", map_location="cpu"
            )
            assert all(torch.equal(prefix[k], actual[k]) for k in prefix)
            r = rs[j["arm"]]
            for field in [
                "current_batches_sha256",
                "optimizer_updates",
                "current_sample_presentations",
            ]:
                assert [v[field] for v in r] == [v[field] for v in ref]
            er_equal = None
            if j["arm"] == "M2":
                er_equal = [v["replay_batches_sha256"] for v in r] == [
                    v["replay_batches_sha256"] for v in ref
                ]
                assert er_equal
            controls.append(
                dict(
                    condition=N.name,
                    seed=seed,
                    arm=j["arm"],
                    same_Task1=True,
                    current_batches_updates_presentations_matched=True,
                    replay_M0_M2_matched=er_equal,
                )
            )
d = pd.DataFrame(rows)
buf = pd.DataFrame(cache)
cov = pd.DataFrame(coverage)
write("PER_RUN_RESULTS.csv", rows)
write("FIXED_TASK_TRAJECTORIES.csv", trajectories)
write("ALARM_THRESHOLDS_AND_COUNTS.csv", alarmrows)
write("ATTACK_TYPE_COUNTS.csv", recalls)
write("BUFFER_ACTUAL_COUNTS_AND_BYTES.csv", cache)
write("BUFFER_CLASS_COVERAGE.csv", coverage)
write("CONTROL_CHECKS.csv", controls)
write("EXECUTION_DEVICES.csv", device)
metrics = [
    "pooled_f1_percent",
    "historical_mean",
    "task1_acquisition",
    "task2_acquisition",
    "task3_acquisition",
    "duplex_MiB",
    "terminal_TPR_percent",
    "terminal_FPR_percent",
    "replay_presentations",
    "optimizer_updates",
]
summary = d.groupby(["condition", "regime", "clients", "capacity", "arm"])[metrics].agg(
    ["mean", "std"]
)
summary.to_csv(O / "SUMMARY.csv")
# Capacities0/240 are strict same-batch controls, not old mixed-device results.
baseline = d[d.condition == "baseline_C3_B240"]
capframes = [
    d[d.regime == "capacity"].copy(),
    baseline[baseline.arm.isin(["M0", "M2"])].copy(),
]
zero = baseline[baseline.arm.isin(["M1", "M3"])].copy()
zero["capacity"] = 0
zero["arm"] = zero.arm.map({"M1": "M0", "M3": "M2"})
zero["source_control"] = "M1/M3 no-replay baseline"
capframes.append(zero)
capdata = pd.concat(capframes, ignore_index=True)
capdata.to_csv(O / "CAPACITY_ALL_SEEDS.csv", index=False)
scale = d[d.regime.isin(["same_batch_reference", "fixed_per_client"])]
scale.to_csv(O / "CLIENT_SCALE_ALL_SEEDS.csv", index=False)
memdata = pd.concat(
    [
        d[
            d.regime.isin(["fixed_per_client", "fixed_system720"])
            & d.arm.isin(["M0", "M2"])
        ],
        baseline[baseline.arm.isin(["M0", "M2"])],
    ],
    ignore_index=True,
)
memdata.to_csv(O / "MEMORY_REGIME_ALL_SEEDS.csv", index=False)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)
colors = {"M0": "#0072B2", "M1": "#777777", "M2": "#D55E00", "M3": "#AA4499"}
captions = []


def finish(fig, stem, caption):
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(
            F / (stem + "." + ext),
            dpi=600 if ext == "png" else None,
            bbox_inches="tight",
            pad_inches=0.04,
        )
    captions.append(dict(stem=stem, caption=caption))
    plt.close(fig)


def line(ax, data, x, metric, arm, label=None, ls="-"):
    rr = data[data.arm == arm].groupby(x)[metric].agg(["mean", "std"])
    assert (data[data.arm == arm].groupby(x).size() == 5).all()
    ax.errorbar(
        rr.index,
        rr["mean"],
        yerr=rr["std"],
        fmt="o" if arm in ["M0", "M2"] else "s",
        ls=ls,
        color=colors[arm],
        capsize=2.5,
        label=label or arm,
    )
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)


fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2))
for ax, metric, title in zip(
    axes,
    ["pooled_f1_percent", "historical_mean", "task3_acquisition"],
    ["(a) Terminal pooled", "(b) Historical Tasks1–2", "(c) Task3 acquisition"],
):
    for arm in ["M0", "M1", "M2", "M3"]:
        line(ax, scale, "clients", metric, arm)
    ax.set(
        xticks=[3, 5, 10], xlabel="Logical clients", ylabel="Macro-F1 (%)", title=title
    )
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=4, loc="lower center", frameon=False)
fig.tight_layout(rect=(0, 0.09, 1, 1))
finish(
    fig,
    "R01_client_scale_classification",
    "Five paired seeds, fixed total source records/tasks/evaluation IDs, capacity240 per logical client. Child clients retain original-parent class support. Epochs are fixed; optimizer-update counts may change with batch ceilings. Not a real network scalability benchmark.",
)
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for arm in ["M0", "M1", "M2", "M3"]:
    for k, marker in zip([3, 5, 10], ["o", "s", "^"]):
        rr = scale[(scale.arm == arm) & (scale.clients == k)]
        ax.scatter(
            rr.duplex_MiB, rr.pooled_f1_percent, s=12, color=colors[arm], alpha=0.3
        )
        ax.errorbar(
            rr.duplex_MiB.mean(),
            rr.pooled_f1_percent.mean(),
            yerr=rr.pooled_f1_percent.std(ddof=1),
            fmt=marker,
            color=colors[arm],
            capsize=2,
            label=f"{arm}, K={k}",
        )
ax.set(
    xlabel="Actual duplex communication (MiB)", ylabel="Terminal pooled macro-F1 (%)"
)
ax.legend(ncol=3, fontsize=7, frameon=False)
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()
finish(
    fig,
    "R02_client_scale_communication",
    "Actual serialization bytes and five-seed outcomes, no communication jitter. Global upload differs for frozen policies; network delay and bandwidth are not measured.",
)
for stem, metrics0, titles in [
    (
        "R03_buffer_capacity_classification",
        ["pooled_f1_percent", "historical_mean"],
        ["(a) Terminal pooled", "(b) Historical Tasks1–2"],
    ),
    (
        "R04_buffer_capacity_adaptation",
        ["task2_acquisition", "task3_acquisition"],
        ["(a) Task2 acquisition", "(b) Task3 acquisition"],
    ),
    (
        "R07_buffer_capacity_alarms",
        ["terminal_TPR_percent", "terminal_FPR_percent"],
        ["(a) Terminal attack TPR", "(b) Terminal BENIGN FPR"],
    ),
]:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for ax, metric, title in zip(axes, metrics0, titles):
        for arm, label in [("M0", "Full update"), ("M2", "Frozen after Task1")]:
            line(ax, capdata, "capacity", metric, arm, label)
        ax.set(
            xticks=[0, 30, 60, 120, 240, 480],
            xlabel="Per-client capacity (records)",
            ylabel=metric.replace("_", " ") + " (%)",
            title=title,
        )
        ax.tick_params(axis="x", labelsize=7)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    finish(
        fig,
        stem,
        "Three-client same-batch sensitivity, five paired seeds. Capacity0 reuses no-replay M1/M3 of this new batch;240 is the new M0/M2 reference. Other caps30/60/120/480 share exact Task1 checkpoints. Means/sample SD; thresholds use validation only, actual test rates are reported. Do not interpret record-count caps as exact allocated RAM.",
    )
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
for ax, arm in zip(axes, ["M0", "M2"]):
    for regime, ls, label in [
        ("fixed_per_client", "-", "240/client"),
        ("fixed_system720", "--", "720/system"),
    ]:
        rr = pd.concat(
            [baseline[baseline.arm == arm], d[(d.regime == regime) & (d.arm == arm)]],
            ignore_index=True,
        )
        line(ax, rr, "clients", "pooled_f1_percent", arm, label, ls)
    ax.set(
        xticks=[3, 5, 10],
        xlabel="Logical clients",
        title=arm,
        ylabel="Terminal pooled macro-F1 (%)",
    )
    ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
finish(
    fig,
    "R05_fixed_system_vs_local_memory",
    "Five seeds. Same K-specific Task1 prefix and current data; compare240/client with fixed720/system (3×240,5×144,10×72). Three-client point is shared. Differences reflect memory allocation with unchanged input population.",
)
# Actual stored cache bytes, not cap×an assumed serialization factor.
bu = buf[(buf.task == 3) & (buf.clients == 3) & buf.arm.isin(["M0", "M2"])]
bu = (
    bu.groupby(["condition", "seed", "arm", "capacity"])[
        ["actual_samples", "serialized_bytes", "packed_payload_bytes"]
    ]
    .sum()
    .reset_index()
)
bu.to_csv(O / "TERMINAL_SYSTEM_MEMORY.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
for arm in ["M0", "M2"]:
    rr = (
        bu.groupby(["arm", "capacity"])[["actual_samples", "serialized_bytes"]]
        .agg(["mean", "std"])
        .loc[arm]
    )
    for ax, metric, unit in zip(
        axes,
        ["actual_samples", "serialized_bytes"],
        ["System stored records", "Serialized system cache (MiB)"],
    ):
        factor = 2**20 if metric == "serialized_bytes" else 1
        ax.errorbar(
            rr.index,
            rr[metric]["mean"] / factor,
            yerr=rr[metric]["std"] / factor,
            fmt="o-",
            color=colors[arm],
            capsize=2,
            label=arm,
        )
        ax.set(xlabel="Per-client capacity (records)", ylabel=unit)
        ax.grid(axis="y", alpha=0.2)
axes[0].legend(frameon=False)
fig.tight_layout()
finish(
    fig,
    "R06_actual_cache_storage",
    "Actual terminal samples and torch-serialized files summed over3 clients, means/sample SD over5 seeds. Packed tensor+int64-label payload is also in TERMINAL_SYSTEM_MEMORY.csv. Serialization overhead and Python process memory differ; no peak-RAM claim.",
)
write("FIGURE_CAPTIONS.csv", captions)
# Descriptive paired differences, not new confirmatory tests.
effects = []
for condition, group in d.groupby("condition"):
    pivot = group.pivot(index="seed", columns="arm", values="pooled_f1_percent")
    for a, b in [("M0", "M2"), ("M0", "M1"), ("M2", "M3")]:
        if a in pivot and b in pivot:
            x = pivot[a] - pivot[b]
            effects.append(
                dict(
                    condition=condition,
                    contrast=f"{a}-{b}",
                    n=5,
                    mean_pp=x.mean(),
                    sample_SD_pp=x.std(ddof=1),
                    median_pp=x.median(),
                    positive_seeds=int((x > 0).sum()),
                )
            )
write("DESCRIPTIVE_PAIRED_EFFECTS.csv", effects)
report = [
    "# 客户端规模与回放容量敏感性结果",
    "",
    "120次执行全部训练、测试并核验。五种子42/43/123/2026/3407，固定5/5/5。新批基准20次、客户端规模40次、容量40次、固定系统存储控制20次。15个Task1完整前缀，其他运行续训；不重复计作120套独立Task1训练。",
    "",
    "## 各配置终点pooled宏F1（%）",
    "",
    "|配置|M0|M1|M2|M3|",
    "|---|---:|---:|---:|---:|",
]
for name, g in d.groupby("condition"):
    values = []
    for arm in ["M0", "M1", "M2", "M3"]:
        xx = g[g.arm == arm].pooled_f1_percent
        values.append(f"{xx.mean():.3f}±{xx.std(ddof=1):.3f}" if len(xx) else "—")
    report.append("|" + name + "|" + "|".join(values) + "|")
report += [
    "",
    "## 解释范围",
    "",
    "总数据、任务及验证/测试人口不变；客户端是原三组的逻辑细分，未认证为独立物理设备。固定每客户端容量时总允许存储720→1200→2400；固定系统容量控制始终720。不能将前者结果全部归于客户端规模。",
    "",
    "缓存策略仍为原类别配额+候选池类内固定记录顺序保留。容量是上限，实际类支持和整数配额可导致未填满。保持当前数据和预处理不变，记录各客户端各类支持。固定local epochs导致不同K的批次取整、聚合路径和总更新数可变化，详见PER_RUN_RESULTS.csv。 低容量沿用原min(实际缓存数,64)回放批大小，30/60上限会降低每步回放呈现数，因此容量效应同时涉及存储与训练曝光，不能解释为纯记忆多样性效应。",
    "",
    "所有新结果为敏感性/探索性分析，不更改原C03统计，不以新5种子替代原55/23/20组。代码仅模拟联邦序列，没有真实网络、带宽变化、动态参与或端到端网络时延测量。",
    "",
    "已验证：120个数据/配置绑定，实际账本总字节，所有阶段/任务/划分的样本ID与顺序相同，各条件同种子Task1状态与当前批次/更新/呈现相同，M0/M2回放批次匹配；同一种子跨条件使用同一物理GPU。",
    "",
    "## 文件入口",
    "",
    "PER_RUN_RESULTS.csv、SUMMARY.csv：绝对结果与均值/样本SD；CAPACITY_ALL_SEEDS.csv：含0/240复用的容量表；CLIENT_SCALE_ALL_SEEDS.csv：客户端规模表；BUFFER_CLASS_COVERAGE.csv与BUFFER_ACTUAL_COUNTS_AND_BYTES.csv：实际缓存；ALARM_THRESHOLDS_AND_COUNTS.csv：阈值及整数计数；ATTACK_TYPE_COUNTS.csv：类型支持与正确数；CONTROL_CHECKS.csv：控制；figures/：各图独立PDF/SVG/PNG。",
]
(O / "RESULTS_REPORT_CN.md").write_text("\n".join(report) + "\n")
dump = dict(
    status="PASS",
    runs=120,
    all_test_population_ids_and_order_equal=True,
    population_hashes=population_hashes,
    same_seed_same_physical_GPU=True,
    all_controls_pass=True,
    all_cache_bounds_obeyed=True,
    terminal_F1_thresholds_and_integer_counts_recomputed=True,
    all_saved_test_confusion_matrices_recomputed=True,
    formal_statistical_claims_added=False,
)
(O / "VERIFICATION.json").write_text(json.dumps(dump, indent=2))
(O / "STATUS.json").write_text(
    json.dumps(
        dict(
            status="COMPLETE",
            training_complete=120,
            test_complete=120,
            total=120,
            verification="PASS",
            exploratory=True,
        ),
        indent=2,
    )
)
print("COMPLETE:120 executions verified and7 sensitivity figures generated")
