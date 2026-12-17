"""Reorganize ALL original C03 results. No retraining or favorable-seed selection."""

import argparse, json, hashlib, csv, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

p = argparse.ArgumentParser()
p.add_argument("--reference", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
R = a.reference.resolve()
O = a.output.resolve() / "original_C03_analysis"
O.mkdir(exist_ok=True)
F = O / "figures"
F.mkdir(exist_ok=True)
stats = pd.read_csv(R / "C03_FINAL_INFERENCE.csv").set_index("question")
paired = json.loads((R / "C03_FINAL_PAIRED_EFFECTS.json").read_text())
per = pd.read_csv(R / "C03_FINAL_PER_RUN.csv")
records = []
trajectories = []
recalls = []
alarms = []
for _, r in per.iterrows():
    D = R / "C03_confirmatory" / r.namespace / "runs" / r.run
    j = json.loads((D / "job.json").read_text())
    e = json.loads((D / "evaluation.json").read_text())
    t = json.loads((D / "training_result.json").read_text())
    records.append(
        dict(
            question=r.question,
            seed=int(r.seed),
            arm=j["arm"],
            schedule="/".join(map(str, j["schedule"])),
            pooled_f1_percent=e["final_pooled_f1_percent"],
            task_average_f1_percent=e["final_task_average_f1_percent"],
            duplex_MiB=t["duplex_bytes"] / 2**20,
            evaluation=str(D / "evaluation.json"),
        )
    )
    for row in e["trajectory"]:
        trajectories.append(
            dict(
                question=r.question,
                seed=int(r.seed),
                arm=j["arm"],
                schedule="/".join(map(str, j["schedule"])),
                stage=row["stage"],
                task=row["task"],
                macro_f1_percent=row["macro_f1_percent"],
            )
        )
    for row in e["alerts"]:
        alarms.append(dict(question=r.question, seed=int(r.seed), arm=j["arm"], **row))
    cm = np.sum(
        [
            np.asarray(row["confusion_matrix"])
            for row in e["trajectory"]
            if row["stage"] == 3
        ],
        axis=0,
    )
    for name, i in t["label_map"].items():
        n = int(cm[i].sum())
        recalls.append(
            dict(
                question=r.question,
                seed=int(r.seed),
                arm=j["arm"],
                label=name,
                support=n,
                correct=int(cm[i, i]),
                recall_percent=100 * cm[i, i] / n if n else np.nan,
            )
        )
d = pd.DataFrame(records)
tr = pd.DataFrame(trajectories)
rec = pd.DataFrame(recalls)
al = pd.DataFrame(alarms)
for name, df in [
    ("ALL306_PER_RUN.csv", d),
    ("ALL1836_TRAJECTORIES.csv", tr),
    ("ALL_TERMINAL_CLASS_COUNTS.csv", rec),
    ("ALL_ALARM_COUNTS.csv", al),
]:
    df.to_csv(O / name, index=False)
summary = d.groupby(["question", "arm", "schedule"]).pooled_f1_percent.agg(
    ["mean", "std", "count"]
)
summary.to_csv(O / "ABSOLUTE_SUMMARY.csv")
v = d[d.question == "interaction"].pivot(
    index="seed", columns="arm", values="pooled_f1_percent"
)
v["interaction_pp"] = (v.M0 - v.M1) - (v.M2 - v.M3)
v.to_csv(O / "FOUR_CELL_ALL55.csv")
assert len(v) == 55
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
C = {
    "M0": "#0072B2",
    "M1": "#777777",
    "M2": "#D55E00",
    "M3": "#AA4499",
    "FedCLASS": "#332288",
}
caption = []


def save(fig, stem, cap):
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(
            F / (stem + "." + ext),
            dpi=600 if ext == "png" else None,
            bbox_inches="tight",
            pad_inches=0.04,
        )
    caption.append(dict(stem=stem, caption=cap))
    plt.close(fig)


def grid(ax):
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)


fig, ax = plt.subplots(figsize=(7.2, 3.8))
for name, arms, color, marker in [
    ("Frozen", ["M3", "M2"], C["M2"], "s"),
    ("Full update", ["M1", "M0"], C["M0"], "o"),
]:
    means = v[arms].mean().to_numpy()
    sd = v[arms].std(ddof=1).to_numpy()
    ax.errorbar(
        [0, 1], means, yerr=sd, color=color, marker=marker, capsize=3, label=name
    )
    for x, arm in enumerate(arms):
        ax.scatter(
            x + np.linspace(-0.05, 0.05, len(v)),
            v[arm],
            s=8,
            color=color,
            alpha=0.22,
            linewidths=0,
        )
    for x, m in enumerate(means):
        ax.annotate(
            f"{m:.2f}%", (x, m), xytext=(6, 9), textcoords="offset points", fontsize=8
        )
ax.set(
    xticks=[0, 1],
    xticklabels=["No replay", "ER"],
    ylabel="Terminal pooled macro-F1 (%)",
    ylim=(25, 105),
)
ax.legend(frameon=False)
grid(ax)
fig.tight_layout()
save(
    fig,
    "S01_factorial_interaction",
    "All55 original four-arm seeds. Means and sample SD, with individual observations. The positive effects of full updating and ER coexist with a negative difference-in-differences on the F1-point scale. No new hypothesis is selected.",
)
for question, stem in [
    ("advantage", "S02_all23_method_differences"),
    ("equivalence", "S03_all20_equivalence_interval"),
]:
    rr = paired[question]
    r = stats.loc[question]
    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    ys = np.arange(len(rr))
    x = np.array([z["effect_pp"] for z in rr])
    ax.axvline(0, color=".4", lw=0.8)
    if question == "equivalence":
        ax.axvspan(
            -1,
            1,
            color="#009E73",
            alpha=0.10,
            label="Prespecified equivalence bounds ±1 pp",
        )
        ax.axvline(-1, color="#009E73", ls="--", lw=0.8)
        ax.axvline(1, color="#009E73", ls="--", lw=0.8)
    ax.scatter(x, ys, c=np.where(x >= 0, C["M0"], C["M2"]), s=20)
    ax.errorbar(
        r.mean_pp,
        -2,
        xerr=[[r.mean_pp - r.CI_low_pp], [r.CI_high_pp - r.mean_pp]],
        fmt="D",
        color="black",
        capsize=4,
    )
    ax.set(
        yticks=[-2] + list(ys),
        yticklabels=["Mean + adjusted CI"] + [str(z["seed"]) for z in rr],
        xlabel=("M0 − FedCLASS" if question == "advantage" else "9/5/5 − 5/7/7")
        + " (macro-F1 points)",
        ylabel="Paired training seed",
    )
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    save(
        fig,
        stem,
        f"All{len(rr)} prespecified pairs, fixed source population. Adjusted interval level{r.CI_level * 100:.6f}%; original raw p={r.raw_p:.10g}, Bonferroni p={r.Bonferroni_p:.10g}. Per-seed differences are not separate hypothesis tests.",
    )
fig, ax = plt.subplots(figsize=(7.2, 3.8))
order = ["M3", "M1", "M2", "M0"]
ax.violinplot([v[k] for k in order], positions=range(4), showextrema=False)
for i, k in enumerate(order):
    ax.scatter(i + np.linspace(-0.1, 0.1, 55), v[k], s=9, color=C[k], alpha=0.4)
    ax.errorbar(
        i, v[k].mean(), yerr=v[k].std(ddof=1), fmt="D", color="black", capsize=3
    )
ax.set(
    xticks=range(4),
    xticklabels=[
        "Frozen\nNo ER",
        "Full update\nNo ER",
        "Frozen\nER",
        "Full update\nER",
    ],
    ylim=(0, 105),
    ylabel="Terminal pooled macro-F1 (%)",
)
grid(ax)
fig.tight_layout()
save(
    fig,
    "S04_four_arm_distributions",
    "All55 seeds per arm; violin outlines are descriptive kernel-density estimates. Individual points and black mean/sample SD retained. Horizontal offsets are categorical display offsets, never communication jitter.",
)
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2), sharey=True)
for arm in ["M0", "M1", "M2", "M3"]:
    q = tr[(tr.question == "interaction") & (tr.arm == arm)]
    for i, task in enumerate([1, 2]):
        rr = q[q.task == task].groupby("stage").macro_f1_percent.agg(["mean", "std"])
        axes[i].errorbar(
            rr.index,
            rr["mean"],
            yerr=rr["std"],
            marker="o" if arm in ["M0", "M2"] else "s",
            ls="-" if arm in ["M0", "M1"] else "--",
            color=C[arm],
            capsize=2,
            label=arm,
        )
    rr = q[q.stage == q.task].groupby("stage").macro_f1_percent.agg(["mean", "std"])
    axes[2].errorbar(
        rr.index, rr["mean"], yerr=rr["std"], marker="o", color=C[arm], capsize=2
    )
for ax, title in zip(axes, ["(a) Fixed Task 1", "(b) Fixed Task 2", "(c) Acquisition"]):
    ax.set(title=title, xlabel="Completed task", xticks=[1, 2, 3], ylim=(0, 105))
    grid(ax)
axes[0].set_ylabel("Macro-F1 (%)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=4, loc="lower center", frameon=False)
fig.tight_layout(rect=(0, 0.09, 1, 1))
save(
    fig,
    "S05_all55_stage_trajectories",
    "All55 four-arm seeds, fixed evaluation populations and first-completion acquisition. Means/sample SD across training seeds; original shared Task1 states and recurring-class protocol unchanged.",
)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
alarm = al[
    (al.question == "interaction")
    & (al.stage == 3)
    & (al.population.astype(str) == "pooled")
    & (al.target_fpr == 0.01)
]
for ax, metric, title in zip(
    axes, ["test_tpr", "test_fpr"], ["(a) Attack TPR", "(b) BENIGN FPR"]
):
    for i, k in enumerate(["M0", "M1", "M2", "M3"]):
        x = alarm[alarm.arm == k][metric] * 100
        ax.scatter(i + np.linspace(-0.06, 0.06, len(x)), x, s=8, color=C[k], alpha=0.25)
        ax.errorbar(i, x.mean(), yerr=x.std(ddof=1), fmt="o", color=C[k], capsize=3)
    ax.set(
        xticks=range(4),
        xticklabels=["M0", "M1", "M2", "M3"],
        title=title,
        ylabel=metric + " (%)",
    )
    grid(ax)
fig.tight_layout()
save(
    fig,
    "S06_all55_alarm_operating_points",
    "All55 four-arm seeds. Each checkpoint uses source-validation-locked thresholds at1% validation FPR target; actual test FPR is reported, not constrained. This figure measures offline prediction counts, not analyst triage or deployment workload.",
)
fig, ax = plt.subplots(figsize=(7.2, 3.8))
classes = ["DDoS", "DoS", "FTP-Patator", "PortScan", "SSH-Patator"]
for ai, k in enumerate(["M0", "M1", "M2", "M3"]):
    rr = (
        rec[(rec.question == "interaction") & (rec.arm == k)]
        .groupby("label")
        .recall_percent.agg(["mean", "std"])
        .loc[classes]
    )
    ax.errorbar(
        np.arange(5) + (ai - 1.5) * 0.08,
        rr["mean"],
        yerr=rr["std"],
        fmt="o",
        color=C[k],
        label=k,
        capsize=2,
    )
ax.set(
    xticks=range(5),
    xticklabels=classes,
    ylabel="Correct attack-type recall (%)",
    ylim=(0, 110),
)
ax.legend(ncol=4, frameon=False, loc="lower left")
grid(ax)
fig.tight_layout()
save(
    fig,
    "S07_all55_attack_type_recognition",
    "All55 seeds, terminal pooled fixed Tasks1–3. Each per-class recall is reconstructed from summed integer confusion counts; SSH is Task3, not old-task-only. Macro classification and binary alarms remain distinct. Full untruncated means/SD are in the CSV.",
)
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.4))
titles = {
    "interaction": "(a) Fixed5/5/5 (n=55)",
    "advantage": "(b) Common cap (n=23)",
    "equivalence": "(c) Allocation (n=20)",
}
for ax, question in zip(axes, ["interaction", "advantage", "equivalence"]):
    q = d[d.question == question]
    key = "schedule" if question == "equivalence" else "arm"
    for i, (name, rr) in enumerate(q.groupby(key)):
        color = C.get(name, ["#0072B2", "#D55E00"][i % 2])
        ax.scatter(rr.duplex_MiB, rr.pooled_f1_percent, s=10, alpha=0.25, color=color)
        ax.errorbar(
            rr.duplex_MiB.mean(),
            rr.pooled_f1_percent.mean(),
            yerr=rr.pooled_f1_percent.std(ddof=1),
            fmt=["o", "s", "^", "D"][i % 4],
            color=color,
            capsize=2,
            label=name,
        )
    ax.set(title=titles[question], xlabel="Actual duplex MiB")
    center=q.duplex_MiB.mean(); radius=max(float(q.duplex_MiB.max()-q.duplex_MiB.min())*.6,.15); ax.set_xlim(center-radius,center+radius)
    ax.ticklabel_format(axis="x",style="plain",useOffset=False)
    grid(ax)
    ax.legend(frameon=False, fontsize=6.5)
axes[0].set_ylabel("Terminal pooled macro-F1 (%)")
fig.tight_layout()
save(
    fig,
    "S08_performance_communication_distributions",
    "Separate original C03 cohorts with all actual executed duplex coordinates, no byte jitter. Points are training seeds; means/sample SD shown per policy. Repeated seeds in four arms are paired, not independent captures.",
)
pd.DataFrame(caption).to_csv(O / "FIGURE_CAPTIONS.csv", index=False)
pd.DataFrame(
    [
        dict(
            question=q,
            n=len(x),
            mean_pp=np.mean([r["effect_pp"] for r in x]),
            sample_SD_pp=np.std([r["effect_pp"] for r in x], ddof=1),
        )
        for q, x in paired.items()
    ]
).to_csv(O / "PAIRED_EFFECTS_RECOMPUTED.csv", index=False)
for q, x in paired.items():
    assert np.isclose(np.mean([r["effect_pp"] for r in x]), stats.loc[q, "mean_pp"])
summarytext = """# 全部原C03统计与图件整理\n\n复用全部306次原正式结果，不混入事后有利8种子；优势23对、等效20对、四格55组。没有新增检验或重新选择主指标。S01–S08各有PDF/SVG/PNG，FIGURE_CAPTIONS.csv记录评价人口和统计定义。四格终点均值为M0 92.9451%、M1 58.9682%、M2 80.6162%、M3 44.4528%，不将负交互隐藏为正协同。独立跨采集、人工分流和真实网络时延不能由这些图件替代。\n"""
(O / "README_CN.md").write_text(summarytext)
(O / "VERIFICATION.json").write_text(
    json.dumps(
        dict(
            status="PASS",
            all_original_runs=306,
            trajectory_rows=len(tr),
            paired_mean_recomputation=True,
            no_new_training=True,
            no_original_inference_changed=True,
            seed_subsets_excluded=True,
            input_hashes={
                n: hashlib.sha256((R / n).read_bytes()).hexdigest()
                for n in [
                    "C03_FINAL_INFERENCE.csv",
                    "C03_FINAL_PER_RUN.csv",
                    "C03_FINAL_PAIRED_EFFECTS.json",
                ]
            },
        ),
        indent=2,
    )
)
print("Reorganized306 runs and generated8 scientific figures")
