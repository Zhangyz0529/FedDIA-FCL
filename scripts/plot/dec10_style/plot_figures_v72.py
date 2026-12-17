"""Draw Figures2–9 from immutable records. No Fig1, training, or seed selection.
H is reconstructed from actual selected per-seed evaluation/communication files.
Final manuscript compilation is not asserted when v72 TeX is unavailable.
"""

import argparse, csv, hashlib, json, re, shutil, sys, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageOps, ImageDraw
from style_v72 import COL, MARK, NAME, apply_style, grid, panel_label, cap_line, legend

CAP = 37208796 / 2**20
SPEC = {
    2: ("tradeoff", "fig01_fixed_schedule_tradeoff"),
    3: ("commoncap", "fig02_common_cap_tradeoff"),
    4: ("external-fixed", "fig07_external_fixed_schedule"),
    5: ("af-resource", "fig08_af_resource_sensitivity"),
    6: ("factorial", "fig03_update_replay_trajectories"),
    7: ("buffers", "fig04_buffer_class_coverage"),
    8: ("old-recall", "fig05_old_attack_type_recall"),
    9: ("allocation", "fig06_allocation_acquisition_catchup"),
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def dump(p, x):
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def csvout(p, rows):
    if rows:
        pd.DataFrame(rows).to_csv(p, index=False)


class Plotter:
    def __init__(self, project, out, tables):
        self.P = project
        self.O = out
        self.sources = []
        self.stats = []
        self.maps = []
        self.captions = []
        self.manifest = []
        self.checks = []
        self.recorded = set()
        self.uses = {}
        self.widths = []
        for name in ["data", "previews"]:
            (out / name).mkdir(parents=True, exist_ok=True)
        self.per = self.load(tables / "main_per_seed.csv")
        self.tr = self.load(tables / "fixed_task_trajectories.csv")
        self.buf = self.load(tables / "buffer_class_counts.csv")
        self.rec = self.load(tables / "old_task_attack_recall.csv")
        # Recover H from selected run IDs, never from a mean/SD or a fake seed list.
        H = project / "supplementary_data/v62_C_results_20261208_v1/C03_H_budget"
        jobs = read(H / "selected_runs.json")
        assert len(jobs) == 3
        hs = []
        bindings = []
        sourcehash = read(
            project
            / "supplementary_data/session_retraining_20261205_v1/core/data_manifests.json"
        )["CIC_IDS"]["data_sha256"]
        for j in jobs:
            r = H / "runs" / j["id"]
            ep = r / "evaluation.json"
            tp = r / "training_result.json"
            e = read(ep)
            t = read(tp)
            assert (
                j["arm"] == "H"
                and j["schedule"] == [8, 8, 8]
                and t["data_sha256"] == sourcehash
                and t["duplex_bytes"] <= 37208796
            )
            for path in [ep, tp, r / "job.json"]:
                self.sources.append(
                    dict(
                        path=str(path), sha256=sha(path), role="H selected original run"
                    )
                )
            hs.append(
                dict(
                    namespace="classifier_head_budget",
                    run=j["id"],
                    dataset="CIC_IDS",
                    arm="H",
                    role="budget_final",
                    seed=j["seed"],
                    schedule="8/8/8",
                    pooled_f1_percent=e["final_pooled_f1_percent"],
                    duplex_bytes=t["duplex_bytes"],
                )
            )
            bindings.append(
                dict(
                    seed=j["seed"],
                    run=j["id"],
                    evaluation=str(ep),
                    evaluation_sha256=sha(ep),
                    training_result=str(tp),
                    training_sha256=sha(tp),
                    source_data_sha256=t["data_sha256"],
                )
            )
        self.h = pd.DataFrame(hs).sort_values("seed")
        assert list(self.h.seed) == [42, 43, 123]
        self.h.to_csv(out / "data/H_selected_per_seed_reconstructed.csv", index=False)
        csvout(out / "data/H_RUN_BINDINGS.csv", bindings)

    def load(self, p):
        self.sources.append(dict(path=str(p), sha256=sha(p), role="frozen input table"))
        shutil.copy2(p, self.O / "data" / p.name)
        return pd.read_csv(p)

    def select(self, ns, ds, k, roles):
        return self.per[
            (self.per.namespace == ns)
            & (self.per.dataset == ds)
            & (self.per.arm == k)
            & self.per.role.isin(roles)
        ].sort_values("seed")

    def record(self, n, df, metric, key):
        assert len(df) == 3 and list(sorted(df.seed)) == [42, 43, 123], (
            n,
            key,
            len(df),
        )
        token = (n, key, metric)
        assert token not in self.recorded, token
        self.recorded.add(token)
        v = df[metric].to_numpy(float)
        assert np.isfinite(v).all()
        self.stats.append(
            dict(
                manuscript_fig=n,
                series=key,
                metric=metric,
                n=3,
                mean=float(v.mean()),
                sample_sd=float(v.std(ddof=1)),
                seed_values=json.dumps(dict(zip(df.seed.astype(str), v.tolist()))),
            )
        )
        if "run" in df:
            for _, r in df.iterrows():
                self.maps.append(
                    dict(
                        manuscript_fig=n,
                        series=key,
                        run=r.run,
                        namespace=r.namespace,
                        seed=int(r.seed),
                        schedule=r.get("schedule", ""),
                    )
                )
        return v.mean(), v.std(ddof=1)

    def point(self, ax, df, k, n, record=True):
        if record:
            mu, sd = self.record(n, df, "pooled_f1_percent", k)
        else:
            mu, sd = df.pooled_f1_percent.mean(), df.pooled_f1_percent.std(ddof=1)
        x = df.duplex_bytes.to_numpy() / 2**20
        y = df.pooled_f1_percent.to_numpy()
        ax.scatter(
            x, y, s=10, marker="o", color=COL[k], alpha=0.35, linewidths=0, zorder=2
        )
        ax.errorbar(
            x.mean(),
            mu,
            yerr=sd,
            fmt=MARK[k],
            ms=5.5,
            mfc="white" if k == "ReFed" else COL[k],
            mec=COL[k],
            mew=0.9,
            color=COL[k],
            elinewidth=0.9,
            capsize=2.5,
            capthick=0.8,
            zorder=4,
        )

    def save(
        self,
        fig,
        n,
        caption,
        data_files,
        cohort="Original three-seed Protocol A",
        seeds="42;43;123",
    ):
        label, stem = SPEC[n]
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bbox = fig.get_tightbbox(renderer).padded(0.02)
        # One common export rectangle keeps PDF/SVG/PNG at the same physical size.
        # Scale only the rectangle around its center to exact 7.2in width, without
        # rasterizing or shrinking any text. This adds/removes blank horizontal margins.
        cx = (bbox.x0 + bbox.x1) / 2
        from matplotlib.transforms import Bbox

        if bbox.width > 7.2:
            raise RuntimeError(
                f"Figure{n} content wider than7.2in: {bbox.width:.3f}; reflow layout"
            )
        export = Bbox.from_extents(cx - 3.6, bbox.y0, cx + 3.6, bbox.y1)
        for ext in ["pdf", "svg", "png"]:
            fig.savefig(
                self.O / f"{stem}.{ext}",
                dpi=600 if ext == "png" else None,
                bbox_inches=export,
                pad_inches=0,
                facecolor="white",
            )
        data_sha = {f: sha(self.O / "data" / f) for f in data_files}
        row = dict(
            manuscript_fig=n,
            tex_label="fig:" + label,
            stem=stem,
            caption=caption,
            data_files=";".join(data_files),
            data_sha=json.dumps(data_sha),
            cohort=cohort,
            seeds=seeds,
            status="READY_DATA_VERIFIED_TEX_BINDING_UNVERIFIED",
        )
        self.manifest.append(row)
        self.captions.append(row)
        self.widths.append(
            dict(
                manuscript_fig=n,
                width_in=export.width,
                height_in=export.height,
                minimum_declared_font_pt=7.0,
                final_tex_identity_verified=False,
            )
        )
        plt.close(fig)

    def tradeoff(self, n):
        if n == 2:
            groups = (
                [
                    (k, self.select("core", "CIC_IDS", k, ["fixed"]))
                    for k in ["M1", "M2", "M3", "M4", "M5", "M6"]
                ]
                + [
                    (k, self.select(ns, "CIC_IDS", k, [role]))
                    for k, ns, role in [
                        ("FIFO", "fifo_lwf", "fifo"),
                        ("LWF", "fifo_lwf", "external_fixed"),
                        ("RESERVOIR", "reservoir", "reservoir"),
                        ("FedCLASS", "recent_externals", "fixed"),
                        ("ReFed", "recent_externals", "fixed"),
                    ]
                ]
                + [("M0", self.select("core", "CIC_IDS", "M0", ["fixed"]))]
            )
            size = (7.2, 4.8)
            bottom = 0.29
            zoomkeys = ["M0", "M4", "M5", "FIFO", "RESERVOIR", "FedCLASS", "ReFed"]
            yl = (79, 100.5)
            xl = (20, 27)
        else:
            groups = (
                [
                    (k, self.select("core", "CIC_IDS", k, ["budget_final"]))
                    for k in ["M2", "M4", "M5", "M6"]
                ]
                + [
                    (
                        "LWF",
                        self.select("fifo_lwf", "CIC_IDS", "LWF", ["external_budget"]),
                    )
                ]
                + [
                    (k, self.select("recent_externals", "CIC_IDS", k, ["budget_final"]))
                    for k in ["FedCLASS", "ReFed"]
                ]
                + [
                    (
                        "ReFed_opt",
                        self.select(
                            "executed_reuse/optimized",
                            "CIC_IDS",
                            "ReFed",
                            ["budget_final"],
                        ),
                    ),
                    ("H", self.h),
                    ("M0", self.select("core", "CIC_IDS", "M0", ["budget_final"])),
                ]
            )
            size = (7.2, 4.4)
            bottom = 0.32
            zoomkeys = ["M0", "FedCLASS", "H", "M4", "M5", "ReFed", "ReFed_opt"]
            yl = (90, 100.5)
            xl = (30.8, 35.8)
        fig, axes = plt.subplots(
            1, 2, figsize=size, gridspec_kw={"width_ratios": [1.05, 1]}
        )
        fig.subplots_adjust(left=0.09, right=0.98, bottom=bottom, top=0.88, wspace=0.28)
        for k, d in groups:
            self.point(axes[0], d, k, n)
        for k, d in groups:
            if k in zoomkeys:
                self.point(axes[1], d, k, n, record=False)
        axes[0].set(
            xlim=(14.5, 52) if n == 2 else (25.5, 36.3),
            ylim=(30, 103) if n == 2 else (55, 103),
            ylabel="Terminal pooled macro-F1 (%)",
        )
        axes[1].set(xlim=xl, ylim=yl)
        for ax, lab in zip(axes, ["(a) Full comparison", "(b) Detail"]):
            grid(ax)
            panel_label(ax, lab)
            ax.set_xlabel("Duplex communication (MiB)")
        if n == 3:
            for ax in axes:
                cap_line(ax, CAP)
        legend(fig, [k for k, _ in groups], ncol=3)
        records = pd.concat([d.assign(display_method=k) for k, d in groups])
        fname = f"fig{n:02d}_source_rows.csv"
        records.to_csv(self.O / "data" / fname, index=False)
        cap = (
            "Current CIC-IDS2017 fixed5/5/5. Full comparison and a separate detail panel retain true executed byte coordinates; no communication jitter. AF-FCL512 is shown in Figure5."
            if n == 2
            else "Current CIC-IDS2017 validation-selected policies. Includes classifier-matched H with actual selected8/8/8 runs. Full comparison and a separate high-F1 detail panel; dashed lines show the37,208,796-byte cap. All ten methods and30 seed observations remain in panel(a)."
        )
        cap += " Small circles are individual training seeds; method markers and bars show means and sample SD over42/43/123. Detail panels do not duplicate statistical records."
        self.save(
            fig,
            n,
            cap,
            [fname, "main_per_seed.csv"]
            + (
                ["H_selected_per_seed_reconstructed.csv", "H_RUN_BINDINGS.csv"]
                if n == 3
                else []
            ),
        )

    def external(self):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.24, top=0.87, wspace=0.12)
        order = ["M4", "M5", "FedCLASS", "ReFed", "AFFCL", "M0"]
        short = [
            "Plain\n+ ER",
            "Adapted\nDER++",
            "FedCLASS",
            "Re-Fed",
            "AF-FCL\n512",
            "FedDIA\n(Ours)",
        ]
        for ax, ds, label in zip(
            axes, ["CIC_IDS", "USTC"], ["(a) CIC-IDS2017", "(b) USTC-TFC2016"]
        ):
            for i, k in enumerate(order):
                d = self.select(
                    "core" if k.startswith("M") else "recent_externals",
                    ds,
                    k,
                    ["fixed", "cross_dataset"],
                )
                mu, sd = self.record(4, d, "pooled_f1_percent", ds + "/" + k)
                ax.scatter(
                    i + np.array([-0.065, 0, 0.065]),
                    d.pooled_f1_percent,
                    s=10,
                    alpha=0.35,
                    color=COL[k],
                    linewidths=0,
                )
                ax.errorbar(
                    i, mu, yerr=sd, fmt=MARK[k], color=COL[k], ms=5.5, capsize=2.5
                )
                if k in ["M0", "FedCLASS"]:
                    ax.annotate(
                        f"{mu:.2f}",
                        (i, mu),
                        xytext=(0, 10),
                        textcoords="offset points",
                        ha="center",
                        fontsize=7,
                    )
            ax.set(xticks=range(6), xticklabels=short, ylim=(0, 105))
            ax.tick_params(axis="x", labelsize=7)
            grid(ax)
            panel_label(ax, label)
        axes[0].set_ylabel("Terminal pooled macro-F1 (%)")
        axes[1].tick_params(labelleft=False)
        self.save(
            fig,
            4,
            "Fixed5/5/5 on current CIC and USTC paired-input populations. Small points show individual seeds; method markers/bars show three-seed mean/sample SD. External names denote traffic-representation adaptations. The common vertical scale starts at0; historical CICDoH is not mixed into these panels.",
            ["main_per_seed.csv"],
        )

    def af(self):
        configs = [
            ("M0", self.select("core", "CIC_IDS", "M0", ["fixed"])),
            ("AFFCL", self.select("recent_externals", "CIC_IDS", "AFFCL", ["fixed"])),
            (
                "AFsmall",
                self.select("executed_reuse/af_small", "CIC_IDS", "AFFCL", ["fixed"]),
            ),
        ]
        fig, axes = plt.subplots(
            1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1, 1.18]}
        )
        fig.subplots_adjust(left=0.09, right=0.97, bottom=0.23, top=0.83, wspace=0.70)
        for i, (k, d) in enumerate(configs):
            mu, sd = self.record(5, d, "pooled_f1_percent", k)
            axes[0].scatter(
                i + np.array([-0.065, 0, 0.065]),
                d.pooled_f1_percent,
                s=10,
                color=COL[k],
                alpha=0.35,
                linewidths=0,
            )
            axes[0].errorbar(i, mu, yerr=sd, fmt=MARK[k], color=COL[k], ms=5.5)
            xx = d.duplex_bytes.to_numpy() / 2**20
            axes[1].scatter(xx, [i] * 3, s=12, color=COL[k], alpha=0.35)
            axes[1].plot(xx.mean(), i, MARK[k], color=COL[k], ms=6)
            axes[1].annotate(
                f"{xx.mean():,.2f}",
                (xx.mean(), i),
                xytext=(5, -12),
                textcoords="offset points",
                fontsize=7,
            )
        axes[0].set(
            xticks=range(3),
            xticklabels=["FedDIA\n(Ours)", "AF-FCL\n512", "AF-FCL\n16"],
            ylim=(0, 105),
            ylabel="Terminal pooled macro-F1 (%)",
        )
        grid(axes[0])
        axes[1].set(
            yticks=range(3),
            yticklabels=["FedDIA", "AF-FCL 512", "AF-FCL 16"],
            xlim=(15, 5000),
            ylim=(-0.6, 2.6),
            xlabel="Duplex communication (MiB, log)",
        )
        axes[1].invert_yaxis()
        axes[1].set_xscale("log")
        axes[1].grid(axis="x")
        cap_line(axes[1], CAP, label_y=1.18)
        panel_label(axes[0], "(a) Classification")
        panel_label(axes[1], "(b) Communication")
        self.save(
            fig,
            5,
            "CIC fixed5/5/5 AF-FCL resource sensitivity. Panel(a): individual seeds and three-seed mean/sample SD. Panel(b): actual mean and individual duplex-byte coordinates on a logarithmic point axis, not log-length bars. Flow hidden16 is resource-selected, not accuracy-optimal. The cap applies to the reported configurations, not the method family universally.",
            ["main_per_seed.csv"],
        )

    def factorial(self):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True)
        fig.subplots_adjust(left=0.085, right=0.985, bottom=0.28, top=0.83, wspace=0.16)
        encoding = {
            k: (
                "#0072B2" if k in ["M0", "M1"] else "#D55E00",
                "o" if k in ["M0", "M2"] else "s",
                "-" if k in ["M0", "M1"] else "--",
            )
            for k in ["M0", "M1", "M2", "M3"]
        }
        for ki, k in enumerate(encoding):
            d = self.tr[
                (self.tr.namespace == "core")
                & (self.tr.dataset == "CIC_IDS")
                & (self.tr.role == "fixed")
                & (self.tr.arm == k)
            ]
            co, mk, ls = encoding[k]
            for ax, t in zip(axes[:2], [1, 2]):
                vv = [
                    self.record(
                        6,
                        d[(d.task == t) & (d.stage == s)].sort_values("seed"),
                        "macro_f1_percent",
                        f"{k}/fixedT{t}/stage{s}",
                    )
                    for s in range(t, 4)
                ]
                ax.errorbar(
                    range(t, 4),
                    [v[0] for v in vv],
                    yerr=[v[1] for v in vv],
                    color=co,
                    marker=mk,
                    ls=ls,
                    ms=4,
                    capsize=2,
                )
            for t in [2, 3]:
                mu, sd = self.record(
                    6,
                    d[(d.task == t) & (d.stage == t)].sort_values("seed"),
                    "macro_f1_percent",
                    f"{k}/acquisition{t}",
                )
                axes[2].errorbar(
                    t + (ki - 1.5) * 0.07,
                    mu,
                    yerr=sd,
                    fmt=mk,
                    color=co,
                    ms=4,
                    capsize=2,
                )
        shared = self.tr[
            (self.tr.namespace == "core")
            & (self.tr.dataset == "CIC_IDS")
            & (self.tr.role == "fixed")
            & (self.tr.arm == "M0")
            & (self.tr.task == 1)
            & (self.tr.stage == 1)
        ].sort_values("seed")
        mu, sd = self.record(6, shared, "macro_f1_percent", "shared_task1_acquisition")
        axes[2].errorbar(1, mu, yerr=sd, fmt="D", color="#222222", ms=4, capsize=2)
        axes[2].annotate(
            "Shared Task 1",
            (1, mu),
            xytext=(5, -26),
            textcoords="offset points",
            fontsize=7,
        )
        for i, ax in enumerate(axes):
            ax.set(
                ylim=(20, 105),
                xticks=[2, 3] if i == 1 else [1, 2, 3],
                xlabel="Checkpoint after task" if i < 2 else "Task at first completion",
            )
            panel_label(
                ax,
                ["(a) Fixed Task 1", "(b) Fixed Task 2", "(c) Initial Acquisition"][i],
            )
            grid(ax)
        axes[0].set_ylabel("Macro-F1 (%)")
        from matplotlib.lines import Line2D

        handles = [
            Line2D(
                [],
                [],
                color=encoding[k][0],
                marker=encoding[k][1],
                ls=encoding[k][2],
                label=NAME[k],
                ms=4,
            )
            for k in encoding
        ]
        fig.legend(
            handles=handles,
            ncol=4,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.01),
            frameon=False,
            handlelength=1.2,
            columnspacing=0.9,
            handletextpad=0.4,
        )
        self.save(
            fig,
            6,
            "Current CIC fixed5/5/5 update–replay controls. (a,b) fixed task populations across checkpoints; (c) first-completion acquisition. Color/line distinguish full versus frozen updates; circle/square distinguish replay/no replay. Shared Task1 acquisition is a black diamond. Means/sample SD over three seeds; panel(c) uses categorical display offsets. Later tasks contain recurring classes.",
            ["fixed_task_trajectories.csv"],
        )

    def buffers(self):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.8), sharey=True)
        fig.subplots_adjust(left=0.12, right=0.90, bottom=0.29, top=0.85, wspace=0.15)
        classes = ["BENIGN", "DDoS", "DoS", "FTP-Patator", "PortScan", "SSH-Patator"]
        cmap = plt.get_cmap("Blues").copy()
        cmap.set_bad("#D7D7D7")
        missing = {}
        for ai, (ax, k) in enumerate(zip(axes, ["FIFO", "RESERVOIR", "M0"])):
            mat = np.zeros((9, 6))
            seen = np.zeros((9, 6), bool)
            kk = self.buf[self.buf.arm == k]
            missing[k] = int(((kk.seen == True) & (kk["count"] == 0)).sum())
            for t in [1, 2, 3]:
                for c in [0, 1, 2]:
                    for j, cl in enumerate(classes):
                        dd = kk[
                            (kk.task == t) & (kk.client == c) & (kk.class_name == cl)
                        ].sort_values("seed")
                        assert len(dd) == 3 and list(dd.seed) == [42, 43, 123]
                        mat[(t - 1) * 3 + c, j] = dd["count"].mean()
                        seen[(t - 1) * 3 + c, j] = bool(dd.seen.iloc[0])
            ax.set_facecolor("#D7D7D7")
            im = ax.pcolormesh(
                np.arange(7) - 0.5,
                np.arange(10) - 0.5,
                np.ma.masked_where(~seen, mat),
                vmin=0,
                vmax=240,
                cmap=cmap,
                shading="flat",
                edgecolors="white",
                linewidth=0.4,
                rasterized=False,
            )
            ax.set(
                ylim=(8.5, -0.5),
                xlim=(-0.5, 5.5),
                xticks=range(6),
                xticklabels=["Benign", "DDoS", "DoS", "FTP", "PortScan", "SSH"],
                yticks=range(9),
                yticklabels=[
                    f"T{t} · {chr(65 + c)}" for t in [1, 2, 3] for c in range(3)
                ],
            )
            for rr in range(9):
                for j in range(6):
                    text = (
                        "—"
                        if not seen[rr, j]
                        else f"{mat[rr, j]:.0f}"
                        if mat[rr, j].is_integer()
                        else f"{mat[rr, j]:.1f}"
                    )
                    box = (
                        {
                            "boxstyle": "square,pad=.12",
                            "fc": "none",
                            "ec": "#333333",
                            "lw": 0.7,
                        }
                        if seen[rr, j] and mat[rr, j] == 0
                        else None
                    )
                    ax.text(
                        j,
                        rr,
                        text,
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white"
                        if seen[rr, j] and mat[rr, j] > 130
                        else "#222222",
                        bbox=box,
                    )
            for y in [2.5, 5.5]:
                ax.axhline(y, color="#333333", lw=0.8)
            ax.tick_params(axis="x", labelsize=7)
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
            ax.tick_params(axis="y", labelsize=7, labelleft=ai == 0)
            panel_label(
                ax, ["(a) FIFO ER", "(b) Reservoir ER", "(c) FedDIA (Ours)"][ai]
            )
        cax = fig.add_axes([0.925, 0.32, 0.015, 0.49])
        cb = fig.colorbar(im, cax=cax, ticks=[0, 60, 120, 180, 240])
        cb.set_label("Mean retained records", fontsize=7.5)
        cb.ax.tick_params(labelsize=7)
        cb.solids.set_rasterized(False)
        fig.text(
            0.12,
            0.13,
            "—  Not yet seen locally",
            fontsize=7,
            bbox={"fc": "#D7D7D7", "ec": "none", "pad": 2},
        )
        fig.text(
            0.48,
            0.13,
            "0",
            fontsize=7,
            bbox={"boxstyle": "square,pad=.15", "fc": "none", "ec": "#333333"},
        )
        fig.text(0.505, 0.13, "Previously seen, absent", fontsize=7)
        fig.text(
            0.5,
            0.045,
            f"Missing seen-class entries: FIFO {missing['FIFO']}/81 · Reservoir {missing['RESERVOIR']}/81 · FedDIA {missing['M0']}/81",
            ha="center",
            fontsize=7,
        )
        self.checks.append(
            dict(check="buffer_absent_counts_from_individual_seeds", counts=missing)
        )
        self.save(
            fig,
            7,
            "Replay class coverage on current CIC fixed5/5/5. Cells are three-seed mean retained counts, shared scale0–240; gray dash denotes locally unseen classes and a boxed zero denotes previously seen but absent in all three displayed buffers at that cell. Missing-entry totals use individual-seed records, not rounded means. Task separators and client rows are explicit. Record order is frozen input order, not authenticated chronological arrival.",
            ["buffer_class_counts.csv"],
        )

    def recalls(self):
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True, sharey=True)
        fig.subplots_adjust(
            left=0.10, right=0.98, bottom=0.15, top=0.91, hspace=0.32, wspace=0.10
        )
        order = ["M1", "LWF", "FIFO", "RESERVOIR", "M0"]
        short = ["No\nreplay", "Fed-LwF", "FIFO", "Reservoir", "FedDIA\n(Ours)"]
        for ai, (ax, cl) in enumerate(
            zip(axes.flat, ["DDoS", "DoS", "FTP-Patator", "PortScan"])
        ):
            for i, k in enumerate(order):
                d = self.rec[
                    (self.rec.dataset == "CIC_IDS")
                    & (self.rec.arm == k)
                    & self.rec.role.isin(
                        ["fixed", "external_fixed", "fifo", "reservoir"]
                    )
                    & self.rec.namespace.isin(["core", "fifo_lwf", "reservoir"])
                    & (self.rec.class_name == cl)
                ].sort_values("seed")
                mu, sd = self.record(8, d, "recall_percent", cl + "/" + k)
                ax.scatter(
                    i + np.array([-0.07, 0, 0.07]),
                    d.recall_percent,
                    s=10,
                    alpha=0.35,
                    color=COL[k],
                    linewidths=0,
                )
                # Accuracy/recall uncertainty may extend below0. Clip only the visual
                # lower error arm at the natural boundary; record unmodified sample SD.
                ax.errorbar(
                    i,
                    mu,
                    yerr=np.array([[min(mu, sd)], [sd]]),
                    fmt=MARK[k],
                    color=COL[k],
                    ms=5,
                    capsize=2.5,
                )
            ax.set(
                xticks=range(5),
                xticklabels=short,
                ylim=(0, 105),
                yticks=[0, 25, 50, 75, 100],
            )
            ax.tick_params(
                labelbottom=ai >= 2, labelleft=ai % 2 == 0, axis="both", labelsize=7
            )
            panel_label(ax, f"({chr(97 + ai)}) {cl}")
            grid(ax)
        for ax in axes[:, 0]:
            ax.set_ylabel("Correct attack-type recall (%)")
        self.save(
            fig,
            8,
            "Terminal correct attack-type recall on fixed Tasks1–2 of current CIC5/5/5; Task3 current records excluded. Small points: individual seeds; markers/bars: three-seed mean/sample SD. Axes begin at0; lower error arms are visually clipped at the natural0 boundary, while full SD is retained in PLOTTED_STATISTICS.csv. Labels require multiclass argmax equal to truth. Shared FTP100% values are retained; SSH belongs to Task3.",
            ["old_task_attack_recall.csv"],
        )

    def allocation(self):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.19, top=0.84, wspace=0.30)
        sched = ["9/5/5", "5/7/7"]
        cc = ["#0072B2", "#D55E00"]
        mk = ["o", "s"]
        for schedule, co, marker in zip(sched, cc, mk):
            d = self.tr[
                (self.tr.namespace == "allocation")
                & (self.tr.schedule == schedule)
                & (self.tr.task == 1)
            ]
            vv = [
                self.record(
                    9,
                    d[d.stage == s].sort_values("seed"),
                    "macro_f1_percent",
                    schedule + f"/fixedTask1/stage{s}",
                )
                for s in [1, 2, 3]
            ]
            axes[0].errorbar(
                [1, 2, 3],
                [v[0] for v in vv],
                yerr=[v[1] for v in vv],
                color=co,
                marker=marker,
                capsize=2.5,
                label=schedule,
            )
        for seed in [42, 43, 123]:
            vals = [
                self.per[
                    (self.per.namespace == "allocation")
                    & (self.per.seed == seed)
                    & (self.per.schedule == schedule)
                ].pooled_f1_percent.item()
                for schedule in sched
            ]
            axes[1].plot([0, 1], vals, color="#BDBDBD", lw=0.7, alpha=0.9, zorder=1)
        for i, (schedule, co, marker) in enumerate(zip(sched, cc, mk)):
            d = self.per[
                (self.per.namespace == "allocation") & (self.per.schedule == schedule)
            ].sort_values("seed")
            mu, sd = self.record(9, d, "pooled_f1_percent", schedule + "/terminal")
            axes[1].scatter(
                np.repeat(i, 3), d.pooled_f1_percent, s=12, color=co, alpha=0.4
            )
            axes[1].errorbar(i, mu, yerr=sd, fmt=marker, color=co, ms=6, capsize=3)
        axes[0].set(
            xticks=[1, 2, 3],
            xlabel="Checkpoint after task",
            ylabel="Fixed Task 1 macro-F1 (%)",
            ylim=(35, 103),
        )
        axes[0].legend(frameon=False, fontsize=7)
        axes[1].set(
            xticks=[0, 1],
            xticklabels=sched,
            xlim=(-0.35, 1.35),
            ylim=(85, 100),
            ylabel="Terminal pooled macro-F1 (%)",
        )
        panel_label(axes[0], "(a) Fixed Task 1")
        panel_label(axes[1], "(b) Terminal pooled F1")
        for ax in axes:
            grid(ax)
        self.save(
            fig,
            9,
            "Original three-seed Protocol A allocation comparison, paired by42/43/123. (a) fixed Task1 population after each checkpoint. (b) terminal pooled macro-F1; paired seed lines retained and vertical axis restricted to85–100%. Markers/bars show mean/sample SD. Both policies have19 rounds, but initial communication and replay exposure differ. This is not the later20-seed C03 equivalence experiment.",
            ["main_per_seed.csv", "fixed_task_trajectories.csv"],
            cohort="Original three-seed Protocol A allocation",
        )

    def verify(self):
        csvout(self.O / "figure_manifest_v72.csv", self.manifest)
        csvout(self.O / "FIGURE_CAPTIONS.csv", self.captions)
        csvout(self.O / "PLOTTED_STATISTICS.csv", self.stats)
        csvout(self.O / "FIGURE_TO_RUNS.csv", self.maps)
        dump(self.O / "SOURCE_BINDINGS.json", self.sources)
        ver = []
        for r in self.manifest:
            stem = r["stem"]
            svg = self.O / (stem + ".svg")
            xml = ET.parse(svg)
            raster = sum(el.tag.split("}")[-1] == "image" for el in xml.iter())
            assert raster == 0
            pdf = (self.O / (stem + ".pdf")).read_bytes()
            box = re.search(
                rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", pdf
            )
            assert box
            w = (float(box[3]) - float(box[1])) / 72
            assert abs(w - 7.2) < 0.005
            embedded = b"/FontFile2" in pdf or b"/FontFile3" in pdf
            assert embedded
            im = Image.open(self.O / (stem + ".png"))
            im.resize((im.width // 2, im.height // 2), Image.Resampling.LANCZOS).save(
                self.O / "previews" / (stem + "_50pct.png")
            )
            ImageOps.grayscale(im).resize(
                (im.width // 2, im.height // 2), Image.Resampling.LANCZOS
            ).save(self.O / "previews" / (stem + "_grayscale_50pct.png"))
            ver.append(
                dict(
                    figure=r["manuscript_fig"],
                    SVG_raster_images=raster,
                    PDF_width_inches=w,
                    PDF_embedded_font_stream=embedded,
                    PNG_size=im.size,
                )
            )
        # Contact sheets for human visual inspection, not manuscript assets.
        for gray in [False, True]:
            tiles = []
            for r in self.manifest:
                im = Image.open(self.O / (r["stem"] + ".png")).convert("RGB")
                im.thumbnail((900, 650))
                tile = Image.new("RGB", (940, 710), "white")
                tile.paste(im, ((940 - im.width) // 2, 35))
                ImageDraw.Draw(tile).text(
                    (15, 10),
                    f"Figure {r['manuscript_fig']} · {r['stem']}",
                    fill="black",
                )
                tiles.append(ImageOps.grayscale(tile).convert("RGB") if gray else tile)
            sheet = Image.new("RGB", (1880, 710 * 4), "#EEEEEE")
            for i, tile in enumerate(tiles):
                sheet.paste(tile, ((i % 2) * 940, (i // 2) * 710))
            sheet.save(
                self.O
                / "previews"
                / ("contact_sheet_grayscale.png" if gray else "contact_sheet.png")
            )
        dump(
            self.O / "VERIFICATION.json",
            dict(
                status="PASS_DATA_AND_EXPORT_CHECKS",
                v72_compiled_binding_verified=False,
                reason="v72 TeX/PDF not present locally; stems follow supplied output contract and checked v69 sequence",
                figures_generated=list(range(2, 10)),
                Fig1_generated=False,
                Fig10_11_generated=False,
                H_per_seed_recovered_from_actual_runs=True,
                H_original_missing_filename_not_claimed_recovered=True,
                stats_unique=len(self.recorded) == len(self.stats),
                statistics_rows=len(self.stats),
                actual_font=font_manager.findfont(
                    font_manager.FontProperties(family=["sans-serif"])
                ),
                Arial_resolution=font_manager.findfont(
                    "Arial", fallback_to_default=True
                ),
                pdf_tools="pdffonts/pdfinfo unavailable; inspected PDF MediaBox and embedded font-stream references directly",
                font_scan="actual figure text>=7pt by configured sizes; no claim of pdffonts full font inventory",
                figures=ver,
                checks=self.checks,
                visual_review_status="AWAITING_CONTACT_SHEET_INSPECTION",
            ),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tables", type=Path)
    a = p.parse_args()
    P = a.project.resolve()
    O = a.output.resolve()
    O.mkdir(parents=True, exist_ok=True)
    apply_style()
    v = Plotter(
        P,
        O,
        a.tables.resolve()
        if a.tables
        else P / "supplementary_data/session_final_delivery_20261205_v1/tables",
    )
    v.tradeoff(2)
    v.tradeoff(3)
    v.external()
    v.af()
    v.factorial()
    v.buffers()
    v.recalls()
    v.allocation()
    v.verify()
    print("Generated8 figures, PDF/SVG/PNG; H sourced from actual three runs. No Fig1.")


if __name__ == "__main__":
    main()
