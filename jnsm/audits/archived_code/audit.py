"""Cross-batch checkpoint/data/batch audit and actual replay-memory analysis.

Uses saved artifacts on CPU. Never chooses or replaces a training result.
"""

import argparse, ast, difflib, hashlib, json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

torch.set_num_threads(2)

p = argparse.ArgumentParser()
p.add_argument("--project", type=Path, required=True)
a = p.parse_args()
S = a.project.resolve() / "supplementary_data"
R = S / "resource_sensitivity_20261216_v1"
A = S / "session_retraining_20261205_v1/core"
B = R / "conditions/baseline_C3_B240"
O = S / "overlap_memory_audit_20261216_v1"
O.mkdir(exist_ok=True)
executed = (
    a.project.resolve()
    / "public_code_preparation_20261209/FedDIA-code/snapshots/M4_original"
)
sources = []


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    sources.append(dict(path=str(p), sha256=sha(p)))
    return json.loads(p.read_text())


def save(name, rows):
    pd.DataFrame(rows).to_csv(O / name, index=False)


def state(p):
    sources.append(dict(path=str(p), sha256=sha(p)))
    x = torch.load(p, map_location="cpu")
    return x.get("state_dict", x)


def thash(x):
    h = hashlib.sha256()
    for k in sorted(x):
        v = x[k].detach().cpu().contiguous().numpy()
        h.update(k.encode())
        h.update(str((v.shape, str(v.dtype))).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def compare(x, y):
    assert x.keys() == y.keys()
    changed = [k for k in x if not torch.equal(x[k], y[k])]
    return dict(
        tensors_equal=not changed,
        changed_tensors=len(changed),
        max_tensor_abs_error=max(
            [float((x[k].double() - y[k].double()).abs().max()) for k in changed] + [0]
        ),
        old_tensor_sha256=thash(x),
        new_tensor_sha256=thash(y),
    )


# Every archived model/training source file is compared, not just runner hashes.
code = []
for f in sorted(executed.rglob("*.py")):
    rel = f.relative_to(executed)
    g = R / "engine" / rel
    if not g.exists():
        code.append(dict(file=str(rel), old_sha256=sha(f), new_sha256="", equal=False))
        continue
    eq = f.read_bytes() == g.read_bytes()
    code.append(dict(file=str(rel), old_sha256=sha(f), new_sha256=sha(g), equal=eq))
    if not eq:
        diff = "".join(
            difflib.unified_diff(
                f.read_text().splitlines(True),
                g.read_text().splitlines(True),
                fromfile=str(f),
                tofile=str(g),
            )
        )
        (O / ("DIFF_" + str(rel).replace("/", "_") + ".patch")).write_text(diff)
save("CODE_FILE_COMPARISON.csv", code)
(O / "OLD_EXECUTED_VS_LATER_ARCHIVE_RUNNER.patch").write_text(
    "".join(
        difflib.unified_diff(
            (executed / "run_method_suite.py").read_text().splitlines(True),
            (A / "code/run_method_suite.py").read_text().splitlines(True),
            fromfile="old executed snapshot",
            tofile="later archive",
        )
    )
)
oldm = read(A / "data_manifests.json")["CIC_IDS"]
newm = read(B / "data_manifests.json")["CIC_IDS"]
actual_old, actual_new = sha(Path(oldm["data_path"])), sha(Path(newm["data_path"]))
assert actual_old == actual_new == oldm["data_sha256"] == newm["data_sha256"]
manifest = pd.read_csv(Path(newm["sample_manifest_path"]))
maps = {}
for task in [1, 2, 3]:
    for split in ["val", "test"]:
        g = manifest[
            (manifest.task == f"Task_{task}") & (manifest.split == split)
        ].sort_values(["client", "position"])
        maps[task, split] = g
overlap = []
stages = []
batches = []
predchecks = []
trajectories = []
configs = []
losses = []
runnerbindings = []
keys = [
    "hidden_dim",
    "components",
    "freeze_backbone",
    "frozen_trainable",
    "replay_method",
    "rounds_schedule",
    "prior_mode",
    "fixed_updates",
    "label_map",
    "start_task",
]
for seed in [42, 43, 123]:
    for arm in ["M0", "M1", "M2", "M3"]:
        runid = f"CIC_IDS_{arm}_5-5-5_s{seed}"
        old = A / "runs" / runid
        new = B / "runs" / runid
        ot, nt = read(old / "training_result.json"), read(new / "training_result.json")
        assert ot["code_sha256"] == sha(executed / "run_method_suite.py")
        assert nt["code_sha256"] == sha(R / "engine/run_method_suite.py")
        runnerbindings.append(
            dict(
                seed=seed,
                arm=arm,
                old_recorded_runner_sha256=ot["code_sha256"],
                old_exact_runner=str(executed / "run_method_suite.py"),
                old_runner_matched=True,
                new_recorded_runner_sha256=nt["code_sha256"],
                new_exact_runner=str(R / "engine/run_method_suite.py"),
                new_runner_matched=True,
            )
        )
        oe, ne = read(old / "evaluation.json"), read(new / "evaluation.json")
        cfg = {k: ot["metrics"].get(k) == nt["metrics"].get(k) for k in keys}
        assert all(cfg.values())
        configs.extend(
            dict(
                seed=seed,
                arm=arm,
                key=k,
                old=json.dumps(ot["metrics"].get(k)),
                new=json.dumps(nt["metrics"].get(k)),
                equal=v,
            )
            for k, v in cfg.items()
        )
        first = None
        for stage in [1, 2, 3]:
            cmp = compare(
                state(old / f"task_checkpoints/task_{stage}.pth"),
                state(new / f"task_checkpoints/task_{stage}.pth"),
            )
            if first is None and not cmp["tensors_equal"]:
                first = stage
            stages.append(
                dict(
                    seed=seed,
                    arm=arm,
                    stage=stage,
                    old_path=str(old / f"task_checkpoints/task_{stage}.pth"),
                    new_path=str(new / f"task_checkpoints/task_{stage}.pth"),
                    **cmp,
                )
            )
        rr = [read(x / "client_records.json") for x in [old, new]]
        assert len(rr[0]) == len(rr[1]) == 45
        firstloss = None
        for x, y in zip(*rr):
            assert (x["task"], x["round"], x["client"]) == (
                y["task"],
                y["round"],
                y["client"],
            )
            checked = [
                "current_batches_sha256",
                "replay_batches_sha256",
                "optimizer_updates",
                "current_sample_presentations",
                "replay_samples",
            ]
            eq = {k: x[k] == y[k] for k in checked}
            batches.append(
                dict(
                    seed=seed,
                    arm=arm,
                    task=x["task"],
                    round=x["round"],
                    client=x["client"],
                    **{k + "_equal": v for k, v in eq.items()},
                )
            )
            err = abs(x["train_joint_loss_mean"] - y["train_joint_loss_mean"])
            losses.append(
                dict(
                    seed=seed,
                    arm=arm,
                    task=x["task"],
                    round=x["round"],
                    client=x["client"],
                    old_loss=x["train_joint_loss_mean"],
                    new_loss=y["train_joint_loss_mean"],
                    abs_error=err,
                )
            )
            if err > 0 and firstloss is None:
                firstloss = f"T{x['task']}/R{x['round']}/C{x['client']}"
        # Positional old IDs are mapped to immutable source IDs before comparison.
        terminal_old = []
        terminal_new = []
        pooled_y = []
        terminal_changes = 0
        for stage in [1, 2, 3]:
            for task in range(1, stage + 1):
                for split in ["val", "test"]:
                    f, g = (
                        old / f"stage{stage}_task{task}_{split}.npz",
                        new / f"stage{stage}_task{task}_{split}.npz",
                    )
                    with np.load(f, allow_pickle=False) as z:
                        x = {k: z[k] for k in z.files}
                    with np.load(g, allow_pickle=False) as z:
                        y = {k: z[k] for k in z.files}
                    m = maps[task, split]
                    expected = [
                        f"CIC_IDS/Client_{ord(r.client[-1]) - 65}/Task_{task}/{split}/{r.position}"
                        for r in m.itertuples()
                    ]
                    assert x["id"].tolist() == expected
                    ids = m.sample_id.tolist()
                    idx = {i: n for n, i in enumerate(y["id"].tolist())}
                    order = np.array([idx[i] for i in ids])
                    assert len(idx) == len(ids)
                    assert np.array_equal(x["y"], y["y"][order])
                    yp = y["prediction"][order]
                    changes = int((x["prediction"] != yp).sum())
                    predchecks.append(
                        dict(
                            seed=seed,
                            arm=arm,
                            stage=stage,
                            task=task,
                            split=split,
                            samples=len(ids),
                            labels_equal=True,
                            prediction_changes=changes,
                            max_probability_abs_error=float(
                                np.max(
                                    np.abs(
                                        x["probabilities"] - y["probabilities"][order]
                                    )
                                )
                            ),
                            old_prediction_path=str(f),
                            new_prediction_path=str(g),
                        )
                    )
                    if stage == 3 and split == "test":
                        terminal_changes += changes
                        terminal_old.extend(x["prediction"])
                        terminal_new.extend(yp)
                        pooled_y.extend(x["y"])
        of = 100 * f1_score(pooled_y, terminal_old, average="macro", zero_division=0)
        nf = 100 * f1_score(pooled_y, terminal_new, average="macro", zero_division=0)
        assert (
            abs(of - oe["final_pooled_f1_percent"]) < 1e-9
            and abs(nf - ne["final_pooled_f1_percent"]) < 1e-9
        )
        overlap.append(
            dict(
                seed=seed,
                arm=arm,
                old_f1=of,
                new_f1=nf,
                new_minus_old_pp=nf - of,
                old_gpu=ot["gpu"],
                new_gpu=nt["gpu"],
                same_gpu_model=ot["gpu"] == nt["gpu"],
                first_different_checkpoint_stage=first or "none",
                first_nonzero_logged_loss_difference=firstloss or "none",
                terminal_prediction_changes=terminal_changes,
                data_bytes_equal=True,
                recorded_config_equal=True,
                all_current_batch_hashes_equal=all(
                    x["current_batches_sha256"] == y["current_batches_sha256"]
                    for x, y in zip(*rr)
                ),
                all_replay_batch_hashes_equal=all(
                    x["replay_batches_sha256"] == y["replay_batches_sha256"]
                    for x, y in zip(*rr)
                ),
                old_initial_state_hash="NOT_SAVED",
                new_initial_state_hash="NOT_SAVED",
                old_run=str(old),
                new_run=str(new),
            )
        )
        for batch, e in [("old", oe), ("new", ne)]:
            for r in e["trajectory"]:
                trajectories.append(dict(batch=batch, seed=seed, arm=arm, **r))
for name, rows in [
    ("OVERLAP_12_CONFIGURATIONS.csv", overlap),
    ("CHECKPOINT_TENSOR_COMPARISON.csv", stages),
    ("BATCH_COMPARISON_540_CALLS.csv", batches),
    ("ALIGNED_PREDICTION_COMPARISON.csv", predchecks),
    ("RECORDED_CONFIGURATION_COMPARISON.csv", configs),
    ("TRAINING_LOSS_COMPARISON.csv", losses),
    ("OLD_NEW_STAGE_TRAJECTORIES.csv", trajectories),
]:
    save(name, rows)
save("EXECUTED_RUNNER_BINDINGS.csv", runnerbindings)

# The recorded cache files are already independently bound to completed runs.
# Validate each class count against the exact retention rule and training supports.
cache = pd.read_csv(R / "BUFFER_ACTUAL_COUNTS_AND_BYTES.csv")
cover = pd.read_csv(R / "BUFFER_CLASS_COVERAGE.csv")
per = pd.read_csv(R / "PER_RUN_RESULTS.csv")
supports = {}
expected = {}
for K in [3, 5, 10]:
    with (R / f"data/C{K}/dataset.pkl").open("rb") as f:
        data = pickle.load(f)
    for cap in sorted(cache[cache.clients == K].capacity.unique()):
        for c in range(K):
            buf = {}
            seen = set()
            for task in [1, 2, 3]:
                samples = data[f"Client_{chr(65 + c)}"][f"Task_{task}"]["train"]
                cnt = pd.Series([s["label"] for s in samples]).value_counts().to_dict()
                seen.update(cnt)
                for label, n in cnt.items():
                    buf[label] = buf.get(label, 0) + n
                q = max(1, int(cap) // max(1, len(buf)))
                buf = {label: min(n, q) for label, n in buf.items()}
                assert sum(buf.values()) <= cap
                expected[K, int(cap), c, task] = (dict(buf), set(seen), q)
mem = []
for r in cache.itertuples():
    g = cover[
        (cover.condition == r.condition)
        & (cover.seed == r.seed)
        & (cover.arm == r.arm)
        & (cover.task == r.task)
        & (cover.client == r.client)
    ]
    counts, seen, q = expected[r.clients, r.capacity, r.client, r.task]
    for row in g.itertuples():
        assert row.count == counts.get(row.label, 0)
        assert row.seen == (row.label in seen)
    assert int(g["count"].sum()) == r.actual_samples
    represented = int(((g.seen) & (g["count"] > 0)).sum())
    ns = int(g.seen.sum())
    quota_unused = int(r.capacity - len(counts) * q)
    shortage = int(len(counts) * q - r.actual_samples)
    mem.append(
        dict(
            **r._asdict(),
            occupancy_percent=100 * r.actual_samples / r.capacity,
            unused_slots=int(r.capacity - r.actual_samples),
            quota_rounding_unused_slots=quota_unused,
            class_support_shortage_slots=shortage,
            seen_classes=ns,
            represented_seen_classes=represented,
            missing_seen_classes=ns - represented,
            local_seen_class_coverage_percent=100 * represented / ns,
            serialized_MiB=r.serialized_bytes / 2**20,
            packed_payload_MiB=r.packed_payload_bytes / 2**20,
        )
    )
M = pd.DataFrame(mem)
M.to_csv(O / "CACHE_OCCUPANCY_PER_CLIENT_STAGE.csv", index=False)
system = (
    M.groupby(["condition", "seed", "arm", "clients", "capacity", "task"])
    .agg(
        actual_samples=("actual_samples", "sum"),
        serialized_bytes=("serialized_bytes", "sum"),
        packed_payload_bytes=("packed_payload_bytes", "sum"),
        unused_slots=("unused_slots", "sum"),
        quota_rounding_unused_slots=("quota_rounding_unused_slots", "sum"),
        class_support_shortage_slots=("class_support_shortage_slots", "sum"),
        seen_class_client_pairs=("seen_classes", "sum"),
        represented_seen_class_client_pairs=("represented_seen_classes", "sum"),
        missing_seen_class_client_pairs=("missing_seen_classes", "sum"),
        client_records_min=("actual_samples", "min"),
        client_records_max=("actual_samples", "max"),
    )
    .reset_index()
)
system["allowed_records"] = system.clients * system.capacity
system["system_occupancy_percent"] = (
    100 * system.actual_samples / system.allowed_records
)
system["local_seen_class_coverage_percent"] = (
    100 * system.represented_seen_class_client_pairs / system.seen_class_client_pairs
)
system["serialized_MiB"] = system.serialized_bytes / 2**20
system["packed_payload_MiB"] = system.packed_payload_bytes / 2**20
system.to_csv(O / "CACHE_SYSTEM_OCCUPANCY_PER_SEED_STAGE.csv", index=False)
metrics = [
    "actual_samples",
    "system_occupancy_percent",
    "serialized_MiB",
    "packed_payload_MiB",
    "unused_slots",
    "quota_rounding_unused_slots",
    "class_support_shortage_slots",
    "local_seen_class_coverage_percent",
    "missing_seen_class_client_pairs",
]
summary = system.groupby(["condition", "arm", "clients", "capacity", "task"])[
    metrics
].agg(["mean", "std", "min", "max"])
summary.columns = ["_".join(c) for c in summary.columns]
summary = summary.reset_index()
summary.to_csv(O / "CACHE_SYSTEM_SUMMARY.csv", index=False)
cover.to_csv(O / "CACHE_CLASS_COVERAGE_RAW.csv", index=False)
# Replay buffers are identical for M0 and M2 despite different learned models.
cols = ["condition", "seed", "task", "client", "label"]
x = cover[cover.arm == "M0"].set_index(cols).sort_index()
y = cover[cover.arm == "M2"].set_index(cols).sort_index()
assert x.index.equals(y.index) and np.array_equal(x["count"], y["count"])
# Compare existing retention policies on their original, separate3-seed cohort.
oldcover = pd.read_csv(
    S / "session_final_delivery_20261205_v1/tables/buffer_class_counts.csv"
)
oc = []
for (arm, seed, task, client), g in oldcover.groupby(["arm", "seed", "task", "client"]):
    ns = int(g.seen.sum())
    missing = int(((g.seen) & (g["count"] == 0)).sum())
    oc.append(
        dict(
            arm=arm,
            seed=seed,
            task=task,
            client=client,
            actual_records=int(g["count"].sum()),
            seen_classes=ns,
            missing_seen_classes=missing,
            local_seen_class_coverage_percent=100 * (ns - missing) / ns,
        )
    )
save("ORIGINAL_THREE_SEED_POLICY_COVERAGE.csv", oc)
pd.DataFrame(sources).drop_duplicates().to_csv(O / "SOURCE_BINDINGS.csv", index=False)
ver = dict(
    status="PASS",
    overlap_pairs=12,
    nonzero_terminal_differences=int(
        sum(abs(x["new_minus_old_pp"]) > 1e-9 for x in overlap)
    ),
    data_bytes_equal=True,
    recorded_configuration_equal=True,
    all_prediction_populations_aligned=True,
    cache_client_stage_rows=len(M),
    cache_counts_reconstructed_from_retention_rule=True,
    M0_M2_cache_counts_identical=True,
    old_per_run_software_versions="NOT_ESTABLISHED_FROM_REVIEWED_ARTIFACTS",
    initial_pretraining_state_hashes="NOT_SAVED",
    no_training_or_inference=True,
)
(O / "VERIFICATION.json").write_text(json.dumps(ver, indent=2) + "\n")
print(json.dumps(ver))
print(
    pd.DataFrame(overlap)[
        [
            "seed",
            "arm",
            "new_minus_old_pp",
            "old_gpu",
            "new_gpu",
            "first_different_checkpoint_stage",
        ]
    ].to_string(index=False)
)
print(
    summary[summary.task == 3][
        [
            "condition",
            "arm",
            "actual_samples_mean",
            "system_occupancy_percent_mean",
            "serialized_MiB_mean",
            "class_support_shortage_slots_mean",
        ]
    ].to_string(index=False)
)
