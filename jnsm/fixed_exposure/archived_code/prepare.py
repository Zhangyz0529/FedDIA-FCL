"""Freeze a 30-record replay-per-update control; preserve original experiments."""

import argparse, datetime, difflib, hashlib, json, shutil
from pathlib import Path
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--project", type=Path, required=True)
a = p.parse_args()
S = a.project.resolve() / "supplementary_data"
R = S / "resource_sensitivity_20261216_v1"
O = S / "fixed_replay_exposure_20261216_v1"


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2) + "\n")


if (O / "PREPARATION_COMPLETE.json").exists():
    raise SystemExit("Already frozen")
seeds = [42, 43, 123, 2026, 3407]
save(
    O / "PLAN.json",
    dict(
        created=datetime.datetime.now().astimezone().isoformat(),
        status="FROZEN_BEFORE_NEW_CONTROL_RESULTS",
        seeds=seeds,
        capacities=[30, 60, 120, 240],
        arms=["M0", "M2"],
        schedule=[5, 5, 5],
        clients=3,
        replay_batch=30,
        current_batch=64,
        local_epochs=3,
        replay_weight=0.5,
        planned_comparisons=40,
        new_training=30,
        reused=10,
        checkpoint_selection="fixed task-end",
        threshold="same validation-only rule as source",
        sharing="source same-seed Task1 M0 state, no replay in Task1",
        GPU_assignment={str(s): 0 if s in [42, 123, 2026] else 1 for s in seeds},
        interpretation="exploratory equal replay presentations; sample reuse/diversity still varies; no new confirmatory p-values",
    ),
)
shutil.copytree(
    R / "engine",
    O / "engine",
    ignore=shutil.ignore_patterns("__pycache__"),
    dirs_exist_ok=True,
)
f = O / "engine/run_federated_cl_v4.py"
before = f.read_text()
needle = "batch_size=min(len(samples), current_loader.batch_size or 32),"
assert before.count(needle) == 1
after = before.replace(
    needle,
    "# Fixed replay exposure: the first shuffled batch has exactly30 records.\n            batch_size=30,",
)
after = after.replace(
    "samples = self.replay_buffer\n        labels =",
    'samples = self.replay_buffer\n        if len(samples) < 30:\n            raise ValueError("Fixed exposure requires at least30 prior records")\n        labels =',
)
f.write_text(after)
(O / "ENGINE_DIFF.patch").write_text(
    "".join(
        difflib.unified_diff(
            before.splitlines(True),
            after.splitlines(True),
            fromfile="source",
            tofile="fixed30",
        )
    )
)
manifest = {
    str(f.relative_to(O / "engine")): sha(f) for f in (O / "engine").rglob("*.py")
}
save(O / "engine_manifest.json", manifest)
jobs = []
groups = []
reuse = []
for capacity in [30, 60, 120, 240]:
    name = f"fixed30_C3_B{capacity}"
    N = O / "conditions" / name
    N.mkdir(parents=True, exist_ok=True)
    (N / "runs").mkdir(exist_ok=True)
    (N / "code").symlink_to(O / "engine", target_is_directory=True)
    save(N / "code_manifest.json", manifest)
    save(
        N / "data_manifests.json",
        read(R / "conditions/baseline_C3_B240/data_manifests.json"),
    )
    save(N / "condition.json", dict(clients=3, capacity=capacity, replay_batch=30))
    selected = []
    for seed in seeds:
        for arm in ["M0", "M2"]:
            if capacity == 30:
                src = (
                    R / "conditions/buffer_C3_B30/runs" / f"CIC_IDS_{arm}_5-5-5_s{seed}"
                )
                t = read(src / "training_result.json")
                rr = read(src / "client_records.json")
                later = [r for r in rr if r["task"] > 1]
                assert all(
                    r["replay_samples"] == 30 * r["optimizer_updates"] for r in later
                )
                assert sum(r["replay_samples"] for r in later) == 74700
                assert all(r["buffer_samples_at_train_end"] >= 30 for r in later)
                j = read(src / "job.json")
                (N / "runs" / j["id"]).symlink_to(src, target_is_directory=True)
                reuse.append(
                    dict(
                        seed=seed,
                        arm=arm,
                        source=str(src),
                        reason="same first30 shuffled records and same sampler/update rules; all prior buffers>=30",
                        presentations=74700,
                    )
                )
            else:
                j = dict(
                    id=f"CIC_IDS_{arm}_5-5-5_s{seed}",
                    dataset="CIC_IDS",
                    arm=arm,
                    seed=seed,
                    schedule=[5, 5, 5],
                    role="fixed_replay_exposure",
                    condition=name,
                    clients=3,
                    capacity=capacity,
                    regime="fixed_replay_batch30",
                    prefix=str(
                        R
                        / "conditions/baseline_C3_B240/runs"
                        / f"CIC_IDS_M0_5-5-5_s{seed}"
                    ),
                )
                run = N / "runs" / j["id"]
                run.mkdir()
                save(run / "job.json", j)
            selected.append(j)
            jobs.append(dict(j, comparison_condition=name))
    save(N / "selected_runs.json", selected)
for seed in seeds:
    groups.append(
        dict(
            seed=seed,
            gpu=0 if seed in [42, 123, 2026] else 1,
            jobs=[j for j in jobs if j["seed"] == seed and j["capacity"] != 30],
        )
    )
# Remove bookkeeping field from new job objects: worker requires exact equality.
for g in groups:
    for j in g["jobs"]:
        j.pop("comparison_condition", None)
save(O / "JOBS.json", jobs)
save(O / "GROUPS.json", groups)
save(O / "REUSE_PROOF.json", reuse)
dispatch = (R / "code/dispatch.py").read_text().replace("120", "40")
# Queue contains only30 new runs; source10 keep their historical condition in job metadata.
dispatch = dispatch.replace(
    'j["condition"]', 'j.get("comparison_condition", j["condition"])'
)
dispatch = dispatch.replace(
    "ALL40_EXECUTIONS_COMPLETE", "ALL40_COMPARISONS_COMPLETE_30_NEW_10_REUSED"
)
(O / "code/dispatch.py").write_text(dispatch)
save(O / "SOFTWARE_ENVIRONMENT.json", read(R / "SOFTWARE_ENVIRONMENT.json"))
save(O / "PREPARATION_COMPLETE.json", dict(status="PASS", new_training=30, reused=10))
print("Frozen40 comparisons:30 new,10 verified reuse")
