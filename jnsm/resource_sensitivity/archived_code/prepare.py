"""Freeze the resource-sensitivity matrix and preserve every source sample.
Client expansion subdivides each original client, retaining its class support and
record order. It is a logical-client study, not a real deployment benchmark.
"""

import argparse, csv, difflib, hashlib, json, pickle, shutil, datetime
from pathlib import Path
import numpy as np
import pandas as pd


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False) + "\n")


def hashkey(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    P = a.project.resolve()
    O = a.output.resolve()
    S = P / "supplementary_data"
    reference = S / "conditional_C01_C04_20261209_v1/C03_confirmatory/core"
    source = S / "session_retraining_20261205_v1/data/CIC_IDS"
    manifest = json.loads((source / "manifest.json").read_text())
    assert sha(source / "dataset.pkl") == manifest["data_sha256"]
    O.mkdir(exist_ok=True)
    if (O / "PREPARATION_COMPLETE.json").exists():
        print("Already frozen")
        return
    plan = dict(
        created=datetime.datetime.now().astimezone().isoformat(),
        status="FROZEN_BEFORE_NEW_SENSITIVITY_RESULTS",
        type="exploratory resource sensitivity; not an amendment to original C03",
        seeds=[42, 43, 123, 2026, 3407],
        seed_selection="reuse complete conventional historical5-seed list, not select favorable8-seed subsets",
        methods=["M0", "M1", "M2", "M3"],
        dataset="CIC_IDS",
        schedule=[5, 5, 5],
        source_sha256=manifest["data_sha256"],
        client_counts=[3, 5, 10],
        client_assignment="child j descends from original client j modulo3; label-stratified deterministic round-robin assignment by sample-id hash; keep original record order within child",
        capture_scope="same inherited traced source population; no new capture independence",
        evaluation="same sample IDs and inputs per task/split across all conditions; sort sample IDs for inference",
        preprocessing="reuse original frozen Task1-training-only scaler: fit population and arrays unchanged",
        memory_capacities=[0, 30, 60, 120, 240, 480],
        fixed_per_client_capacity=240,
        fixed_system_capacity=720,
        fixed_system_per_client={5: 144, 10: 72},
        zero_capacity="M1 and M3 baseline; no duplicate training",
        baseline="fresh3-client four-arm runs for all5seeds, matched physicalGPU; old mixed-device runs are not substituted",
        new_runs=120,
        breakdown={
            "same_batch_baseline": 20,
            "client5_10_per_client240": 40,
            "buffer30_60_120_480_two_update_policies": 40,
            "client5_10_system720_two_replay_policies": 20,
        },
        training="archived AdamW,lr0.001737670720958496,batch64,localepochs3,all clients participate; fixed epochs not forced equal optimizer steps",
        sharing="same-client-count same-seed Task1 M0 checkpoint shared by all later branches; own memory reconstructed with its cap",
        GPU_assignment={"42": 0, "123": 0, "2026": 0, "43": 1, "3407": 1},
        test_gate="no new sensitivity test inference until all120training results exist",
        selection="fixed final checkpoints; no test-based tuning, seed removal, or optional stopping",
        not_scheduled=[
            "client20",
            "optional FedCLASS scale extension",
            "new architecture",
            "new confirmatory seeds",
            "unqualified independent capture inference",
        ],
    )
    save(O / "PLAN.json", plan)
    with (source / "sample_manifest.csv").open() as f:
        original_rows = list(csv.DictReader(f))
    lookup = {
        (r["client"], r["task"], r["split"], int(r["position"])): r
        for r in original_rows
    }
    data = pickle.load(open(source / "dataset.pkl", "rb"))
    reference_sets = {}
    for r in original_rows:
        reference_sets.setdefault((r["task"], r["split"]), set()).add(r["sample_id"])
    support = []
    gates = []
    for n in [3, 5, 10]:
        D = O / "data" / f"C{n}"
        D.mkdir(parents=True, exist_ok=True)
        dest = {
            f"Client_{chr(65 + c)}": {
                f"Task_{t}": {s: [] for s in ["train", "val", "test"]}
                for t in [1, 2, 3]
            }
            for c in range(n)
        }
        rows = []
        childmap = {i: [c for c in range(n) if c % 3 == i] for i in range(3)}
        for parent in range(3):
            pc = f"Client_{chr(65 + parent)}"
            for task in ["Task_1", "Task_2", "Task_3"]:
                for split in ["train", "val", "test"]:
                    samples = data[pc][task][split]
                    assign = {}
                    by = {}
                    for i, r in enumerate(samples):
                        by.setdefault(r["label"], []).append(i)
                    children = childmap[parent]
                    for label, indices in by.items():
                        ranked = sorted(
                            indices,
                            key=lambda i: hashkey(
                                "resource-scale-v1|"
                                + lookup[pc, task, split, i]["sample_id"]
                            ),
                        )
                        offset = hashkey(
                            "offset|" + pc + "|" + task + "|" + split + "|" + label
                        ) % len(children)
                        for rank, i in enumerate(ranked):
                            assign[i] = children[(rank + offset) % len(children)]
                    for i, r in enumerate(samples):
                        child = f"Client_{chr(65 + assign[i])}"
                        ss = dest[child][task][split]
                        old = lookup[pc, task, split, i]
                        row = dict(
                            old,
                            original_client=pc,
                            original_position=i,
                            client=child,
                            position=len(ss),
                        )
                        rows.append(row)
                        ss.append(r)
        if n == 3:
            shutil.copy2(source / "dataset.pkl", D / "dataset.pkl")
        else:
            with (D / "dataset.pkl").open("wb") as f:
                pickle.dump(dest, f, protocol=4)
        pd.DataFrame(rows).to_csv(D / "sample_manifest.csv", index=False)
        newsets = {}
        for r in rows:
            newsets.setdefault((r["task"], r["split"]), set()).add(r["sample_id"])
        assert newsets == reference_sets
        assert len(rows) == len(original_rows)
        assert len({r["sample_id"] for r in rows}) == len(rows)
        # Objects are taken unchanged from the original pickle, not refitted/reencoded.
        for r in rows:
            x = dest[r["client"]][r["task"]][r["split"]][r["position"]]
            y = data[r["original_client"]][r["task"]][r["split"]][
                r["original_position"]
            ]
            assert (
                x["label"] == y["label"]
                and np.array_equal(x["stat_raw"], y["stat_raw"])
                and np.array_equal(x["seq_feature"], y["seq_feature"])
            )
        count = (
            pd.DataFrame(rows)
            .groupby(["client", "task", "split", "label"])
            .size()
            .reset_index(name="n")
        )
        count.insert(0, "clients", n)
        support.extend(count.to_dict("records"))
        gates.append(
            dict(
                clients=n,
                all_ids_per_task_split_identical=True,
                all_input_arrays_identical=True,
                all_sample_order_within_children_preserved=True,
                scaler_refitted=False,
                records=len(rows),
                children_per_parent=childmap,
            )
        )
        m = dict(
            manifest,
            data_path=str(D / "dataset.pkl"),
            data_sha256=sha(D / "dataset.pkl"),
            sample_manifest_path=str(D / "sample_manifest.csv"),
            num_clients=n,
            original_data_sha256=manifest["data_sha256"],
        )
        save(D / "manifest.json", m)
    pd.DataFrame(support).to_csv(O / "CLIENT_CLASS_SUPPORT.csv", index=False)
    save(O / "DATA_VERIFICATION.json", gates)
    # Portable runner adaptation: only environment dimensions, resume location and
    # evaluation-ID order change. The archived optimizer/model/replay stays intact.
    code = O / "engine"
    shutil.copytree(
        reference / "code",
        code,
        ignore=shutil.ignore_patterns("__pycache__", "result"),
        dirs_exist_ok=True,
    )
    f = code / "run_method_suite.py"
    original = f.read_text()
    s = original
    s = s.replace(
        "NUM_CLIENTS='3', NUM_TASKS='3'",
        "NUM_CLIENTS=os.environ.get('RESOURCE_CLIENTS','3'), NUM_TASKS='3'",
    )
    s = s.replace(
        "V4_REPLAY_CAPACITY='240'",
        "V4_REPLAY_CAPACITY=os.environ.get('RESOURCE_CAPACITY','240')",
    )
    s = s.replace(
        "job['arm'] in ('M1','M2','M3') and job['schedule']==[5,5,5]",
        "(job['arm'] in ('M1','M2','M3') or job.get('prefix')) and job['schedule']==[5,5,5]",
    )
    s = s.replace(
        "prefix=out/'runs'/f'CIC_IDS_M0_5-5-5_s{job[\"seed\"]}'",
        "prefix=Path(job['prefix']) if job.get('prefix') else out/'runs'/f'CIC_IDS_M0_5-5-5_s{job[\"seed\"]}'",
    )
    start = s.index("    # Population IDs encode")
    end = s.index("    original=v4.build_model", start)
    block = """    # Use immutable source IDs and identical ordered evaluation populations.
    with Path(manifest['sample_manifest_path']).open() as f:
        idmap={(r['client'],r['task'],r['split'],int(r['position'])):r['sample_id'] for r in csv.DictReader(f)}
    populations={}
    for t in range(3):
        for split in ('val','test'):
            samples=[];ids=[]
            for c in range(int(manifest['num_clients'])):
                ss=v4._split(data,c,t,split);samples.extend(ss)
                ids.extend(idmap[f'Client_{chr(65+c)}',f'Task_{t+1}',split,i] for i in range(len(ss)))
            order=np.argsort(np.asarray(ids));populations[t,split]=([samples[i] for i in order],np.asarray(ids)[order])
"""
    s = s[:start] + block + s[end:]
    f.write_text(s)
    (O / "ENGINE_DIFF.patch").write_text(
        "".join(
            difflib.unified_diff(
                original.splitlines(True),
                s.splitlines(True),
                fromfile="archived runner",
                tofile="resource runner",
            )
        )
    )
    save(
        O / "engine_manifest.json",
        {str(p.relative_to(code)): sha(p) for p in code.rglob("*.py")},
    )
    conditions = [
        ("baseline_C3_B240", 3, 240, ["M0", "M1", "M2", "M3"], "same_batch_reference"),
        ("clients_C5_B240", 5, 240, ["M0", "M1", "M2", "M3"], "fixed_per_client"),
        ("clients_C10_B240", 10, 240, ["M0", "M1", "M2", "M3"], "fixed_per_client"),
        ("system_C5_B144", 5, 144, ["M0", "M2"], "fixed_system720"),
        ("system_C10_B72", 10, 72, ["M0", "M2"], "fixed_system720"),
    ] + [
        (f"buffer_C3_B{b}", 3, b, ["M0", "M2"], "capacity") for b in [30, 60, 120, 480]
    ]
    groups = []
    jobs = []
    for seed in plan["seeds"]:
        gj = []
        for name, n, b, arms, role in conditions:
            N = O / "conditions" / name
            N.mkdir(parents=True, exist_ok=True)
            save(
                N / "data_manifests.json",
                {"CIC_IDS": read_json(O / "data" / f"C{n}" / "manifest.json")},
            )
            save(
                N / "condition.json",
                dict(name=name, clients=n, capacity=b, regime=role),
            )
            if not (N / "code").exists():
                (N / "code").symlink_to(code, target_is_directory=True)
            shutil.copy2(O / "engine_manifest.json", N / "code_manifest.json")
            for arm in arms:
                j = dict(
                    id=f"CIC_IDS_{arm}_5-5-5_s{seed}",
                    dataset="CIC_IDS",
                    arm=arm,
                    seed=seed,
                    schedule=[5, 5, 5],
                    role="resource_sensitivity",
                    condition=name,
                    clients=n,
                    capacity=b,
                    regime=role,
                )
                prefix_name = f"baseline_C3_B240" if n == 3 else f"clients_C{n}_B240"
                if arm != "M0" or name != prefix_name:
                    j["prefix"] = str(
                        O
                        / "conditions"
                        / prefix_name
                        / "runs"
                        / f"CIC_IDS_M0_5-5-5_s{seed}"
                    )
                R = N / "runs" / j["id"]
                R.mkdir(parents=True, exist_ok=True)
                save(R / "job.json", j)
                jobs.append(j)
                gj.append(dict(condition=name, id=j["id"]))
        groups.append(dict(seed=seed, gpu=plan["GPU_assignment"][str(seed)], jobs=gj))
    for name, n, b, arms, role in conditions:
        save(
            O / "conditions" / name / "selected_runs.json",
            [j for j in jobs if j["condition"] == name],
        )
    save(O / "GROUPS.json", groups)
    save(O / "JOBS.json", jobs)
    assert len(jobs) == 120
    save(
        O / "PREPARATION_COMPLETE.json",
        dict(
            status="PASS",
            conditions=len(conditions),
            runs=120,
            new_full_Task1_prefixes=15,
            other_executions_resume_prefix=True,
        ),
    )
    save(
        O / "STATUS.json",
        dict(status="PREPARED", training_complete=0, test_complete=0, total=120),
    )
    print("Prepared120 executions, unchanged data/evaluation IDs,15 shared prefixes")


def read_json(p):
    return json.loads(p.read_text())


if __name__ == "__main__":
    main()
