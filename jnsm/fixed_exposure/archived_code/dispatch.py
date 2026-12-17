"""Paired sensitivity dispatcher: two processes per GPU, no test-based stopping."""

import argparse, datetime, fcntl, json, os, queue, subprocess, sys, threading, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
O = a.output.resolve()
lock = threading.Lock()
errors = []


def read(p):
    return json.loads(p.read_text())


def save(p, x):
    with lock:
        q = p.with_suffix(".tmp")
        q.write_text(json.dumps(x, indent=2))
        q.replace(p)


def status(phase):
    jobs = read(O / "JOBS.json")
    save(
        O / "STATUS.json",
        dict(
            status=phase,
            updated=datetime.datetime.now().astimezone().isoformat(),
            training_complete=sum(
                (
                    O
                    / "conditions"
                    / j.get("comparison_condition", j["condition"])
                    / "runs"
                    / j["id"]
                    / "training_result.json"
                ).exists()
                for j in jobs
            ),
            test_complete=sum(
                (
                    O
                    / "conditions"
                    / j.get("comparison_condition", j["condition"])
                    / "runs"
                    / j["id"]
                    / "evaluation.json"
                ).exists()
                for j in jobs
            ),
            total=40,
            failures=errors,
            not_confirmatory=True,
        ),
    )


def call(cmd, gpu, condition, log):
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        RESOURCE_CLIENTS=str(condition["clients"]),
        RESOURCE_CAPACITY=str(condition["capacity"]),
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        PYTHONDONTWRITEBYTECODE="1",
        MPLCONFIGDIR="/tmp/feddia_matplotlib_cache",
    )
    with log.open("a") as f:
        subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


controller = (O / "controller.lock").open("a")
fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
qs = {gpu: queue.Queue() for gpu in [0, 1]}
for g in read(O / "GROUPS.json"):
    qs[g["gpu"]].put(g)


def worker(gpu):
    while True:
        try:
            g = qs[gpu].get_nowait()
        except queue.Empty:
            return
        try:
            for j in g["jobs"]:
                N = O / "conditions" / j.get("comparison_condition", j["condition"])
                run = N / "runs" / j["id"]
                condition = read(N / "condition.json")
                if (run / "training_result.json").exists():
                    continue
                # Respect other users/jobs if the environment has changed since launch.
                while True:
                    uuid = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--id=" + str(gpu),
                            "--query-gpu=uuid",
                            "--format=csv,noheader",
                        ],
                        text=True,
                    ).strip()
                    apps = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-compute-apps=gpu_uuid",
                            "--format=csv,noheader",
                        ],
                        text=True,
                    ).splitlines()
                    if apps.count(uuid) < 3:
                        break
                    time.sleep(10)
                identity = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--id=" + str(gpu),
                        "--query-gpu=name,uuid,driver_version",
                        "--format=csv,noheader",
                    ],
                    text=True,
                ).strip()
                save(
                    run / "execution_device.json",
                    dict(
                        index=gpu,
                        identity=identity,
                        observed_before_launch=datetime.datetime.now()
                        .astimezone()
                        .isoformat(),
                    ),
                )
                print(
                    "START",
                    gpu,
                    j.get("comparison_condition", j["condition"]),
                    j["id"],
                    flush=True,
                )
                call(
                    [
                        sys.executable,
                        "-B",
                        str(O / "engine/run_method_suite.py"),
                        "worker",
                        "--output",
                        str(N),
                        "--job",
                        str(run / "job.json"),
                    ],
                    gpu,
                    condition,
                    run / "console.log",
                )
                status("TRAINING_VALIDATION_ONLY")
                print(
                    "DONE",
                    j.get("comparison_condition", j["condition"]),
                    j["id"],
                    flush=True,
                )
        except Exception as e:
            errors.append(dict(seed=g["seed"], gpu=gpu, error=str(e)))
            save(O / "FAILURES.json", errors)
            status("FAILED_TEST_GATE_CLOSED")


threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in [0, 0, 1, 1]]
for t in threads:
    t.start()
for t in threads:
    t.join()
if errors:
    raise SystemExit("Failure: formal tests remain closed")
assert all(
    (
        O
        / "conditions"
        / j.get("comparison_condition", j["condition"])
        / "runs"
        / j["id"]
        / "training_result.json"
    ).exists()
    for j in read(O / "JOBS.json")
)
status("ALL40_TRAINED_EVALUATING")
evalq = queue.Queue()
for N in sorted((O / "conditions").iterdir()):
    if N.is_dir():
        save(
            N / "TEST_GATE.json",
            dict(
                status="OPEN",
                all40_training_complete=True,
                selection="fixed end checkpoint",
            ),
        )
        evalq.put(N)


def evalworker(gpu):
    while True:
        try:
            N = evalq.get_nowait()
        except queue.Empty:
            return
        try:
            call(
                [
                    sys.executable,
                    "-B",
                    str(O / "engine/run_method_suite.py"),
                    "evaluate",
                    "--output",
                    str(N),
                    "--dataset",
                    "CIC_IDS",
                ],
                gpu,
                read(N / "condition.json"),
                N / "evaluation_console.log",
            )
            status("EVALUATING")
        except Exception as e:
            errors.append(dict(condition=N.name, error=str(e)))
            save(O / "FAILURES.json", errors)


threads = [threading.Thread(target=evalworker, args=(gpu,)) for gpu in [0, 1]]
for t in threads:
    t.start()
for t in threads:
    t.join()
if errors:
    raise SystemExit("Evaluation failed; see records")
status("ALL40_TRAINED_AND_TESTED_ANALYSIS_PENDING")
if (O / "code/analyze.py").exists():
    subprocess.run(
        [sys.executable, "-B", str(O / "code/analyze.py"), "--output", str(O)],
        check=True,
        env=dict(os.environ, MPLCONFIGDIR="/tmp/feddia_matplotlib_cache"),
    )
print("ALL40_COMPARISONS_COMPLETE_30_NEW_10_REUSED", flush=True)
