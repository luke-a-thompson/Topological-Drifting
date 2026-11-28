"""Run the alpha/tau sweep (Appendix A) from a clean worktree at the suite's code revision (b96c739).

Usage: python neureps_paper/run_sweep.py <clean-worktree> paper_results/sweep-v1 [workers]
Set EXTRA=1 to run the brain baseline reruns and GCN heat-smoothing checks.

Commands are built by the suite's own `_native_command`, so every flag except
`--metric-alpha`, `--smooth-tau`, and the record paths matches the paper suite.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WT = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
PY = sys.executable

sys.path.insert(0, str(WT / "src"))
from topological_drifting.cli import paper_suite as ps  # noqa: E402

manifest = json.loads((WT / "paper" / "suite-v1.json").read_text())
base = {v["id"]: v for v in manifest["variants"]}
TASKS = ("earthquakes", "brain", "traffic")
GRID = [
    (a, t)
    for a in (0.0, 0.1, 1.0, 10.0)
    for t in (0.0, 0.5, 2.0)
    if (a, t) not in {(0.0, 0.0), (0.1, 0.5)}
]
# Reproducibility checks against the main suite: same configs, seed 0.
CHECKS = [("euclidean", 0.1, 0.5), ("hodge", 0.1, 0.5)]


def tag(x: float) -> str:
    return f"{x:g}".replace(".", "p")


jobs = []
if os.environ.get("EXTRA"):
    TASKS = ()
    for seed in manifest["seeds"]:
        jobs.append(("brain", "euclidean", 0.1, 0.5, seed, "brain_mlp_euclidean_rerun"))
    for seed in manifest["seeds"]:
        jobs.append(
            ("brain", "euclidean", 0.1, 0.5, seed, "brain_gcn_euclidean_rerun", "gcn")
        )
        jobs.append(
            ("brain", "hodge", 0.1, 2.0, seed, "brain_gcn_hodge_a0p1_t2", "gcn")
        )
        jobs.append(("brain", "hodge", 0.0, 2.0, seed, "brain_gcn_hodge_a0_t2", "gcn"))
for task in TASKS:
    for geometry, a, t in CHECKS:
        jobs.append((task, geometry, a, t, 0, f"{task}_mlp_{geometry}_check"))
    for a, t in GRID:
        for seed in manifest["seeds"]:
            jobs.append(
                (task, "hodge", a, t, seed, f"{task}_mlp_hodge_a{tag(a)}_t{tag(t)}")
            )


def run(job):
    task, geometry, a, t, seed, vid = job[:6]
    model = job[6] if len(job) > 6 else "mlp"
    record = OUT / vid / f"seed-{seed}.json"
    if record.is_file():
        return vid, seed, "skip"
    record.parent.mkdir(parents=True, exist_ok=True)
    variant = copy.deepcopy(base[f"{task}_{model}_{geometry}"])
    variant["id"] = vid
    m = copy.deepcopy(manifest)
    m["native_protocol"]["metric_alpha"] = a
    m["native_protocol"]["smooth_tau"] = t
    cmd = ps._native_command(variant, seed=seed, record=record, manifest=m)
    cmd[0] = PY
    env = dict(
        os.environ, PYTHONPATH=str(WT / "src"), XLA_PYTHON_CLIENT_PREALLOCATE="false"
    )
    with (record.with_suffix(".log")).open("w") as log:
        rc = subprocess.run(
            cmd, cwd=WT, env=env, stdout=log, stderr=subprocess.STDOUT
        ).returncode
    return vid, seed, rc


print(f"{len(jobs)} jobs", flush=True)
done = 0
with ThreadPoolExecutor(WORKERS) as pool:
    for vid, seed, rc in pool.map(run, jobs):
        done += 1
        print(f"[{done}/{len(jobs)}] {vid} seed {seed}: {rc}", flush=True)
