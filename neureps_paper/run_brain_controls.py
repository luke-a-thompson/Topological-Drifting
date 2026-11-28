"""Brain GCN predictor controls (graph-off, pointwise, permuted), Euclidean loss.

Usage: python neureps_paper/run_brain_controls.py <clean-worktree> paper_results/sweep-v1 [workers]

Variants mirror the earthquake controls of the paper suite but start from
brain_gcn_euclidean, so every other flag matches the suite.
"""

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
sys.path.insert(0, str(WT / "src"))
from topological_drifting.cli import paper_suite as ps  # noqa: E402

manifest = json.loads((WT / "paper" / "suite-v1.json").read_text())
base = next(v for v in manifest["variants"] if v["id"] == "brain_gcn_euclidean")
CONTROLS = {
    "brain_gcn_graph_off": {"residual_scale": 0.0},
    "brain_gcn_pointwise": {"propagation_mode": "pointwise"},
    "brain_gcn_permuted": {"permutation_seed_offset": 10000},
}
jobs = [(vid, seed) for seed in manifest["seeds"] for vid in CONTROLS]


def run(job):
    vid, seed = job
    record = OUT / vid / f"seed-{seed}.json"
    if record.is_file():
        return vid, seed, "skip"
    record.parent.mkdir(parents=True, exist_ok=True)
    variant = copy.deepcopy(base) | {"id": vid} | CONTROLS[vid]
    cmd = ps._native_command(variant, seed=seed, record=record, manifest=manifest)
    cmd[0] = sys.executable
    env = dict(
        os.environ, PYTHONPATH=str(WT / "src"), XLA_PYTHON_CLIENT_PREALLOCATE="false"
    )
    with record.with_suffix(".log").open("w") as log:
        rc = subprocess.run(
            cmd, cwd=WT, env=env, stdout=log, stderr=subprocess.STDOUT
        ).returncode
    return vid, seed, rc


print(f"{len(jobs)} jobs", flush=True)
with ThreadPoolExecutor(WORKERS) as pool:
    for i, (vid, seed, rc) in enumerate(pool.map(run, jobs), 1):
        print(f"[{i}/{len(jobs)}] {vid} seed {seed}: {rc}", flush=True)
