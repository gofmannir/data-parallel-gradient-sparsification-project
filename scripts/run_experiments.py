"""Multi-GPU arm scheduler for the group-ablation experiments.

Reads a YAML manifest of arms (each = full CLI args for src.masked_train), schedules
them across the given GPUs (one arm per GPU via CUDA_VISIBLE_DEVICES), resumes via
results/<arm>/meta.json completion markers, and streams each arm's output to
results/<arm>/run.log.

    python scripts/run_experiments.py --manifest configs/group_ablation_arms.yaml \
        --batch batch1 --gpus 0,1,2,3
    # local smoke (Mac):  --device mps --parallel 1
    # inspect first:      --dry-run

Notes:
  * Arms carry their FULL args in the manifest (steps, eval-every, ...) -- no merging.
  * Static-mask arms are pre-checked: missing --mask-file => listed and refused up
    front (run scripts/build_static_masks.py first).
  * The first arm per dataset triggers the dataset download; downloads are serialized
    up front to avoid races between concurrent arms.
"""
import argparse
import os
import shlex
import subprocess
import sys
import time

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_arms(manifest, batch, only):
    cfg = yaml.safe_load(open(manifest))
    if batch not in cfg.get("batches", {}):
        raise SystemExit(f"batch '{batch}' not in manifest (have: {list(cfg.get('batches', {}))})")
    arms = cfg["batches"][batch]
    if only:
        names = set(only.split(","))
        arms = [a for a in arms if a["name"] in names]
        missing = names - {a["name"] for a in arms}
        if missing:
            raise SystemExit(f"--only names not in batch: {sorted(missing)}")
    return arms


def predownload(arms):
    """Serialize first-touch dataset downloads before parallel launch."""
    datasets = set()
    for a in arms:
        toks = shlex.split(a["args"])
        datasets.add(toks[toks.index("--dataset") + 1] if "--dataset" in toks else "cifar10")
    for d in sorted(datasets):
        print(f"[runner] ensuring dataset '{d}' is downloaded ...")
        if d == "shakespeare":
            code = ("import sys; sys.path.insert(0,'.');"
                    "from src.lm_task import ShakespeareData; import torch;"
                    "ShakespeareData('data/datasets', 4, torch.device('cpu'))")
        else:
            code = ("import sys; sys.path.insert(0,'.');"
                    f"from src.donor_collect import get_datasets; get_datasets('{d}', 'data/datasets')")
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="configs/group_ablation_arms.yaml")
    ap.add_argument("--batch", default="batch1")
    ap.add_argument("--results", default="results")
    ap.add_argument("--gpus", default=None, help="comma-separated GPU ids, e.g. 0,1,2,3")
    ap.add_argument("--device", default=None, help="non-CUDA local runs: mps or cpu")
    ap.add_argument("--parallel", type=int, default=1, help="concurrency when --device is used")
    ap.add_argument("--only", default=None, help="comma-separated arm names to run")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    arms = load_arms(args.manifest, args.batch, args.only)
    os.makedirs(os.path.join(ROOT, args.results), exist_ok=True)

    # slots: one arm per GPU, or --parallel local slots
    if args.gpus:
        slots = [g.strip() for g in args.gpus.split(",") if g.strip() != ""]
        mode = "cuda"
    elif args.device:
        slots = [None] * max(args.parallel, 1)
        mode = args.device
    else:
        raise SystemExit("specify --gpus 0,1,... (CUDA) or --device mps|cpu (local)")

    queue, done, failed = [], [], []
    for a in arms:
        out = os.path.join(ROOT, args.results, a["name"])
        mp = os.path.join(out, "meta.json")
        if os.path.exists(mp):
            # validate the marker: meta.json must agree with the parquet row count
            # (guards against a manually copied meta.json / truncated parquet)
            complete = False
            try:
                import json
                import pyarrow.parquet as pq
                steps = json.load(open(mp)).get("steps")
                rows = pq.read_metadata(os.path.join(out, "losses.parquet")).num_rows
                complete = steps is not None and rows == steps
            except Exception:
                complete = False
            if complete:
                print(f"[runner] SKIP {a['name']} (complete)")
                done.append(a["name"])
                continue
            print(f"[runner] STALE {a['name']}: marker/parquet mismatch -- re-running")
            os.remove(mp)
        toks = shlex.split(a["args"])
        if "--mask-file" in toks:
            mf = toks[toks.index("--mask-file") + 1]
            if not os.path.exists(os.path.join(ROOT, mf)):
                raise SystemExit(f"arm {a['name']}: mask file '{mf}' missing -- "
                                 "run scripts/build_static_masks.py first")
        queue.append(a)

    print(f"[runner] batch={args.batch}  arms to run: {[a['name'] for a in queue]}  slots={len(slots)}")
    if args.dry_run:
        for a in queue:
            print(f"  {a['name']}: python -m src.masked_train {a['args']} --out {args.results}/{a['name']}")
        return
    if queue:
        predownload(queue)

    running = {}   # slot_idx -> (proc, arm, logfh)
    while queue or running:
        for i, slot in enumerate(slots):
            if i in running or not queue:
                continue
            a = queue.pop(0)
            out = os.path.join(ROOT, args.results, a["name"])
            os.makedirs(out, exist_ok=True)
            env = dict(os.environ)
            env.setdefault("OMP_NUM_THREADS", "2")   # don't let N parallel arms thrash the host CPU
            if mode == "cuda":
                env["CUDA_VISIBLE_DEVICES"] = slot
            cmd = [sys.executable, "-m", "src.masked_train", *shlex.split(a["args"]), "--out", out]
            logfh = open(os.path.join(out, "run.log"), "a")
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=logfh, stderr=subprocess.STDOUT)
            running[i] = (proc, a, logfh)
            where = f"gpu{slot}" if mode == "cuda" else mode
            print(f"[runner] START {a['name']} on {where} (pid {proc.pid})", flush=True)
        time.sleep(5)
        for i in list(running):
            proc, a, logfh = running[i]
            if proc.poll() is None:
                continue
            logfh.close()
            del running[i]
            out = os.path.join(ROOT, args.results, a["name"])
            if proc.returncode == 0 and os.path.exists(os.path.join(out, "meta.json")):
                print(f"[runner] DONE  {a['name']}", flush=True)
                done.append(a["name"])
            else:
                print(f"[runner] FAIL  {a['name']} (rc={proc.returncode}) -- tail of run.log:", flush=True)
                try:
                    for line in open(os.path.join(out, "run.log")).readlines()[-12:]:
                        print("    " + line.rstrip())
                except OSError:
                    pass
                failed.append(a["name"])

    print(f"[runner] finished. done={done} failed={failed}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
