"""Score every copper predictor on the held out boards at one raster size, by board group.

    .venv/bin/python scripts/score_held_out.py --size 256
    .venv/bin/python scripts/score_held_out.py --size 128     # the first table of docs/error-analysis.md

Reads  data/raster/<board_id>.npz and splits/raster_manifest.json,
       data/models/unet_<split>_<size>/model.pt for the owner and the random split,
       data/models/baselines_<split>_<size>/ (the two LightGBM boosters, and tau and the tuned
       thresholds from metrics.json).
Writes docs/results/held_out_scores_<size>.json.

The groups are the 96 held out boards that are in the test set, the 72 that are not, and all 168.
Scoring is the one of train_unet.evaluate and of baselines.py: a pixel is predicted copper at
probability 0.5 for the UNet and the heuristic and at the tuned threshold for LightGBM, true, false
positive and false negative pixels are summed per layer over the nets of a group, and IoU, F1,
precision and recall come from the sums. The row for all boards is the sum of the two groups, and
the script compares it with the held_out_metrics.json that the training run wrote for the same
boards and records the difference in the output.

Each UNet is scored a second time with input channel 5, the copper of the other nets, set to
zero. That is what a sequential router shows the model for its first net, and it is the empty
setting of the context experiment in scripts/error_analysis.py.

The LightGBM pass is the slow part. Its counts are kept in data/results and read back on the next
run of the same size; --no-cache predicts again.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# LightGBM and PyTorch each bring their own OpenMP runtime on macOS, and the one that is loaded
# second crashes or hangs once it starts real work. This process runs the UNets, so PyTorch goes
# first here. The child process that runs the boosters (see lightgbm_scores) loads LightGBM first
# and never runs a torch model.
if "--lightgbm-worker" in sys.argv:
    import lightgbm  # noqa: F401
import torch  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines as bl  # noqa: E402
import train_unet as tu  # noqa: E402

ROOT = tu.ROOT
SPLITS = ("owner", "random")
GROUPS = ("test", "other")
SHOWN = (*GROUPS, "all")


def rel(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def counts_of(metrics):
    """(tp, fp, fn) per layer as arrays, from a metrics dict of train_unet.metrics_from_counts."""
    return tuple(np.array([metrics[name][k] for name in tu.LAYER_NAMES], np.int64) for k in ("tp", "fp", "fn"))


def with_all(by_group, items, size):
    """Add the row for all boards and the net counts to {group: metrics}; the counts add up."""
    out = {g: {k: by_group[g][k] for k in (*tu.LAYER_NAMES, "overall")} | {"n_samples": len(items[g])} for g in GROUPS}
    tp, fp, fn = (sum(c) for c in zip(*(counts_of(by_group[g]) for g in GROUPS)))
    n = sum(len(items[g]) for g in GROUPS)
    out["all"] = tu.metrics_from_counts(tp, fp, fn, n * size * size) | {"n_samples": n}
    return out


def check(row, run_file, path):
    """Compare the all boards row with what the training run stored for the same boards."""
    if not run_file.exists():
        return {"file": None}
    with open(run_file) as f:
        ref = json.load(f)
    for key in path:
        ref = ref[key]
    return {"file": rel(run_file), "iou": ref["overall"]["iou"],
            "iou_difference": row["overall"]["iou"] - ref["overall"]["iou"],
            "identical_counts": all(row[n][k] == ref[n][k] for n in tu.LAYER_NAMES for k in ("tp", "fp", "fn"))}


class EmptyContext(torch.utils.data.Dataset):
    """The same samples with input channel 5, the copper of the other nets, set to zero."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        x, y = self.dataset[i]
        x = x.clone()
        x[5] = 0
        return x, y


def unet_rows(model, store, items, size, batch, device, empty_context):
    by_group = {}
    for g in GROUPS:
        dataset = tu.RasterDataset(store, items[g], False)
        if empty_context:
            dataset = EmptyContext(dataset)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=0)
        by_group[g] = tu.evaluate(model, loader, device)
    return with_all(by_group, items, size)


def line(name, row, t):
    return f"{name:<28}" + "  ".join(f"{g} {row[g]['overall']['iou']:.3f}" for g in SHOWN) + f"  ({time.time() - t:.0f}s)"


def baseline_settings(models, split, size):
    with open(models / f"baselines_{split}_{size}" / "metrics.json") as f:
        m = json.load(f)
    return float(m["heuristic"]["tau"]), m["lightgbm"]["val"]["thresholds"]


def cache_key(args):
    """What the cached LightGBM counts depend on: the size, the boards and the booster files."""
    models = Path(args.models_dir)
    files = [models / f"baselines_{split}_{args.size}" / name for split in SPLITS
             for name in ("metrics.json", *(f"lightgbm_{n}.txt" for n in tu.LAYER_NAMES))]
    return {"size": args.size, "limit_boards": args.limit_boards, "manifest": rel(args.manifest),
            "files": [[rel(f), f.stat().st_size, int(f.stat().st_mtime)] for f in files]}


def lightgbm_worker(args, models, store, items):
    """Child process: both boosters of both splits on every held out net; writes args.worker_out."""
    out = {}
    for split in SPLITS:
        t = time.time()
        _, thresholds = baseline_settings(models, split, args.size)
        base = models / f"baselines_{split}_{args.size}"
        boosters = {l: bl.lgb.Booster(model_file=str(base / f"lightgbm_{name}.txt"))
                    for l, name in enumerate(tu.LAYER_NAMES)}
        scores = {g: bl.lightgbm_eval(boosters, store, items[g], thresholds) for g in GROUPS}
        out[split] = {"thresholds": thresholds,
                      "tuned": with_all({g: scores[g]["tuned"] for g in GROUPS}, items, args.size),
                      "at_0.5": with_all({g: scores[g]["at_0.5"] for g in GROUPS}, items, args.size)}
        print(line(f"lightgbm_{split}", out[split]["tuned"], t), flush=True)
    Path(args.worker_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.worker_out, "w") as f:
        json.dump({"key": cache_key(args), "scores": out}, f)


def lightgbm_scores(args):
    """The boosters cannot run in the process that runs the UNets, so they run in a child process."""
    if not args.no_cache and Path(args.worker_out).exists():
        with open(args.worker_out) as f:
            cached = json.load(f)
        if cached.get("key") == cache_key(args):
            print(f"LightGBM: counts read from {rel(args.worker_out)}", flush=True)
            return cached["scores"]
    print("LightGBM: predicting every pixel in a child process", flush=True)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--lightgbm-worker", "--size", str(args.size),
           "--models-dir", args.models_dir, "--data-dir", args.data_dir, "--manifest", args.manifest,
           "--limit-boards", str(args.limit_boards), "--worker-out", args.worker_out]
    subprocess.run(cmd, check=True)
    with open(args.worker_out) as f:
        return json.load(f)["scores"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, default=256, help="raster size the models were trained at")
    p.add_argument("--device", default="cpu", help="device for the UNets; auto picks cuda, then mps, then cpu")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--models-dir", default=str(ROOT / "data/models"))
    p.add_argument("--data-dir", default=str(tu.DEFAULT_DATA))
    p.add_argument("--manifest", default=str(tu.DEFAULT_MANIFEST))
    p.add_argument("--out", default=None, help="default docs/results/held_out_scores_<size>.json")
    p.add_argument("--limit-boards", type=int, default=0,
                   help="boards per group, for a quick run; the result then goes under data/results")
    p.add_argument("--no-cache", action="store_true", help="predict with LightGBM again")
    p.add_argument("--worker-out", default=None, help=argparse.SUPPRESS)
    p.add_argument("--lightgbm-worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    models = Path(args.models_dir)
    out_path = Path(args.out) if args.out else (
        ROOT / ("data/results" if args.limit_boards else "docs/results") / f"held_out_scores_{args.size}.json")
    args.worker_out = args.worker_out or str(ROOT / "data/results" / f"held_out_scores_{args.size}_lightgbm.json")

    held = [b for b in tu.load_manifest(args.manifest) if b["held_out"]]
    boards = {"test": [b for b in held if b["in_test_set"]], "other": [b for b in held if not b["in_test_set"]]}
    if args.limit_boards:
        boards = {g: v[:args.limit_boards] for g, v in boards.items()}
    items = {g: tu.board_samples(boards[g]) for g in GROUPS}
    store = tu.RasterStore(args.data_dir, boards["test"] + boards["other"], args.size)
    if args.lightgbm_worker:
        lightgbm_worker(args, models, store, items)
        return

    device = tu.pick_device(args.device)
    print(f"size {args.size}: {len(boards['test'])} test boards with {len(items['test'])} nets, "
          f"{len(boards['other'])} other held out boards with {len(items['other'])} nets; device {device}", flush=True)
    complete = not args.limit_boards
    result = {"size": args.size, "device": str(device),
              "n_boards": {g: len(boards[g]) for g in GROUPS} | {"all": sum(len(boards[g]) for g in GROUPS)},
              "n_nets": {g: len(items[g]) for g in GROUPS} | {"all": sum(len(items[g]) for g in GROUPS)},
              "scoring": "pixel counts summed per layer over the nets of a group; all is the sum of test and other",
              "models": {}}

    lgb = lightgbm_scores(args)
    for split in SPLITS:
        t = time.time()
        tau, _ = baseline_settings(models, split, args.size)
        run_file = models / f"baselines_{split}_{args.size}" / "held_out_metrics.json"
        heur = with_all({g: bl.heuristic_eval(store, items[g], tau) for g in GROUPS}, items, args.size)
        for g in SHOWN:
            cached, fresh = lgb[split]["tuned"][g], heur[g]
            if any(cached[n]["tp"] + cached[n]["fn"] != fresh[n]["tp"] + fresh[n]["fn"] for n in tu.LAYER_NAMES):
                raise SystemExit("the cached LightGBM counts were made on other rasters or board groups; "
                                 "run again with --no-cache")
        result["models"][f"heuristic_{split}"] = {
            "tau": tau, "tau_from": f"baselines_{split}_{args.size}/metrics.json", **heur,
            "training_run": check(heur["all"], run_file, ("heuristic",)) if complete else None}
        result["models"][f"lightgbm_{split}"] = {
            "thresholds": lgb[split]["thresholds"], **lgb[split]["tuned"], "at_0.5": lgb[split]["at_0.5"],
            "training_run": check(lgb[split]["tuned"]["all"], run_file, ("lightgbm", "tuned")) if complete else None}
        print(line(f"heuristic_{split}", heur, t), flush=True)

    for split in SPLITS:
        t = time.time()
        folder = models / f"unet_{split}_{args.size}"
        model = tu.load_checkpoint(folder / "model.pt", device)
        row = unet_rows(model, store, items, args.size, args.batch, device, False)
        result["models"][f"unet_{split}"] = {
            **row, "training_run": check(row["all"], folder / "held_out_metrics.json", ("unet",)) if complete else None}
        print(line(f"unet_{split}", row, t), flush=True)
        t = time.time()
        empty = unet_rows(model, store, items, args.size, args.batch, device, True)
        result["models"][f"unet_{split}_empty_context"] = {**empty, "training_run": None}
        print(line(f"unet_{split}, empty context", empty, t), flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1)
        f.write("\n")
    for name, m in result["models"].items():
        c = m["training_run"]
        if c and c["file"]:
            print(f"{name:<28}all boards IoU {m['all']['overall']['iou']:.4f}, training run {c['iou']:.4f}, "
                  f"identical counts {c['identical_counts']}")
    print(f"wrote {rel(out_path)}")


if __name__ == "__main__":
    main()
