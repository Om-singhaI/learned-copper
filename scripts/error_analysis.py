"""Error analysis of the copper predictors on the 168 held out boards at 128 px.

    .venv/bin/python scripts/error_analysis.py                  # everything
    .venv/bin/python scripts/error_analysis.py --no-cache       # also redo the LightGBM pass
    .venv/bin/python scripts/error_analysis.py --figures-only   # redraw from the result file
    .venv/bin/python scripts/error_analysis.py --limit-boards 4 # smoke run, writes under data/results

Reads  data/raster/<board_id>.npz and data/geom/<board_id>.json (net names and pads),
       splits/raster_manifest.json, the two UNet checkpoints under data/models, the LightGBM
       boosters in data/models/baselines_owner_128 and docs/results/baselines_owner_128.json
       (tau and the tuned thresholds).
Writes docs/results/error_analysis.json         headline, slices, context, splits and calibration
       docs/results/error_analysis_slices.csv   the slice tables as flat rows, with more columns
       docs/results/error_analysis_boards.csv   pixel counts per board and model
       docs/figures/error_by_net_span.png and docs/figures/error_context.png
       data/results/error_analysis_nets.csv     one row per net, local only
       data/results/error_analysis_lightgbm.npz cached LightGBM counts, local only
       data/results/error_analysis_mismatch.json the result of a run that failed the check below

Everything is scored the way train_unet.evaluate scores it: a pixel is predicted copper when
the logit is at least zero, true, false positive and false negative pixels are summed per layer
over a set of nets, and IoU, F1, precision and recall come from the sums. The sums are kept per
net, so every slice is a regrouping of the same counts and the all boards row reproduces the
tracked held out files exactly. The reproduction is checked and recorded on every full run, and
a run that fails the check stops before it writes anything under docs.

The context experiment replaces input channel 5 (the copper of the other nets):
  stored   as rasterised: the human copper of every other net on the board
  sampled  rebuilt from the targets of the other nets that have a sample of their own
  half     the same, with every other net kept with probability one half (fixed seed)
  empty    all zero, which is what a sequential router shows the model for its first net
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

# LightGBM and PyTorch each bring their own OpenMP runtime on macOS, and the one that is loaded
# second crashes the interpreter once it starts real work. This process runs the UNets, so
# PyTorch goes first here. The child process that runs the boosters (see lightgbm_counts) loads
# LightGBM first and never runs a torch model.
if "--lightgbm-worker" in sys.argv:
    import lightgbm  # noqa: F401
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines as bl
import train_unet as tu

ROOT = tu.ROOT
SIZE = 128
BATCH = 16
SEED = 42
N_BOOT = 2000
UNETS = {"unet_owner": "data/models/unet_owner_128/model.pt",
         "unet_random": "data/models/unet_random_128/model.pt"}
BASELINE_DIR = "data/models/baselines_owner_128"
BASELINE_RESULTS = "docs/results/baselines_owner_128.json"
# tracked held out files and where the comparable block sits inside each
TRACKED = {"unet_owner": ("docs/results/unet_owner_128_held_out.json", ("unet",)),
           "unet_random": ("docs/results/unet_random_128_held_out.json", ("unet",)),
           "lightgbm": ("docs/results/baselines_owner_128_held_out.json", ("lightgbm", "tuned")),
           "heuristic": ("docs/results/baselines_owner_128_held_out.json", ("heuristic",))}
VARIANTS = ("stored", "sampled", "half", "empty")
GROUPS = ("test", "other", "all")
# count tables that feed the slices: label in the result file and key in the count store
SLICE_MODELS = (("unet_owner", "unet_owner/stored"), ("unet_owner_empty", "unet_owner/empty"),
                ("unet_random", "unet_random/stored"), ("lightgbm", "lightgbm/stored"),
                ("heuristic", "heuristic/stored"))
JSON_SLICE_GROUPS = ("all", "test")
JSON_SLICE_MODELS = ("unet_owner", "unet_owner_empty", "lightgbm", "heuristic")
JSON_SLICE_FIELDS = ("iou", "precision", "recall", "no_copper_share", "low_recall_share", "median_net_recall")
# a net counts as missed when under a quarter of its human copper cells are predicted, and as
# found when at least three quarters are. Both cuts are reporting thresholds that I set after
# seeing that no model returns an empty map on the held out boards; nothing is tuned with them.
LOW_RECALL, HIGH_RECALL = 0.25, 0.75

# Bucket edges. The span edges are the 20, 40, 60 and 80 percent quantiles over the nets of the
# 67 owner split validation boards, rounded to 5 mm and to 5 cells. The cell size edges are an
# even 0.15 mm grid that sits close to the same quantiles over the validation boards. The board
# size edges are round numbers set by hand: only the first follows the validation quantiles, the
# others sit above them. Most nets have two pads, so quantiles say nothing there and the pad
# buckets are set by hand as well. The script recomputes the validation quantiles and stores
# them next to the edges. None of the edges was chosen by looking at held out boards.
SPAN_MM_EDGES = (10.0, 15.0, 25.0, 45.0)
SPAN_CELL_EDGES = (15, 30, 45, 80)
PAD_EDGES = (3, 4, 6, 10)
BOARD_NET_EDGES = (16, 26, 41, 61)
MM_PER_CELL_EDGES = (0.30, 0.45, 0.60, 0.75)

# Net kind from the name alone. The last component of a hierarchical name is matched, case
# ignored. Anything KiCad named by itself (Net-(...) or N-000012) is a signal. The expressions
# were written against the names on the training and validation boards. Names with a prefix
# such as SYS_5V or EXT_VIN stay signals, so the power class is slightly undercounted.
GROUND_RE = re.compile(r"^(?:\w*_)?[ADPV]?GND\w*$|^GROUND$|^EARTH$|^VSS[A-Z]?$|^0V$", re.I)
POWER_RE = re.compile(
    r"^(?:[+-]\d[\w.]*"                         # +5V, +3V3, +3.3V, -12V
    r"|\d+(?:\.\d+)?V\d*(?:_\w+)?"              # 5V, 3V3, 3.3V, 5V_USB
    r"|[AD]?V_?(?:CC|DD|EE|PP|AA|IN|BUS|BATT?|SYS|MOT|RAW|USB|REF)[\w+.-]*"   # VCC, AVDD, VBAT, VIN
    r"|\+?BATT?[+-]?|PWR\d*|POWER\d*|V[+-]|HV)$", re.I)
NOT_POWER_RE = re.compile(r"_EN(?:_L)?$", re.I)   # enables of a rail are signals
AUTO_NAME_RE = re.compile(r"^(?:Net-\(|N-\d+$)")   # names KiCad made up, current and old style


def net_kind(name):
    """ground, power or signal, from the net name."""
    if AUTO_NAME_RE.match(name):
        return "signal"
    leaf = name.strip().rsplit("/", 1)[-1]
    if GROUND_RE.match(leaf):
        return "ground"
    if POWER_RE.match(leaf) and not NOT_POWER_RE.search(leaf):
        return "power"
    return "signal"


# ------------------------------------------------------------------------------------- helpers

def rel(path):
    """Path relative to the repository, for anything that is written to a tracked file."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return p.name


def load_board(data_dir, board_id):
    """Native arrays of one board: x [n, 6, S, S], y [n, 2, S, S], net ids, mm per pixel."""
    with np.load(Path(data_dir) / f"{board_id}.npz") as f:
        return f["x"], f["y"], f["net_ids"].astype(int), float(f["mm_per_px"])


def load_geometry(geom_dir, board_id):
    """Net names, pads per net and the number of nets with at least two pads."""
    with open(Path(geom_dir) / f"{board_id}.json") as f:
        g = json.load(f)
    names = {int(k): v.get("name", "") for k, v in g["nets"].items()}
    pads = Counter(int(p["net"]) for p in g["pads"])
    return names, pads, sum(1 for n, c in pads.items() if n != 0 and c >= 2)


def extent(mask):
    """Row and column extent of a boolean mask as (first row, last row, first col, last col)."""
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if len(rows) == 0:
        return None
    return int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])


def span_mm(x_native, mm_per_px):
    """Half perimeter of the bounding box of this net's pads, in mm, from the native raster.

    The outermost pad pixels are counted in full, so the box is one pixel per axis larger than
    the distance between them. The validation quantiles behind the edges use the same measure.
    """
    e = extent((x_native[1] | x_native[2]) > 0)
    return 0.0 if e is None else float((e[1] - e[0] + 1 + e[3] - e[2] + 1) * mm_per_px)


def span_cells(x_work):
    """Half perimeter in cells of the working grid, as the distance between the outermost pad
    cells (no extra cell per axis, unlike span_mm), so a net inside one cell has span zero."""
    e = extent((x_work[1] | x_work[2]) > 0)
    return 0 if e is None else e[1] - e[0] + e[3] - e[2]


def context_variants(x_native, y_native, factor, rng):
    """Channel 5 at the working size under the four contexts, {name: uint8 [n, S, S]}.

    The rebuilt contexts are drawn at the native size and max pooled, exactly as the stored
    channel is: copper of the chosen other nets on either layer, minus this net's own copper.
    """
    n = len(y_native)
    own = y_native.max(axis=1) > 0
    total = own.sum(axis=0, dtype=np.int32)
    sampled = ((total[None] - own) > 0) & ~own
    keep = rng.random((n, n)) < 0.5
    np.fill_diagonal(keep, False)
    half = np.zeros_like(own)
    for i in range(n):
        if keep[i].any():
            half[i] = own[keep[i]].any(axis=0) & ~own[i]
    stored = tu.downsample(x_native[:, 5], factor)
    return {"stored": stored,
            "sampled": tu.downsample(sampled.astype(np.uint8), factor),
            "half": tu.downsample(half.astype(np.uint8), factor),
            "empty": np.zeros_like(stored)}


@torch.no_grad()
def unet_logits(model, device, x):
    """Logits float32 [n, 2, H, W] for uint8 inputs [n, 6, H, W]."""
    out = []
    for i in range(0, len(x), BATCH):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + BATCH])).float().to(device)
        out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out)


def net_counts(pred, target):
    """(tp, fp, fn) per net and layer, int64 [n, 2, 3], for boolean arrays [n, 2, H, W]."""
    ax = (2, 3)
    return np.stack([(pred & target).sum(ax), (pred & ~target).sum(ax), (~pred & target).sum(ax)],
                    axis=-1).astype(np.int64)


def merged_counts(pred, target):
    """(tp, fp, fn) per net with the two layers merged into one, int64 [n, 3]."""
    p, t = pred.any(axis=1), target.any(axis=1)
    ax = (1, 2)
    return np.stack([(p & t).sum(ax), (p & ~t).sum(ax), (~p & t).sum(ax)], axis=-1).astype(np.int64)


def calibration_counts(prob, target):
    """Ten equal probability bins per layer: float64 [2, 10, 3] of (pixels, sum of p, copper)."""
    out = np.zeros((2, 10, 3))
    bins = np.minimum((prob * 10).astype(np.int64), 9)
    for layer in range(2):
        b = bins[:, layer].ravel()
        out[layer, :, 0] = np.bincount(b, minlength=10)
        out[layer, :, 1] = np.bincount(b, weights=prob[:, layer].ravel().astype(np.float64), minlength=10)
        out[layer, :, 2] = np.bincount(b, weights=target[:, layer].ravel().astype(np.float64), minlength=10)
    return out


def metrics(c):
    """IoU, F1, precision and recall from summed (tp, fp, fn)."""
    tp, fp, fn = (int(v) for v in c)
    return {"iou": round(tp / max(tp + fp + fn, 1), 6), "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 6),
            "precision": round(tp / max(tp + fp, 1), 6), "recall": round(tp / max(tp + fn, 1), 6),
            "tp": tp, "fp": fp, "fn": fn}


def bucket_index(values, edges):
    """Bucket number per value: 0 below the first edge, len(edges) at or above the last."""
    return np.searchsorted(np.asarray(edges), np.asarray(values), side="right")


def range_labels(edges, unit, integer=False, digits=0, lowest=None):
    """Labels such as 'under 10 mm', '10 to 15 mm', '45 mm and over' for a list of edges.

    Integer buckets are named by the values they hold ('4 to 5 pads'); lowest is the smallest
    value that can occur, so that a first bucket with a single value is named by it.
    """
    if integer:
        out = [f"{lowest} {unit}" if lowest == edges[0] - 1 else f"up to {edges[0] - 1} {unit}"]
        for lo, hi in zip(edges, edges[1:]):
            out.append(f"{lo} {unit}" if hi - 1 == lo else f"{lo} to {hi - 1} {unit}")
        return out + [f"{edges[-1]} or more {unit}"]
    f = lambda v: f"{v:.{digits}f}"
    out = [f"under {f(edges[0])} {unit}"]
    out += [f"{f(lo)} to {f(hi)} {unit}" for lo, hi in zip(edges, edges[1:])]
    return out + [f"{f(edges[-1])} {unit} and over"]


# ------------------------------------------------------------------------------ the main pass

def baseline_settings():
    """tau of the heuristic and the tuned LightGBM thresholds, from the tracked baseline file."""
    with open(ROOT / BASELINE_RESULTS) as f:
        base = json.load(f)
    return float(base["heuristic"]["tau"]), base["lightgbm"]["val"]["thresholds"]


def lightgbm_cache_key(held, thresholds):
    """What the cached counts depend on: the boards, the thresholds, the size and the booster
    files themselves (by digest), so retrained boosters never meet counts from the old ones."""
    boosters = {n: hashlib.sha256((ROOT / BASELINE_DIR / f"lightgbm_{n}.txt").read_bytes()).hexdigest()
                for n in tu.LAYER_NAMES}
    return json.dumps({"boards": [[b["board_id"], int(b["n_samples"])] for b in held],
                       "thresholds": thresholds, "size": SIZE, "boosters": boosters}, sort_keys=True)


def lightgbm_worker(args, held):
    """Predict every pixel of every held out net with the two boosters and cache the counts."""
    _, thresholds = baseline_settings()
    thr = np.array([thresholds[n] for n in tu.LAYER_NAMES], np.float32)[:, None, None]
    boosters = [bl.lgb.Booster(model_file=str(ROOT / BASELINE_DIR / f"lightgbm_{n}.txt"))
                for n in tu.LAYER_NAMES]
    counts, merged, t0 = [], [], time.time()
    for bi, b in enumerate(held):
        x_native, y_native, _, _ = load_board(args.data_dir, b["board_id"])
        factor = x_native.shape[-1] // SIZE
        x, target = tu.downsample(x_native, factor), tu.downsample(y_native, factor) > 0
        p = np.empty((len(x), 2, SIZE, SIZE), np.float32)
        for i in range(len(x)):
            feats = bl.pixel_features(x[i])
            for layer in range(2):
                p[i, layer] = boosters[layer].predict(feats, num_threads=args.threads).reshape(SIZE, SIZE)
        pred = p >= thr
        counts.append(net_counts(pred, target))
        merged.append(merged_counts(pred, target))
        if (bi + 1) % 20 == 0 or bi + 1 == len(held):
            print(f"  LightGBM {bi + 1}/{len(held)} boards, {time.time() - t0:.0f}s", flush=True)
    Path(args.cache).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.cache, key=np.array(lightgbm_cache_key(held, thresholds)),
                        counts=np.concatenate(counts), merged=np.concatenate(merged))


def lightgbm_counts(args, held, thresholds):
    """Per net LightGBM counts (counts [N, 2, 3], merged [N, 3]), from the cache when it fits.

    The boosters cannot run in the process that runs the UNets (see the note at the imports), so
    the LightGBM pass runs in a child process and this process only reads the cached counts.
    """
    def read():
        if not Path(args.cache).exists():
            return None
        with np.load(args.cache, allow_pickle=False) as f:
            if str(f["key"]) != lightgbm_cache_key(held, thresholds):
                return None
            return f["counts"], f["merged"]

    cached = None if args.no_cache else read()
    if cached is None:
        print("LightGBM: predicting every pixel in a child process (several minutes)", flush=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--lightgbm-worker",
               "--data-dir", args.data_dir, "--manifest", args.manifest, "--threads", str(args.threads),
               "--limit-boards", str(args.limit_boards)]
        subprocess.run(cmd, check=True)
        cached = read()
        if cached is None:
            raise SystemExit("the LightGBM child process did not leave a usable cache")
    else:
        print(f"LightGBM: counts read from {rel(args.cache)}")
    return cached


def run_models(args, held, device):
    """Run every model on every held out net.

    Returns (per net table, counts per layer, counts with layers merged, calibration counts, baseline settings).
    """
    tau, thresholds = baseline_settings()
    lgb_counts, lgb_merged = lightgbm_counts(args, held, thresholds)
    models = {}
    for name, path in UNETS.items():
        models[name] = tu.load_checkpoint(ROOT / path, device)
        models[name].eval()

    nets, counts, merged = [], {}, {}
    calib = {}   # (model, variant) -> group -> [2, 10, 3]
    add = lambda store, k, v: store.setdefault(k, []).append(v)
    offset, t0 = 0, time.time()
    for bi, b in enumerate(held):
        bid = b["board_id"]
        x_native, y_native, net_ids, mm = load_board(args.data_dir, bid)
        factor = x_native.shape[-1] // SIZE
        x, y = tu.downsample(x_native, factor), tu.downsample(y_native, factor)
        target = y > 0
        n = len(x)
        if n != int(b["n_samples"]):
            raise SystemExit(f"{bid}: {n} samples on disk, {b['n_samples']} in the manifest")
        names, pads, board_nets = load_geometry(args.geom_dir, bid)
        group = "test" if b["in_test_set"] else "other"
        used = target.any(axis=(2, 3))
        for i in range(n):
            name = names.get(int(net_ids[i]), "")
            nets.append({"board_id": bid, "board_index": bi, "group": group, "net_id": int(net_ids[i]),
                         "name": name, "kind": net_kind(name),
                         "span_mm": span_mm(x_native[i], mm), "span_cells": span_cells(x[i]),
                         "n_pads": int(pads.get(int(net_ids[i]), 0)),
                         "layers": "both" if used[i].all() else ("front" if used[i, 0] else "back"),
                         "board_nets": board_nets, "mm_per_cell": mm * factor,
                         "copper_cells": int(target[i].sum())})

        rng = np.random.default_rng([SEED, zlib.crc32(bid.encode())])
        for variant, ctx in context_variants(x_native, y_native, factor, rng).items():
            x_in = x if variant == "stored" else x.copy()
            if variant != "stored":
                x_in[:, 5] = ctx
            for name, model in models.items():
                logits = unet_logits(model, device, x_in)
                pred = logits >= 0
                add(counts, f"{name}/{variant}", net_counts(pred, target))
                add(merged, f"{name}/{variant}", merged_counts(pred, target))
                if name == "unet_owner" and variant in ("stored", "empty"):
                    prob = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
                    c = calibration_counts(prob, target)
                    for g in (group, "all"):
                        slot = calib.setdefault((name, variant), {})
                        slot[g] = slot.get(g, 0) + c

        pred = bl.heuristic_predict(x, tau) >= 0.5
        add(counts, "heuristic/stored", net_counts(pred, target))
        add(merged, "heuristic/stored", merged_counts(pred, target))
        offset += n
        if (bi + 1) % 20 == 0 or bi + 1 == len(held):
            print(f"  {bi + 1}/{len(held)} boards, {offset} nets, {time.time() - t0:.0f}s", flush=True)

    counts = {k: np.concatenate(v) for k, v in counts.items()}
    merged = {k: np.concatenate(v) for k, v in merged.items()}
    counts["lightgbm/stored"], merged["lightgbm/stored"] = lgb_counts, lgb_merged
    if len(lgb_counts) != offset:
        raise SystemExit("the LightGBM cache does not cover the same nets, rerun with --no-cache")
    settings = {"tau": tau, "lightgbm_thresholds": thresholds}
    return nets, counts, merged, calib, settings


def validation_basis(args, boards):
    """Quantiles on the owner split validation boards that the bucket edges were rounded from.

    Net attributes are taken over nets, board attributes over boards (each board once).
    """
    _, _, _, desc = tu.split_samples(boards, "owner")
    v = {"span_mm": [], "span_cells": [], "n_pads": [], "board_nets": [], "mm_per_cell": []}
    for bid in desc["val_boards"]:
        x_native, _, net_ids, mm = load_board(args.data_dir, bid)
        factor = x_native.shape[-1] // SIZE
        x = tu.downsample(x_native, factor)
        _, pads, board_nets = load_geometry(args.geom_dir, bid)
        v["board_nets"].append(board_nets)
        v["mm_per_cell"].append(mm * factor)
        for i in range(len(x)):
            v["span_mm"].append(span_mm(x_native[i], mm))
            v["span_cells"].append(span_cells(x[i]))
            v["n_pads"].append(pads.get(int(net_ids[i]), 0))
    q = (20, 40, 60, 80)
    return {"n_boards": len(desc["val_boards"]), "n_nets": len(v["span_mm"]), "percentiles": list(q),
            "over_nets": ["span_mm", "span_cells", "n_pads"], "over_boards": ["board_nets", "mm_per_cell"],
            **{k: [round(float(a), 3) for a in np.percentile(vals, q)] for k, vals in v.items()}}


# -------------------------------------------------------------------------------- aggregation

def group_masks(nets):
    g = np.array([r["group"] for r in nets])
    return {"test": g == "test", "other": g == "other", "all": np.ones(len(nets), bool)}


def slice_definitions(nets):
    """Every slice as (name, description, labels, bucket number per net)."""
    col = lambda k: np.array([r[k] for r in nets])
    kinds, layers = ("ground", "power", "signal"), ("front", "back", "both")
    return [
        ("span_mm", "half perimeter of the pad bounding box in mm, from the 256 px raster, with the "
                    "outermost pad pixels counted in full (one pixel per axis more than the distance "
                    "between them)",
         range_labels(SPAN_MM_EDGES, "mm"), bucket_index(col("span_mm"), SPAN_MM_EDGES)),
        ("span_cells", "half perimeter of the pad bounding box in cells of the 128 px grid, as the "
                       "distance between the outermost pad cells",
         range_labels(SPAN_CELL_EDGES, "cells", integer=True), bucket_index(col("span_cells"), SPAN_CELL_EDGES)),
        ("n_pads", "pads on the net in the board geometry",
         range_labels(PAD_EDGES, "pads", integer=True, lowest=2), bucket_index(col("n_pads"), PAD_EDGES)),
        ("human_layers", "layers that carry the human copper of the net; a via counts on both",
         ["front only", "back only", "both layers"], np.array([layers.index(v) for v in col("layers")])),
        ("net_kind", "ground, power or signal from the net name (see net_kind in the result file)",
         list(kinds), np.array([kinds.index(v) for v in col("kind")])),
        ("board_nets", "nets with at least two pads on the board",
         range_labels(BOARD_NET_EDGES, "nets", integer=True), bucket_index(col("board_nets"), BOARD_NET_EDGES)),
        ("mm_per_cell", "size of one 128 px cell in mm",
         range_labels(MM_PER_CELL_EDGES, "mm", digits=2), bucket_index(col("mm_per_cell"), MM_PER_CELL_EDGES)),
    ]


def bucket_row(sel, nets, counts, merged):
    """Accumulated metrics of every model on the selected nets."""
    board = np.array([r["board_index"] for r in nets])
    row = {"n_nets": int(sel.sum()), "n_boards": int(len(set(board[sel])))}
    for label, key in SLICE_MODELS:
        c = counts[key][sel]                       # [k, 2, 3]
        both = c.sum(axis=1)                       # [k, 3] with the layers added
        m = metrics(both.sum(axis=0))
        predicted, human = both[:, 0] + both[:, 1], both[:, 0] + both[:, 2]
        net_recall = both[:, 0] / np.maximum(human, 1)
        k = max(len(both), 1)
        share = lambda mask: round(float(mask.sum() / k), 6)
        middle = lambda v: round(float(np.median(v)), 6) if len(v) else 0.0
        m["no_copper_share"] = share(predicted == 0)
        m["no_overlap_share"] = share(both[:, 0] == 0)
        m["low_recall_share"] = share(net_recall < LOW_RECALL)
        m["high_recall_share"] = share(net_recall >= HIGH_RECALL)
        m["median_net_recall"] = middle(net_recall)
        m["median_predicted_cells"] = middle(predicted)
        m["median_human_cells"] = middle(human)
        m["copper_ratio"] = round(float(predicted.sum() / max(human.sum(), 1)), 6)
        front = c[:, 0, 0].sum() + c[:, 0, 1].sum()
        m["predicted_front_share"] = round(float(front / max(predicted.sum(), 1)), 6)
        m["iou_layers_merged"] = metrics(merged[key][sel].sum(axis=0))["iou"]
        row[label] = m
    return row


def headline(sel, counts, n_pixels):
    """Per layer and overall metrics in the layout of the tracked held out files."""
    c = counts[sel].sum(axis=0)                    # [2, 3]
    out = tu.metrics_from_counts(c[:, 0], c[:, 1], c[:, 2], n_pixels)
    out["n_nets"] = int(sel.sum())
    return out


def board_sums(c, board, n_boards):
    """Sum per net counts [n, 2, 3] to per board (tp, fp, fn) with the layers added: [B, 3]."""
    out = np.zeros((n_boards, 3), np.int64)
    np.add.at(out, board, c.sum(axis=1))
    return out


def iou_of(c):
    c = np.asarray(c, np.float64)
    return c[..., 0] / np.maximum(c.sum(axis=-1), 1)


def paired_difference(a, b, rng):
    """IoU of b minus IoU of a on the same boards, with a board level bootstrap interval.

    a and b are per board (tp, fp, fn) tables [B, 3]. Boards are resampled with replacement,
    the pixel counts are summed again and the two IoU values are subtracted.
    """
    draws = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    diff = iou_of(b[draws].sum(axis=1)) - iou_of(a[draws].sum(axis=1))
    per_a, per_b = iou_of(a), iou_of(b)
    return {"iou_a": round(float(iou_of(a.sum(axis=0))), 6), "iou_b": round(float(iou_of(b.sum(axis=0))), 6),
            "difference_b_minus_a": round(float(iou_of(b.sum(axis=0)) - iou_of(a.sum(axis=0))), 6),
            "bootstrap_95": [round(float(v), 6) for v in np.percentile(diff, (2.5, 97.5))],
            "n_boards": len(a), "boards_b_higher": int((per_b > per_a).sum()),
            "boards_a_higher": int((per_a > per_b).sum()), "boards_equal": int((per_a == per_b).sum())}


def calibration_table(c):
    """Ten rows from a [10, 3] table of (pixels, sum of p, copper pixels)."""
    total, copper = c[:, 0].sum(), c[:, 2].sum()
    return [{"bin": f"{i / 10:.1f} to {(i + 1) / 10:.1f}", "n_pixels": int(c[i, 0]),
             "pixel_share": round(float(c[i, 0] / max(total, 1)), 8),
             "mean_predicted": round(float(c[i, 1] / max(c[i, 0], 1)), 6),
             "observed_copper_rate": round(float(c[i, 2] / max(c[i, 0], 1)), 6),
             "copper_share": round(float(c[i, 2] / max(copper, 1)), 6)} for i in range(10)]


def check_tracked(result_all):
    """Compare the all boards counts with the tracked held out files, layer by layer."""
    out = {}
    for model, (path, keys) in TRACKED.items():
        with open(ROOT / path) as f:
            ref = json.load(f)
        for k in keys:
            ref = ref[k]
        mine = result_all[model]
        same = all(mine[layer][c] == ref[layer][c] for layer in tu.LAYER_NAMES for c in ("tp", "fp", "fn"))
        out[model] = {"tracked_file": path, "identical_counts": bool(same),
                      "tracked_iou": ref["overall"]["iou"], "computed_iou": mine["overall"]["iou"]}
    return out


def require_reproduction(res, mismatch_path):
    """Stop before any output is written when the counts differ from a tracked held out file.

    The result of the failed run goes to a local file, so the tracked outputs of the last good
    run stay in place.
    """
    for m, r in res["reproduction"].items():
        print(f"reproduces {r['tracked_file']} ({m}): {r['identical_counts']}")
    if all(r["identical_counts"] for r in res["reproduction"].values()):
        return
    Path(mismatch_path).parent.mkdir(parents=True, exist_ok=True)
    Path(mismatch_path).write_text(to_json(res) + "\n")
    raise SystemExit("the all boards counts do not match a tracked held out file, see above; nothing "
                     f"under docs was written and this run's result is in {rel(mismatch_path)}; "
                     "if the baselines were retrained, rerun with --no-cache")


def kind_summary(nets, masks):
    """Counts per net kind and group."""
    kinds = np.array([r["kind"] for r in nets])
    out = {"rule": "the last component of the net name, case ignored; ground is checked first, "
                   "then power; names that KiCad generated (Net-(...)) and everything else are signal",
           "ground_regex": GROUND_RE.pattern, "power_regex": POWER_RE.pattern,
           "not_power_regex": NOT_POWER_RE.pattern, "counts": {}}
    for g in GROUPS:
        out["counts"][g] = {k: int(((kinds == k) & masks[g]).sum()) for k in ("ground", "power", "signal")}
    out["median_span_mm"], out["median_pads"] = {}, {}
    for k in ("ground", "power", "signal"):
        mine = [r for r in nets if r["kind"] == k]
        out["median_span_mm"][k] = round(float(np.median([r["span_mm"] for r in mine])), 2) if mine else 0.0
        out["median_pads"][k] = float(np.median([r["n_pads"] for r in mine])) if mine else 0.0
    out["signal_nets_with_generated_names"] = int(sum(bool(AUTO_NAME_RE.match(r["name"])) for r in nets))
    out["generated_name_regex"] = AUTO_NAME_RE.pattern
    return out


def analyse(args, held, nets, counts, merged, calib, settings, basis, device):
    masks = group_masks(nets)
    board = np.array([r["board_index"] for r in nets])
    n_boards = len(held)
    is_test = np.array([bool(b["in_test_set"]) for b in held])
    board_masks = {"test": is_test, "other": ~is_test, "all": np.ones(n_boards, bool)}
    px = SIZE * SIZE

    res = {
        "description": "Error analysis of the copper predictors on the held out boards at 128 px. "
                       "Written by scripts/error_analysis.py; see its docstring for the definitions.",
        "command": ".venv/bin/python scripts/error_analysis.py",
        "settings": {"size": SIZE, "unet_threshold": 0.5, "heuristic_tau": settings["tau"],
                     "lightgbm_thresholds": settings["lightgbm_thresholds"], "seed": SEED,
                     "bootstrap_draws": N_BOOT, "device": device.type,
                     "models": {**UNETS, "lightgbm": BASELINE_DIR, "heuristic": BASELINE_RESULTS},
                     "manifest": rel(args.manifest), "limit_boards": args.limit_boards},
        "groups": {g: {"n_boards": int(board_masks[g].sum()), "n_nets": int(masks[g].sum()),
                       "what": {"test": "held out boards on the PCBWorld test lists",
                                "other": "other held out boards from the repositories of the test boards",
                                "all": "every held out board"}[g]} for g in GROUPS},
        "bucket_edges": {"span_mm": list(SPAN_MM_EDGES), "span_cells": list(SPAN_CELL_EDGES),
                         "n_pads": list(PAD_EDGES), "board_nets": list(BOARD_NET_EDGES),
                         "mm_per_cell": list(MM_PER_CELL_EDGES),
                         "rule": "a value equal to an edge goes to the bucket above it",
                         "basis": "span edges are the validation quantiles below rounded to 5 mm and to "
                                  "5 cells; cell size edges are an even 0.15 mm grid close to the "
                                  "validation quantiles; board size edges are round numbers set by hand "
                                  "(only the first follows the validation quantiles) and so are the pad "
                                  "buckets, because most nets have two pads",
                         "validation_quantiles": basis},
    }

    # (1) headline, per layer, per group, per model
    res["headline"] = {g: {m: headline(masks[g], counts[f"{m}/stored"], int(masks[g].sum()) * px)
                           for m in ("unet_owner", "unet_random", "lightgbm", "heuristic")} for g in GROUPS}
    for g in GROUPS:
        for m in res["headline"][g]:
            res["headline"][g][m]["iou_layers_merged"] = metrics(merged[f"{m}/stored"][masks[g]].sum(axis=0))["iou"]
    res["reproduction"] = (check_tracked(res["headline"]["all"]) if not args.limit_boards
                           else {"skipped": "smoke run on a subset of boards"})

    # (2) slices: every field goes to the CSV, the result file keeps the ones the report reads
    res["slices"] = {"note": "iou, precision and recall are accumulated over the nets of a bucket, both "
                             "layers; no_copper_share is the share of nets with no predicted copper "
                             "cell at all; low_recall_share is the share of nets with under a quarter "
                             "of their human copper cells predicted; median_net_recall is the median "
                             "over nets of that covered share; unet_owner_empty is the owner split "
                             "UNet with an empty context; the other held out boards, more columns and "
                             "the random split UNet are in error_analysis_slices.csv"}
    full = {}
    for g in GROUPS:
        full[g] = {}
        if g in JSON_SLICE_GROUPS:
            res["slices"][g] = {}
        for name, what, labels, idx in slice_definitions(nets):
            rows = [{"bucket": label, **bucket_row(masks[g] & (idx == k), nets, counts, merged)}
                    for k, label in enumerate(labels)]
            full[g][name] = rows
            if g in JSON_SLICE_GROUPS:
                res["slices"][g][name] = {"what": what, "buckets": [
                    {"bucket": r["bucket"], "n_nets": r["n_nets"], "n_boards": r["n_boards"],
                     **{m: {f: round(r[m][f], 4) for f in JSON_SLICE_FIELDS} for m in JSON_SLICE_MODELS}}
                    for r in rows]}
    res["net_kind"] = kind_summary(nets, masks)

    # (3) context shift and (4) owner split against random split, both with paired intervals
    rng = np.random.default_rng(SEED)
    per_board = {k: board_sums(c, board, n_boards) for k, c in counts.items()}
    res["context"] = {}
    for g in GROUPS:
        res["context"][g] = {}
        for m in UNETS:
            entry = {}
            for v in VARIANTS:
                h = headline(masks[g], counts[f"{m}/{v}"], int(masks[g].sum()) * px)
                entry[v] = {"overall": h["overall"], "front_iou": h["front"]["iou"], "back_iou": h["back"]["iou"]}
            sel = board_masks[g]
            entry["paired"] = {
                f"{v}_minus_stored": paired_difference(per_board[f"{m}/stored"][sel], per_board[f"{m}/{v}"][sel], rng)
                for v in ("sampled", "half", "empty")}
            res["context"][g][m] = entry
    res["owner_vs_random"] = {
        g: {v: paired_difference(per_board[f"unet_owner/{v}"][board_masks[g]],
                                 per_board[f"unet_random/{v}"][board_masks[g]], rng)
            for v in ("stored", "empty")} for g in GROUPS}
    res["owner_vs_random"]["note"] = "a is the owner split model, b the random split model"
    res["context"]["note"] = "in every paired block a is the stored context and b the named one"

    # (5) calibration of the owner split UNet
    res["calibration"] = {"note": "every pixel of every net, ten equal bins of the predicted probability; "
                                  "copper_share is the share of all human copper cells that fall in the bin",
                          "model": "unet_owner"}
    for (m, v), by_group in calib.items():
        res["calibration"][v] = {g: {"both_layers": calibration_table(c.sum(axis=0))}
                                 for g, c in by_group.items()}
        if "all" in by_group:
            res["calibration"][v]["all"].update(front=calibration_table(by_group["all"][0]),
                                                back=calibration_table(by_group["all"][1]))
    return res, per_board, full


# ------------------------------------------------------------------------------------ outputs

def to_json(obj, level=0):
    """JSON text with one line per leaf record, so the tracked result file stays small and
    still reads top down: a dict or list goes on one line when none of its members nests deeper
    than one level of plain values."""
    flat = lambda o: not isinstance(o, (dict, list))
    if flat(obj):
        return json.dumps(obj)
    members = list(obj.values()) if isinstance(obj, dict) else obj
    if all(flat(m) or (isinstance(m, list) and all(flat(e) for e in m)) for m in members):
        return json.dumps(obj)
    pad = " " * (level + 1)
    if isinstance(obj, dict):
        body = [f"{pad}{json.dumps(str(k))}: {to_json(val, level + 1)}" for k, val in obj.items()]
        return "{\n" + ",\n".join(body) + "\n" + " " * level + "}"
    return "[\n" + ",\n".join(pad + to_json(val, level + 1) for val in obj) + "\n" + " " * level + "]"


def write_slices_csv(full, path):
    fields = ["group", "slice", "bucket", "n_nets", "n_boards", "model", "iou", "precision", "recall", "f1",
              "no_copper_share", "no_overlap_share", "low_recall_share", "high_recall_share",
              "median_net_recall", "median_predicted_cells", "median_human_cells", "copper_ratio",
              "predicted_front_share", "iou_layers_merged", "tp", "fp", "fn"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for g in GROUPS:
            for name, rows in full[g].items():
                for row in rows:
                    for label, _ in SLICE_MODELS:
                        w.writerow({"group": g, "slice": name, "bucket": row["bucket"], "n_nets": row["n_nets"],
                                    "n_boards": row["n_boards"], "model": label, **row[label]})


def write_boards_csv(held, nets, per_board, path):
    n_nets = Counter(r["board_index"] for r in nets)
    first = {}
    for r in nets:
        first.setdefault(r["board_index"], r)
    keys = sorted(per_board)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["board_id", "group", "n_nets", "board_nets", "mm_per_cell"]
                   + [f"{k.replace('/', '_')}_{c}" for k in keys for c in ("tp", "fp", "fn")])
        for bi, b in enumerate(held):
            r = first[bi]
            w.writerow([b["board_id"], r["group"], n_nets[bi], r["board_nets"], round(r["mm_per_cell"], 4)]
                       + [int(v) for k in keys for v in per_board[k][bi]])


def write_nets_csv(nets, counts, path):
    keys = sorted(counts)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        base = ["board_id", "group", "net_id", "name", "kind", "span_mm", "span_cells", "n_pads", "layers",
                "board_nets", "mm_per_cell", "copper_cells"]
        w.writerow(base + [f"{k.replace('/', '_')}_{c}" for k in keys for c in ("tp", "fp", "fn")])
        for i, r in enumerate(nets):
            w.writerow([r[k] if not isinstance(r[k], float) else round(r[k], 4) for k in base]
                       + [int(v) for k in keys for v in counts[k][i].sum(axis=0)])


def make_figures(res, fig_dir):
    """Two bar charts, drawn from the result file alone."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, grid = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "text.color": ink,
                         "axes.labelcolor": ink, "axes.edgecolor": soft, "xtick.color": ink,
                         "ytick.color": soft, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    def bars(ax, groups, series, ylabel, ymax, digits=2):
        """Grouped bars with the value written above every bar. series: [(label, colour, values)]."""
        width = 0.8 / len(series)
        for k, (label, colour, values) in enumerate(series):
            xs = np.arange(len(groups)) + (k - (len(series) - 1) / 2) * width
            ax.bar(xs, values, width, color=colour, edgecolor="white", linewidth=1.5, label=label, zorder=2)
            for x, v in zip(xs, values):
                ax.text(x, v + ymax * 0.012, f"{v:.{digits}f}", ha="center", va="bottom", fontsize=8, color=ink)
        ax.set_xticks(np.arange(len(groups)), groups)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, ymax)
        ax.yaxis.grid(True, color=grid, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=1)

    rows = res["slices"]["all"]["span_mm"]["buckets"]
    groups = [f"{r['bucket'][0].upper()}{r['bucket'][1:]}\n{r['n_nets']} nets" for r in rows]
    series = [("UNet", "#257de0", [r["unet_owner"]["iou"] for r in rows]),
              ("LightGBM", "#f47230", [r["lightgbm"]["iou"] for r in rows]),
              ("Distance heuristic", "#00b894", [r["heuristic"]["iou"] for r in rows])]
    top = max(max(s[2]) for s in series)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bars(ax, groups, series, "IoU on copper pixels", np.ceil(top * 1.25 * 20) / 20)
    ax.set_xlabel("Net span (half perimeter of the pad bounding box)")
    ax.set_title("IoU by net span", loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "error_by_net_span.png", dpi=200)
    plt.close(fig)

    ctx = res["context"]
    groups = [f"Test boards\n{res['groups']['test']['n_boards']} boards, {res['groups']['test']['n_nets']} nets",
              f"Other held out boards\n{res['groups']['other']['n_boards']} boards, {res['groups']['other']['n_nets']} nets"]
    value = lambda v: [ctx[g]["unet_owner"][v]["overall"]["iou"] for g in ("test", "other")]
    series = [("Full context (human copper of all other nets)", "#1757ac", value("stored")),
              ("Half context (a random half of the other nets)", "#338ced", value("half")),
              ("Empty context", "#84b9f3", value("empty"))]
    top = max(max(s[2]) for s in series)
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bars(ax, groups, series, "IoU on copper pixels", np.ceil(top * 1.45 * 20) / 20, digits=3)
    ax.set_title("IoU by context", loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "error_context.png", dpi=200)
    plt.close(fig)
    return [fig_dir / "error_by_net_span.png", fig_dir / "error_context.png"]


# --------------------------------------------------------------------------------------- main

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(tu.DEFAULT_DATA))
    p.add_argument("--geom-dir", default=str(ROOT / "data/geom"))
    p.add_argument("--manifest", default=str(tu.DEFAULT_MANIFEST))
    p.add_argument("--device", default="auto", help="auto picks cuda, then mps, then cpu")
    p.add_argument("--threads", type=int, default=3, help="threads for the LightGBM prediction")
    p.add_argument("--no-cache", action="store_true", help="recompute the LightGBM counts")
    p.add_argument("--figures-only", action="store_true", help="redraw the figures from the result file")
    p.add_argument("--lightgbm-worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--limit-boards", type=int, default=0,
                   help="smoke run on this many test and this many other boards; outputs go to "
                        "data/results/error_smoke")
    a = p.parse_args()
    smoke = ROOT / "data/results/error_smoke"
    a.results_dir = smoke if a.limit_boards else ROOT / "docs/results"
    a.fig_dir = smoke if a.limit_boards else ROOT / "docs/figures"
    local = smoke if a.limit_boards else ROOT / "data/results"
    a.cache = str(local / "error_analysis_lightgbm.npz")
    a.nets_csv = str(local / "error_analysis_nets.csv")
    return a


def main():
    args = parse_args()
    out_json = Path(args.results_dir) / "error_analysis.json"
    if args.figures_only:
        with open(out_json) as f:
            res = json.load(f)
        for path in make_figures(res, args.fig_dir):
            print(f"wrote {rel(path)}")
        return

    t0 = time.time()
    boards = tu.load_manifest(args.manifest)
    held = [b for b in boards if b["held_out"]]
    if args.limit_boards:
        k = args.limit_boards
        held = ([b for b in held if b["in_test_set"]][:k] + [b for b in held if not b["in_test_set"]][:k])
        held.sort(key=lambda b: b["board_id"])
    if args.lightgbm_worker:
        lightgbm_worker(args, held)
        return
    device = tu.pick_device(args.device)
    print(f"{len(held)} held out boards, {sum(int(b['n_samples']) for b in held)} nets, "
          f"{SIZE} px, device {device.type}")

    basis = validation_basis(args, boards)
    nets, counts, merged, calib, settings = run_models(args, held, device)
    res, per_board, full = analyse(args, held, nets, counts, merged, calib, settings, basis, device)

    for g in GROUPS:
        h = res["headline"][g]
        print(f"{g:5s} {res['groups'][g]['n_boards']:3d} boards {res['groups'][g]['n_nets']:4d} nets: "
              + "  ".join(f"{m} {h[m]['overall']['iou']:.3f}" for m in h))
    if not args.limit_boards:
        require_reproduction(res, ROOT / "data/results/error_analysis_mismatch.json")

    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    out_json.write_text(to_json(res) + "\n")
    write_slices_csv(full, Path(args.results_dir) / "error_analysis_slices.csv")
    write_boards_csv(held, nets, per_board, Path(args.results_dir) / "error_analysis_boards.csv")
    write_nets_csv(nets, counts, args.nets_csv)
    figures = make_figures(res, args.fig_dir)

    for g in ("test", "other"):
        c = res["context"][g]["unet_owner"]
        print(f"context {g}: " + "  ".join(f"{v} {c[v]['overall']['iou']:.3f}" for v in VARIANTS))
    for path in [out_json, Path(args.results_dir) / "error_analysis_slices.csv",
                 Path(args.results_dir) / "error_analysis_boards.csv", Path(args.nets_csv)] + figures:
        print(f"wrote {rel(path)}")
    print(f"done in {(time.time() - t0) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
