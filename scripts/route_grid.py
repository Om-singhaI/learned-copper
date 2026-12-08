"""Guided grid routing: does a copper prediction help a classical maze router?

Two protocols share one router.

The first one is the 128 px run with two arms, unguided and UNet guided:

    .venv/bin/python scripts/route_grid.py --phase sweep                 # lambda sweep, 30 owner split validation boards
    .venv/bin/python scripts/route_grid.py --phase held-out              # both settings on the held out boards, chosen lambda
    .venv/bin/python scripts/route_grid.py --phase all --limit-boards 2  # quick end to end run
    .venv/bin/python scripts/route_grid.py --summarize-only              # rebuild the summary from the CSV files

The second one compares four cost map sources (arms) at a chosen grid and clearance halo:

    .venv/bin/python scripts/route_grid.py --phase arms-sweep --grid 256 --halo 0     # lambda per guide, validation boards
    .venv/bin/python scripts/route_grid.py --phase arms-held-out --grid 256 --halo 0  # held out boards, chosen lambdas
    .venv/bin/python scripts/route_grid.py --phase arms-alone --grid 256 --halo 0     # each net alone on the empty board
    .venv/bin/python scripts/route_grid.py --phase arms --grid 256 --halo 1           # the three phases above in one go
    .venv/bin/python scripts/route_grid.py --phase arms-summary --grid 256 --figure   # tracked CSV, summary JSON, figure

Grid. The rasters are stored at 256 px. --grid 128 max pools them by 2 (train_unet.downsample), the
resolution of the trained model data/models/unet_owner_128/model.pt; --grid 256 routes on the stored
raster. One cell is mm_per_px * (256 / grid) mm wide. --model-grid is the resolution the guide is computed
at (default 128): when the router grid is finer, the six input channels are max pooled to the model grid
exactly as in training, the guide is computed there and its probabilities are repeated (nearest) back up
to the router grid. With --model-grid equal to --grid nothing is pooled.

Router. Two layer A star. Within a layer the grid is 8 connected; a diagonal move is refused when either
of the two orthogonal cells it passes between is blocked, so a track cannot squeeze between two touching
obstacles. A via moves between the layers at the same cell and occupies that cell on both layers.
Obstacles are cells outside the outline, pads of other nets on that layer, copper of the context (channel 5)
on both layers, and copper placed by earlier nets of the same run. With --halo N the pads and copper of
other nets are grown by N cells (3 by 3 structuring element) on their own layer before they block; the
outline is not grown. This net's own pads are free cells and its terminals, with or without a halo.
A terminal is one 4 connected component of the net's pad cells, with front and back joined at the same
cell (a through hole pad is one terminal). Multi terminal nets are built one pad at a time: every cell
of the connected tree is an A star source and the search stops at the first cell of any not yet
connected pad, so each new pad is joined to the nearest point of the tree. When the search exhausts the
grid the connection fails, the partial copper stays, and the routing continues from the next pad.

Costs. Unguided: 1 per step (sqrt 2 on diagonals), V per via (default 10). Guided with a probability
p per layer: entering a cell costs 1 + lambda * (1 - p_layer(cell)) (times sqrt 2 on diagonals) and a
via costs V * (1 + lambda * (1 - max(p_front, p_back))). Lambda 0 is the unguided router.

Guides (--guide, used by the arms phases). none: no cost map. unet: sigmoid of the model output.
heuristic: baselines.heuristic_predict, exp(-d / tau) with d the distance to this net's own pads and tau
as chosen in docs/results/baselines_owner_128.json; it knows nothing about other boards and is the non
learned control. oracle: the human copper of the net itself (y, per layer) as p, the reference for a
perfect prediction of that copper. It is not a strict limit on completion: another cost map can finish
more nets, and the hard limit is setting (c) below.

Settings. (a) single net: the human copper of all other nets (channel 5 as stored) is fixed and each net is
routed alone. (b) full board: channel 5 starts empty and all sampled nets of the board are routed in a
fixed order; the router's own copper accumulates into the obstacles and into channel 5, and the guide
for each net is recomputed from that state. Orders: the stored sample order, and shortest first by the
half perimeter of the net's pad bounding box. The arms phases add (c) empty board: each net alone,
unguided, with only the outline and the pads of other nets in its way. A net that fails there fails in
every run of setting (b) at the same grid and halo, so its count bounds what any order or guide can do.

Lambda rule of the arms phases, fixed before any held out board was routed in these phases (the 128 px
run of the first protocol on the same boards came earlier): per guide, the lambda among
the nonzero candidates with the most nets completed in setting (b) on the validation boards, both orders
pooled; ties go to the fewer vias, then to the smaller lambda.

Outputs under data/results. First protocol: route_grid_sweep.json, route_grid_single_net.csv (one row per
net and run), route_grid_full_board.csv (one row per board, order and guidance), route_grid_summary.json
(also copied to docs/results). Arms phases: route_grid_<grid>_h<halo>_sweep.json and _sweep_boards.csv,
route_grid_<grid>_h<halo>_boards.csv (one row per board, setting, order and arm) and _nets.csv (one row per
net), the same pair with _alone in the name for setting (c); arms-summary writes
docs/results/route_grid_<grid>_boards.csv and route_grid_<grid>_summary.json. Held out boards whose stored
rasters are byte identical are listed in the summary under duplicate_boards; the paired comparisons are
given over every board and, in the _distinct blocks, with each such group counted once.
The routes stay on the grid: nothing is written back to KiCad and no design rule check is run.
"""
import argparse
import csv
import hashlib
import heapq
import json
import math
import pathlib
import shutil
import sys
import time
import zlib
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


import train_unet as tu  # noqa: E402

GRID = 128
MODEL_GRID = 128
SQ2 = math.sqrt(2.0)
INF = float("inf")
LAMBDAS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0)
DEFAULT_MODEL = ROOT / "data/models/unet_owner_128/model.pt"
# The arms phases: cost map sources, the second UNet (trained on the random split) that is routed as
# one extra arm on the test boards, and where the heuristic's tau and the human geometry come from.
GUIDES = ("none", "heuristic", "unet", "oracle")
SECOND_MODEL = ROOT / "data/models/unet_random_128/model.pt"
SECOND_ARM = "unet_random_split"
BASELINE_RESULT = ROOT / "docs/results/baselines_owner_128.json"
GEOM_DIR = ROOT / "data/geom"
ORDERS = ("stored", "shortest")
HALO_STRUCT = np.ones((3, 3), bool)
LAMBDA_RULE = ("per guide, the nonzero lambda with the most nets completed in the full board setting on the "
               "validation boards, both orders pooled; ties go to the fewer vias, then to the smaller lambda")


def rel_path(path):
    """Path as stored in result files: relative to the repository when inside it."""
    path = pathlib.Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)
RESULTS = ROOT / "data/results"
DOC_RESULTS = ROOT / "docs/results"
FORWARD_CHUNK = 16

# Label structure on a [layer, row, col] stack: 8 connected within a layer, the two layers joined only
# at the same cell. Used for terminals (pads) and for the human copper connectivity checks.
STRUCT_8 = np.zeros((3, 3, 3), bool)
STRUCT_8[1] = True
STRUCT_8[0, 1, 1] = STRUCT_8[2, 1, 1] = True
STRUCT_4 = np.zeros((3, 3, 3), bool)
STRUCT_4[1, 1, :] = STRUCT_4[1, :, 1] = True
STRUCT_4[0, 1, 1] = STRUCT_4[2, 1, 1] = True

SINGLE_NET_FIELDS = [
    "phase", "board_id", "idx", "net_id", "split", "in_test_set", "tier", "run", "lam", "guided",
    "n_terminals", "n_pad_cells", "hpwl_cells", "completed", "failed_connections", "length_mm",
    "length_cells", "vias", "expansions", "seconds", "copper_crc", "human_length_mm", "human_length_cells",
    "human_via_cells", "human_via_blobs", "human_components", "human_free_components",
    "human_free_components_4", "human_connected", "mm_per_cell",
]
FULL_BOARD_FIELDS = [
    "phase", "board_id", "split", "in_test_set", "tier", "order", "run", "lam", "guided", "n_nets",
    "attempted", "completed", "connections", "failed_connections", "length_mm", "vias", "expansions",
    "seconds", "human_length_mm", "human_via_cells", "human_via_blobs", "human_connected_nets", "mm_per_cell",
]
# Arms phases. One row per net (local only) and one row per board, setting, order and arm. The ref_
# columns are sums over the nets this arm completed whose human copper joins all their terminals on the
# grid: router length and vias next to the human track length and via count from the board geometry.
ARM_KEYS = ["setting", "grid", "halo", "order", "arm", "lam", "board_id", "split", "in_test_set"]
ARM_NET_FIELDS = ARM_KEYS + [
    "idx", "net_id", "n_terminals", "completed", "failed_connections", "length_cells", "vias", "route_cells",
    "on_human_same", "on_human_any", "human_connected", "human_cells", "human_length_mm", "human_vias",
    "expansions", "seconds", "copper_crc",
]
ARM_BOARD_FIELDS = ARM_KEYS + [
    "n_nets", "attempted", "completed", "board_routed", "connections", "failed_connections", "length_cells",
    "length_mm", "vias", "route_cells", "on_human_same", "on_human_any", "ref_nets", "ref_length_mm",
    "ref_human_length_mm", "ref_vias", "ref_human_vias", "expansions", "seconds", "mm_per_cell",
]
# What goes to docs/results: no timings, so the file is the same on every rerun.
TRACKED_BOARD_FIELDS = [f for f in ARM_BOARD_FIELDS if f not in ("grid", "split", "expansions", "seconds")]
ARM_TYPES = {"setting": str, "order": str, "arm": str, "board_id": str, "split": str, "lam": float,
             "length_cells": float, "length_mm": float, "ref_length_mm": float, "ref_human_length_mm": float,
             "mm_per_cell": float, "seconds": float, "human_length_mm": float}


# ------------------------------------------------------------------------------------------ grid

_NEIGH_CACHE = {}


def neighbour_table(H, W):
    """Per cell, the in layer moves as (target cell, length multiplier, orth1, orth2).

    orth1 and orth2 are the two orthogonal cells a diagonal move passes between, or -1 for a straight
    move. Cells are flat row major indices within one layer. Built once per grid size.
    """
    key = (H, W)
    if key not in _NEIGH_CACHE:
        table = []
        for r in range(H):
            for c in range(W):
                moves = []
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        rr, cc = r + dr, c + dc
                        if (dr == 0 and dc == 0) or not (0 <= rr < H and 0 <= cc < W):
                            continue
                        if dr and dc:
                            moves.append((rr * W + cc, SQ2, r * W + cc, rr * W + c))
                        else:
                            moves.append((rr * W + cc, 1.0, -1, -1))
                table.append(tuple(moves))
        _NEIGH_CACHE[key] = table
    return _NEIGH_CACHE[key]


def astar(blocked, cost, via_cost, sources, goal, h, N, neigh):
    """Heap based A star from all sources to the first popped goal cell.

    blocked, goal: bytes or bytearray of length 2N (layer major), cost: list of 2N entry costs,
    via_cost: list of N via costs, h: list of N heuristic values (layer independent), neigh: the
    neighbour table. Returns (goal node or -1, parent list, number of expanded nodes).
    """
    g = [INF] * (2 * N)
    parent = [-1] * (2 * N)
    closed = bytearray(2 * N)
    heap = []
    for s in sources:
        g[s] = 0.0
        heap.append((h[s % N], 0.0, s))
    heapq.heapify(heap)
    push, pop = heapq.heappush, heapq.heappop
    expansions = 0
    while heap:
        _, ng_u, u = pop(heap)
        if closed[u]:
            continue
        closed[u] = 1
        expansions += 1
        if goal[u]:
            return u, parent, expansions
        gu = -ng_u
        if u >= N:
            base, rc = N, u - N
        else:
            base, rc = 0, u
        for v, mult, o1, o2 in neigh[rc]:
            vv = base + v
            if blocked[vv] or closed[vv]:
                continue
            if o1 >= 0 and (blocked[base + o1] or blocked[base + o2]):
                continue
            ng = gu + cost[vv] * mult
            if ng < g[vv]:
                g[vv] = ng
                parent[vv] = u
                push(heap, (ng + h[v], -ng, vv))
        vv = rc + (N - base)  # the same cell on the other layer
        if not blocked[vv] and not closed[vv]:
            ng = gu + via_cost[rc]
            if ng < g[vv]:
                g[vv] = ng
                parent[vv] = u
                push(heap, (ng + h[rc], -ng, vv))
    return -1, parent, expansions


def heuristic_grid(bboxes, H, W):
    """Octile distance from every cell to the nearest of the given (r0, r1, c0, c1) boxes, as a flat list."""
    rows = np.arange(H, dtype=np.float64)[:, None]
    cols = np.arange(W, dtype=np.float64)[None, :]
    h = np.full((H, W), INF)
    for r0, r1, c0, c1 in bboxes:
        dy = np.maximum(0.0, np.maximum(r0 - rows, rows - r1))
        dx = np.maximum(0.0, np.maximum(c0 - cols, cols - c1))
        h = np.minimum(h, np.maximum(dx, dy) + (SQ2 - 1.0) * np.minimum(dx, dy))
    return h.ravel().tolist()


def label_terminals(pads):
    """Connected components of the [2, H, W] pad mask; returns (labels, n, cells per label, bbox per label).

    Components are 4 connected within a layer, which matches the router's rule that two cells touching
    only at a corner between two blocked cells are not joined; pads are axis aligned rectangles, so a
    real pad is never split by this.
    """
    labels, n = ndimage.label(pads, structure=STRUCT_4)
    flat = labels.ravel()
    order = np.argsort(flat, kind="stable")
    counts = np.bincount(flat, minlength=n + 1)
    starts = np.cumsum(counts) - counts
    cells = {k: order[starts[k]:starts[k] + counts[k]].tolist() for k in range(1, n + 1)}
    bboxes = {}
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is not None:
            bboxes[k] = (sl[1].start, sl[1].stop - 1, sl[2].start, sl[2].stop - 1)
    return labels, n, cells, bboxes


def base_obstacles(x6, context, own=None, halo=0):
    """Blocked cells per layer before this net's pads are freed.

    Outside the outline and the context copper block both layers; other nets' pads block their layer;
    own (the router's copper from earlier nets, [2, H, W] bool) blocks per layer. With halo N the pads
    and copper of other nets are grown by N cells on their own layer (3 by 3 structuring element) before
    they block; the outline is not grown. route_net frees this net's own pad cells afterwards, so a pad
    that sits inside a neighbour's halo stays a usable terminal.
    """
    outside = x6[0] == 0
    ctx = context > 0
    solid = np.stack([(x6[3] > 0) | ctx, (x6[4] > 0) | ctx])
    if own is not None:
        solid |= own
    if halo:
        solid = np.stack([ndimage.binary_dilation(layer, structure=HALO_STRUCT, iterations=int(halo))
                          for layer in solid])
    return solid | outside


def hpwl(x6):
    """Half perimeter of the bounding box of this net's pads, in cells."""
    pads = (x6[1] > 0) | (x6[2] > 0)
    rows, cols = np.flatnonzero(pads.any(axis=1)), np.flatnonzero(pads.any(axis=0))
    if len(rows) == 0:
        return 0
    return int(rows[-1] - rows[0] + cols[-1] - cols[0])


def route_net(x6, obstacles, p, lam, via_cost_base, neigh=None):
    """Route one net. Returns a dict with the copper placed and the counts.

    x6: [6, H, W] uint8 input (channels 1 and 2 are this net's pads). obstacles: [2, H, W] bool.
    p: [2, H, W] copper probabilities, or None for the unguided router. lam: lambda.
    """
    t0 = time.time()
    _, H, W = x6.shape
    N = H * W
    neigh = neigh or neighbour_table(H, W)
    pads = x6[1:3] > 0
    blocked_arr = obstacles & ~pads
    blocked = bytes(blocked_arr.astype(np.uint8).ravel())
    if p is None:
        cost = [1.0] * (2 * N)
        via_cost = [float(via_cost_base)] * N
    else:
        p = np.asarray(p, dtype=np.float64)
        cost = (1.0 + lam * (1.0 - p)).ravel().tolist()
        via_cost = (via_cost_base * (1.0 + lam * (1.0 - p.max(axis=0)))).ravel().tolist()

    labels, n_term, cells, bboxes = label_terminals(pads)
    copper = np.zeros((2, H, W), bool)
    out = {"n_terminals": int(n_term), "n_pad_cells": int(pads.sum()), "hpwl_cells": hpwl(x6),
           "length_cells": 0.0, "vias": 0, "failed_connections": 0, "expansions": 0}
    if n_term >= 2:
        label_flat = labels.ravel().tolist()
        goal = bytearray(2 * N)
        for k in range(2, n_term + 1):
            for u in cells[k]:
                goal[u] = 1
        remaining = list(range(2, n_term + 1))
        tree = list(cells[1])
        copper_flat = copper.ravel()
        while remaining:
            h = heuristic_grid([bboxes[k] for k in remaining], H, W)
            u, parent, exp = astar(blocked, cost, via_cost, tree, goal, h, N, neigh)
            out["expansions"] += exp
            if u < 0:
                out["failed_connections"] += 1
                k = remaining.pop(0)  # start a fresh tree from the next pad
                for c in cells[k]:
                    goal[c] = 0
                tree = list(cells[k])
                continue
            k = label_flat[u]
            remaining.remove(k)
            for c in cells[k]:
                goal[c] = 0
            path = [u]
            while parent[path[-1]] >= 0:
                path.append(parent[path[-1]])
            for a, b in pairwise(path):
                if abs(a - b) == N:
                    out["vias"] += 1
                else:
                    ra, ca = divmod(a % N, W)
                    rb, cb = divmod(b % N, W)
                    out["length_cells"] += SQ2 if (ra != rb and ca != cb) else 1.0
            copper_flat[path] = True
            tree.extend(path[:-1])
            tree.extend(cells[k])
    copper &= ~pads
    out["completed"] = n_term >= 1 and out["failed_connections"] == 0
    out["copper"] = copper
    out["copper_crc"] = zlib.crc32(np.packbits(copper).tobytes())
    out["seconds"] = time.time() - t0
    return out


# ------------------------------------------------------------------------------------- reference

def human_reference(y2, x6, obstacles):
    """Lengths and vias of the human net from y, and whether its copper connects the terminals at 128."""
    hy = y2 > 0
    pads = x6[1:3] > 0
    both = hy[0] & hy[1]
    free = obstacles & ~pads
    out = {
        "human_length_cells": int(hy.sum()),
        "human_via_cells": int(both.sum()),
        "human_via_blobs": int(ndimage.label(both, structure=np.ones((3, 3), bool))[1]),
        "human_components": int(ndimage.label(pads | hy, structure=STRUCT_8)[1]),
        "human_free_components": int(ndimage.label(pads | (hy & ~free), structure=STRUCT_8)[1]),
        "human_free_components_4": int(ndimage.label(pads | (hy & ~free), structure=STRUCT_4)[1]),
    }
    out["human_connected"] = out["human_components"] <= 1
    return out


# ------------------------------------------------------------------------------------------ model

def predict(model, device, x_batch):
    """Sigmoid probabilities [n, 2, H, W] float32 for uint8 inputs [n, 6, H, W]."""
    out = []
    with torch.no_grad():
        for i in range(0, len(x_batch), FORWARD_CHUNK):
            xb = torch.from_numpy(np.ascontiguousarray(x_batch[i:i + FORWARD_CHUNK])).float().to(device)
            out.append(torch.sigmoid(model(xb)).cpu().numpy())
    if not out:
        return np.zeros((0, 2) + tuple(x_batch.shape[-2:]), np.float32)
    return np.concatenate(out)


def load_board(data_dir, board_id, grid=GRID):
    """Return (x, y, net_ids, mm_per_cell) at the requested grid (max pooled from the stored size)."""
    with np.load(Path(data_dir) / f"{board_id}.npz") as f:
        x, y, net_ids, mm = f["x"], f["y"], f["net_ids"], float(f["mm_per_px"])
    factor = x.shape[-1] // grid
    if factor < 1 or x.shape[-1] % grid:
        raise SystemExit(f"{board_id}: raster size {x.shape[-1]} is not a multiple of {grid}")
    return tu.downsample(x, factor), tu.downsample(y, factor), net_ids, mm * factor


# ----------------------------------------------------------------------------------------- guides

def upsample_nearest(p, factor):
    """Repeat every cell factor times along the last two axes, the block layout train_unet.downsample pools."""
    if factor == 1:
        return p
    return np.repeat(np.repeat(p, factor, axis=-2), factor, axis=-1)


def heuristic_tau(path=BASELINE_RESULT):
    """Tau of the distance heuristic as scripts/baselines.py chose it on the owner split training boards."""
    with open(path) as f:
        return float(json.load(f)["heuristic"]["tau"])


class GuideSource:
    """Copper probabilities [n, 2, G, G] at the router grid G for a named guide.

    models maps a guide name ("unet", or the name of an extra model arm) to a loaded network. The learned
    guides and the heuristic are computed at model_grid: the inputs are max pooled from the router grid
    exactly as training pools them (train_unet.downsample) and the probabilities are repeated back up, so
    tau keeps the unit it was chosen in. The oracle is the human copper y of the net at the router grid.
    """

    def __init__(self, grid, model_grid=MODEL_GRID, models=None, device=None, tau=None):
        if grid < model_grid or grid % model_grid:
            raise ValueError(f"router grid {grid} must be a multiple of the model grid {model_grid}")
        self.grid, self.model_grid, self.factor = grid, model_grid, grid // model_grid
        self.models, self.device, self.tau = dict(models or {}), device, tau

    def probabilities(self, guide, x_batch, y_batch=None):
        if guide == "none":
            return None
        if guide == "oracle":
            return (np.asarray(y_batch) > 0).astype(np.float32)
        x_model = tu.downsample(np.asarray(x_batch), self.factor)
        if guide == "heuristic":
            from baselines import heuristic_predict  # imported here because it pulls in lightgbm

            if self.tau is None:
                self.tau = heuristic_tau()
            p = heuristic_predict(x_model, self.tau)
        elif guide in self.models:
            p = predict(self.models[guide], self.device, x_model)
        else:
            raise ValueError(f"unknown guide {guide!r}")
        return upsample_nearest(p, self.factor)


# --------------------------------------------------------------------------------------- settings

def run_single_net(board, x, y, net_ids, mm, model, device, lams, via_cost, phase, neigh):
    """Setting (a) on one board: each net alone against the human copper of the other nets."""
    rows = []
    p_all = predict(model, device, x) if lams else None
    for idx in range(len(x)):
        x6 = x[idx]
        obs = base_obstacles(x6, x6[5])
        human = human_reference(y[idx], x6, obs)
        human["human_length_mm"] = human["human_length_cells"] * mm
        runs = [("unguided", None, 0.0)] + [("guided", p_all[idx], lam) for lam in lams]
        for name, p, lam in runs:
            res = route_net(x6, obs, p, lam, via_cost, neigh)
            res.pop("copper")
            rows.append({"phase": phase, "board_id": board["board_id"], "idx": idx, "net_id": int(net_ids[idx]),
                         "split": board["_split"], "in_test_set": board.get("in_test_set", False),
                         "tier": board.get("tier", ""), "run": name, "lam": lam, "guided": name == "guided",
                         "length_mm": res["length_cells"] * mm, "mm_per_cell": mm, **res, **human})
    return rows


def run_full_board(board, x, y, net_ids, mm, model, device, lam, via_cost, order_name, guided, phase, neigh):
    """Setting (b) on one board: sequential routing from an empty context in the given order."""
    t0 = time.time()
    n, _, H, W = x.shape
    if order_name == "stored":
        order = list(range(n))
    elif order_name == "shortest":
        order = sorted(range(n), key=lambda i: (hpwl(x[i]), i))
    else:
        raise ValueError(order_name)
    own = np.zeros((2, H, W), bool)
    context = np.zeros((H, W), np.uint8)
    tot = {"attempted": 0, "completed": 0, "connections": 0, "failed_connections": 0, "length_mm": 0.0,
           "vias": 0, "expansions": 0, "human_length_mm": 0.0, "human_via_cells": 0, "human_via_blobs": 0,
           "human_connected_nets": 0}
    for idx in order:
        x6 = x[idx]
        obs = base_obstacles(x6, np.zeros((H, W), np.uint8), own)
        p = None
        if guided:
            x_in = x6.copy()
            x_in[5] = context
            p = predict(model, device, x_in[None])[0]
        res = route_net(x6, obs, p, lam, via_cost, neigh)
        own |= res["copper"]
        context |= res["copper"].any(axis=0).astype(np.uint8)
        human = human_reference(y[idx], x6, obs)
        if res["n_terminals"] >= 2:
            tot["attempted"] += 1
            tot["completed"] += int(res["completed"])
            tot["connections"] += res["n_terminals"] - 1
            tot["failed_connections"] += res["failed_connections"]
        tot["length_mm"] += res["length_cells"] * mm
        tot["vias"] += res["vias"]
        tot["expansions"] += res["expansions"]
        tot["human_length_mm"] += human["human_length_cells"] * mm
        tot["human_via_cells"] += human["human_via_cells"]
        tot["human_via_blobs"] += human["human_via_blobs"]
        tot["human_connected_nets"] += int(human["human_connected"])
    return {"phase": phase, "board_id": board["board_id"], "split": board["_split"],
            "in_test_set": board.get("in_test_set", False), "tier": board.get("tier", ""), "order": order_name,
            "run": "guided" if guided else "unguided", "lam": lam if guided else 0.0, "guided": guided,
            "n_nets": n, "seconds": time.time() - t0, "mm_per_cell": mm, **tot}


# ------------------------------------------------------------------------------------------- arms

def net_order(x, order_name):
    """Routing order of the nets of one board: as stored, or shortest first by pad bounding box."""
    if order_name == "stored":
        return list(range(len(x)))
    if order_name == "shortest":
        return sorted(range(len(x)), key=lambda i: (hpwl(x[i]), i))
    raise ValueError(order_name)


def route_board_arm(x, y, source, guide, lam, via_cost, setting, order_name, halo, neigh=None):
    """Route every net of one board with one cost map source; returns the route_net result per net index.

    setting "full_board": from an empty board in the given order, each route becoming an obstacle and
    context for the nets after it. setting "single_net": each net alone against the human copper of the
    other nets (channel 5 as stored). setting "empty_board": each net alone with nothing but the outline
    and the pads of the other nets in its way, which no order and no cost map can beat on this grid.
    """
    n, _, H, W = x.shape
    results = [None] * n
    empty = np.zeros((H, W), np.uint8)
    if setting in ("single_net", "empty_board"):
        p_all = source.probabilities(guide, x, y)
        for idx in range(n):
            obs = base_obstacles(x[idx], x[idx][5] if setting == "single_net" else empty, None, halo)
            results[idx] = route_net(x[idx], obs, None if p_all is None else p_all[idx], lam, via_cost, neigh)
        return results
    if setting != "full_board":
        raise ValueError(setting)
    own = np.zeros((2, H, W), bool)
    context = np.zeros((H, W), np.uint8)
    for idx in net_order(x, order_name):
        x6 = x[idx]
        obs = base_obstacles(x6, empty, own, halo)
        p = None
        if guide != "none":
            x_in = x6.copy()
            x_in[5] = context
            p = source.probabilities(guide, x_in[None], y[idx][None])[0]
        res = route_net(x6, obs, p, lam, via_cost, neigh)
        own |= res["copper"]
        context |= res["copper"].any(axis=0).astype(np.uint8)
        results[idx] = res
    return results


def human_geometry(geom_dir, board_id):
    """Human track length in mm and via count per net id from the extracted geometry; {} without a file."""
    path = Path(geom_dir) / f"{board_id}.json"
    if not path.exists():
        return {}
    with open(path) as f:
        d = json.load(f)
    out = {}
    for t in d.get("tracks", []):
        out.setdefault(int(t["net"]), [0.0, 0])[0] += math.hypot(t["a"][0] - t["b"][0], t["a"][1] - t["b"][1])
    for v in d.get("vias", []):
        out.setdefault(int(v["net"]), [0.0, 0])[1] += 1
    return {net: (length, vias) for net, (length, vias) in out.items()}


def human_nets(x, y, net_ids, geom):
    """Per net reference: whether the human copper and the pads are one piece on this grid, the human
    copper cells, and the track length and via count from the geometry (None when it is missing)."""
    out = []
    for idx in range(len(x)):
        hy = y[idx] > 0
        pieces = ndimage.label((x[idx, 1:3] > 0) | hy, structure=STRUCT_8)[1]
        length, vias = geom.get(int(net_ids[idx]), (None, None))
        out.append({"human_connected": pieces <= 1, "human_cells": int(hy.sum()),
                    "human_length_mm": length, "human_vias": vias})
    return out


def overlap_counts(copper, y2):
    """Routed cells, how many lie on this net's human copper on the same layer, and on either layer.

    copper: [2, H, W] bool as returned by route_net (a via cell counts once per layer); y2: [2, H, W].
    """
    human = np.asarray(y2) > 0
    either = human[0] | human[1]
    return int(copper.sum()), int((copper & human).sum()), int((copper & either).sum())


def arm_rows(keys, results, y, net_ids, human, mm):
    """The per net rows and the board row of one arm from the route_net results of one board."""
    net_rows = []
    for idx, res in enumerate(results):
        cells, same, either = overlap_counts(res["copper"], y[idx])
        net_rows.append({**keys, "idx": idx, "net_id": int(net_ids[idx]), "n_terminals": res["n_terminals"],
                         "completed": bool(res["completed"]), "failed_connections": res["failed_connections"],
                         "length_cells": res["length_cells"], "vias": res["vias"], "route_cells": cells,
                         "on_human_same": same, "on_human_any": either, **human[idx],
                         "expansions": res["expansions"], "seconds": res["seconds"],
                         "copper_crc": res["copper_crc"]})
    return net_rows, board_row(keys, net_rows, mm)


def board_row(keys, net_rows, mm):
    """Totals of one arm on one board. A net counts as attempted when it has two or more terminals."""
    att = [r for r in net_rows if r["n_terminals"] >= 2]
    done = [r for r in att if r["completed"]]
    ref = [r for r in done if r["human_connected"] and r["human_length_mm"]]
    total = lambda rows, k: sum(r[k] for r in rows)
    length_cells = total(net_rows, "length_cells")
    return {**keys, "n_nets": len(net_rows), "attempted": len(att), "completed": len(done),
            "board_routed": len(done) == len(att), "connections": sum(r["n_terminals"] - 1 for r in att),
            "failed_connections": total(att, "failed_connections"),
            "length_cells": round(length_cells, 2), "length_mm": round(length_cells * mm, 2),
            "vias": total(net_rows, "vias"), "route_cells": total(net_rows, "route_cells"),
            "on_human_same": total(net_rows, "on_human_same"), "on_human_any": total(net_rows, "on_human_any"),
            "ref_nets": len(ref), "ref_length_mm": round(total(ref, "length_cells") * mm, 2),
            "ref_human_length_mm": round(total(ref, "human_length_mm"), 2), "ref_vias": total(ref, "vias"),
            "ref_human_vias": total(ref, "human_vias"), "expansions": total(net_rows, "expansions"),
            "seconds": round(total(net_rows, "seconds"), 3), "mm_per_cell": round(mm, 5)}


def summarize_arm(rows):
    """Totals over the board rows of one arm: completion, boards fully routed, vias, overlap with the
    human copper of the same net, and length and vias next to the human route."""
    if not rows:
        return None
    total = lambda k: sum(r[k] for r in rows)
    att, comp, cells = total("attempted"), total("completed"), total("route_cells")
    human_mm, human_vias = total("ref_human_length_mm"), total("ref_human_vias")
    return {
        "lam": rows[0]["lam"],
        "n_boards": len(rows),
        "nets_attempted": att,
        "nets_completed": comp,
        "completion_rate": comp / att if att else None,
        "boards_routed": sum(bool(r["board_routed"]) for r in rows),
        "boards_routed_rate": sum(bool(r["board_routed"]) for r in rows) / len(rows),
        "length_mm": float(total("length_mm")),
        "vias": int(total("vias")),
        "route_cells": int(cells),
        "overlap_same_layer": total("on_human_same") / cells if cells else None,
        "overlap_either_layer": total("on_human_any") / cells if cells else None,
        "ref_nets": int(total("ref_nets")),
        "length_ratio_human": float(total("ref_length_mm") / human_mm) if human_mm else None,
        "ref_vias": int(total("ref_vias")),
        "ref_human_vias": int(human_vias),
        "via_ratio_human": float(total("ref_vias") / human_vias) if human_vias else None,
    }


def sign_test_p(better, worse):
    """Exact two sided sign test: the chance of a split at least this uneven among better + worse fair coins."""
    n = better + worse
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(better, worse) + 1)) / 2 ** n
    return min(1.0, 2.0 * tail)


def duplicate_boards(data_dir, board_ids):
    """Groups of boards whose stored rasters are byte identical in x and y, each group sorted by board id.

    Such boards give the same rows in every run, so a per board test must count each group once.
    Returns None when a raster is missing, so that the caller can keep an earlier answer.
    """
    groups = {}
    for bid in sorted(board_ids):
        path = Path(data_dir) / f"{bid}.npz"
        if not path.exists():
            return None
        with np.load(path) as f:
            x, y = f["x"], f["y"]
        digest = hashlib.sha1(repr((x.shape, y.shape)).encode())
        digest.update(np.ascontiguousarray(x).tobytes())
        digest.update(np.ascontiguousarray(y).tobytes())
        groups.setdefault(digest.hexdigest(), []).append(bid)
    return sorted(g for g in groups.values() if len(g) > 1)


def paired_comparison(rows, ref_rows, drop=()):
    """One arm against a reference arm on the boards both ran: per board nets completed (better, worse,
    same, sign test), net totals, boards fully routed, vias, and the same layer overlap share.
    Boards listed in drop are left out."""
    ref = {r["board_id"]: r for r in ref_rows}
    pairs = [(r, ref[r["board_id"]]) for r in rows if r["board_id"] in ref and r["board_id"] not in drop]
    if not pairs:
        return None
    better = sum(a["completed"] > b["completed"] for a, b in pairs)
    worse = sum(a["completed"] < b["completed"] for a, b in pairs)
    share = lambda r: r["on_human_same"] / r["route_cells"]
    routed = [(a, b) for a, b in pairs if a["route_cells"] and b["route_cells"]]
    higher = sum(share(a) > share(b) for a, b in routed)
    lower = sum(share(a) < share(b) for a, b in routed)
    return {
        "n_boards": len(pairs), "better": better, "worse": worse, "same": len(pairs) - better - worse,
        "sign_test_p": sign_test_p(better, worse),
        "nets_arm": sum(a["completed"] for a, _ in pairs), "nets_reference": sum(b["completed"] for _, b in pairs),
        "net_delta": sum(a["completed"] - b["completed"] for a, b in pairs),
        "boards_routed_arm": sum(bool(a["board_routed"]) for a, _ in pairs),
        "boards_routed_reference": sum(bool(b["board_routed"]) for _, b in pairs),
        "vias_arm": sum(a["vias"] for a, _ in pairs), "vias_reference": sum(b["vias"] for _, b in pairs),
        "overlap_boards_higher": higher, "overlap_boards_lower": lower,
        "overlap_boards_same": len(routed) - higher - lower, "overlap_sign_test_p": sign_test_p(higher, lower),
    }


# ---------------------------------------------------------------------------------------- summary

def mean(v):
    v = list(v)
    return float(np.mean(v)) if v else None


def median(v):
    v = list(v)
    return float(np.median(v)) if v else None


def summarize_single(rows, reference_rows=None):
    """Completion, length ratio and vias for one run's rows (nets with at least two terminals).

    The length ratio is averaged over nets completed by this run and by the reference run (the unguided
    router), with a positive human length; without a reference, over the nets this run completed.
    """
    rows = [r for r in rows if r["n_terminals"] >= 2]
    ref_done = None
    if reference_rows is not None:
        ref_done = {(r["board_id"], r["idx"]) for r in reference_rows if r["completed"] and r["n_terminals"] >= 2}
    done = [r for r in rows if r["completed"]]
    both = [r for r in done if ref_done is None or (r["board_id"], r["idx"]) in ref_done]
    ratio_rows = [r for r in both if r["human_length_cells"] > 0]
    ratios = [r["length_cells"] / r["human_length_cells"] for r in ratio_rows]
    connected = [r for r in rows if r["human_connected"]]
    out = {
        "n_nets": len(rows),
        "n_boards": len({r["board_id"] for r in rows}),
        "completed": len(done),
        "completion_rate": len(done) / len(rows) if rows else None,
        "n_human_connected": len(connected),
        "completion_rate_human_connected": (sum(r["completed"] for r in connected) / len(connected)
                                            if connected else None),
        "n_both_completed": len(both),
        "length_ratio_mean": mean(ratios),
        "length_ratio_median": median(ratios),
        "length_ratio_of_sums": (sum(r["length_cells"] for r in ratio_rows)
                                 / sum(r["human_length_cells"] for r in ratio_rows)) if ratio_rows else None,
        "vias_mean_both_completed": mean(r["vias"] for r in both),
        "vias_mean_all": mean(r["vias"] for r in rows),
        "human_via_cells_mean_both_completed": mean(r["human_via_cells"] for r in both),
        "human_via_blobs_mean_both_completed": mean(r["human_via_blobs"] for r in both),
        "expansions_mean": mean(r["expansions"] for r in rows),
        "seconds_total": float(sum(r["seconds"] for r in rows)),
        "seconds_per_board": float(sum(r["seconds"] for r in rows)) / max(1, len({r["board_id"] for r in rows})),
    }
    return out


def diagnose_failures(rows, limit=12):
    """Why the unguided single net router failed: classes and concrete examples."""
    failed = [r for r in rows if r["n_terminals"] >= 2 and not r["completed"]]
    classes = {"human_not_connected_by_tracks": [], "human_path_cut_by_obstacles_at_128": [],
               "human_path_only_diagonal_squeeze": [], "unexplained": []}
    for r in failed:
        if r["human_components"] > 1:
            key = "human_not_connected_by_tracks"
        elif r["human_free_components"] > 1:
            key = "human_path_cut_by_obstacles_at_128"
        elif r["human_free_components_4"] > 1:
            key = "human_path_only_diagonal_squeeze"
        else:
            key = "unexplained"
        classes[key].append(r)
    single = [r for r in rows if r["n_terminals"] < 2]
    out = {"n_failed": len(failed), "n_single_terminal_excluded": len(single),
           "single_terminal_examples": [f"{r['board_id']} idx {r['idx']} net {r['net_id']}" for r in single[:6]],
           "classes": {}}
    for key, rs in classes.items():
        out["classes"][key] = {
            "count": len(rs),
            "examples": [f"{r['board_id']} idx {r['idx']} net {r['net_id']} terminals {r['n_terminals']} "
                         f"failed {r['failed_connections']} hpwl {r['hpwl_cells']}" for r in rs[:limit]],
        }
    return out


def summarize_full(rows):
    """Totals for one (order, run) group of full board rows."""
    if not rows:
        return None
    att, comp = sum(r["attempted"] for r in rows), sum(r["completed"] for r in rows)
    hl = sum(r["human_length_mm"] for r in rows)
    return {
        "n_boards": len(rows),
        "nets_attempted": att,
        "nets_completed": comp,
        "completion_rate": comp / att if att else None,
        "connections": sum(r["connections"] for r in rows),
        "failed_connections": sum(r["failed_connections"] for r in rows),
        "length_mm": float(sum(r["length_mm"] for r in rows)),
        "human_length_mm": float(hl),
        "length_ratio_of_sums": float(sum(r["length_mm"] for r in rows) / hl) if hl else None,
        "vias": int(sum(r["vias"] for r in rows)),
        "human_via_cells": int(sum(r["human_via_cells"] for r in rows)),
        "human_via_blobs": int(sum(r["human_via_blobs"] for r in rows)),
        "seconds_per_board": float(sum(r["seconds"] for r in rows)) / len(rows),
        "boards_all_nets_completed": int(sum(r["completed"] == r["attempted"] for r in rows)),
    }


def lambda0_check(rows):
    """Compare guided lambda 0 rows with unguided rows net by net."""
    unguided = {(r["board_id"], r["idx"]): r for r in rows if r["run"] == "unguided"}
    zero = [r for r in rows if r["run"] == "guided" and float(r["lam"]) == 0.0]
    keys = ("completed", "length_cells", "vias", "copper_crc", "expansions", "failed_connections")
    mismatches = []
    for r in zero:
        u = unguided.get((r["board_id"], r["idx"]))
        if u is None:
            continue
        bad = [k for k in keys if u[k] != r[k] and not (isinstance(u[k], float) and abs(u[k] - r[k]) < 1e-9)]
        if bad:
            mismatches.append({"board_id": r["board_id"], "idx": r["idx"], "fields": bad})
    return {"n_nets_compared": len(zero), "n_boards": len({r["board_id"] for r in zero}),
            "n_mismatches": len(mismatches), "mismatch_examples": mismatches[:10],
            "identical": bool(zero) and not mismatches}


# ------------------------------------------------------------------------------------------- io

def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    if not Path(path).exists():
        return []
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out = {}
            for k, v in r.items():
                if v in ("True", "False"):
                    out[k] = v == "True"
                else:
                    try:
                        out[k] = int(v)
                    except ValueError:
                        try:
                            out[k] = float(v)
                        except ValueError:
                            out[k] = v
            rows.append(out)
    return rows


class CsvAppender:
    """Writes rows as they arrive so a killed run still leaves its finished boards on disk."""

    def __init__(self, path, fields):
        self.f = open(path, "w", newline="")  # noqa: SIM115, closed by close() at the end of the phase
        self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        self.w.writeheader()

    def add(self, rows):
        self.w.writerows(rows)
        self.f.flush()

    def close(self):
        self.f.close()


def pick_boards(manifest_path, limit_boards, sweep_boards, max_held_out):
    """Sweep boards: the first sweep_boards owner split validation boards by id. Held out: all with held_out."""
    boards = tu.load_manifest(manifest_path)
    _, val, held_out, _ = tu.split_samples(boards, "owner")
    by_id = {b["board_id"]: b for b in boards}
    val_ids = sorted({bid for bid, _ in val})[:sweep_boards]
    sweep = [dict(by_id[b], _split="validation") for b in val_ids]
    held = [dict(b, _split="held_out") for b in sorted(held_out, key=lambda b: b["board_id"])]
    if max_held_out:
        held = held[:max_held_out]
    if limit_boards:
        sweep, held = sweep[:limit_boards], held[:limit_boards]
    return sweep, held


def choose_lambda(per_lambda, ratio_key="length_ratio_mean"):
    """Highest completion rate; ties (within 1e-9) go to the lowest value of ratio_key, then to the smaller lambda.

    per_lambda maps the lambda (as a string) to a summary with completion_rate and ratio_key. ratio_key is
    the length ratio in the 128 px phases and the via count in the arms phases.
    """
    best, best_key = None, None
    for lam_str, s in sorted(per_lambda.items(), key=lambda kv: float(kv[0])):
        if not s:
            continue
        ratio = s.get(ratio_key)
        key = (-round(s["completion_rate"] or 0.0, 9), ratio if ratio is not None else INF)
        if best_key is None or key < best_key:
            best, best_key = float(lam_str), key
    return best


def resolution_check(boards, data_dir, via_cost, grid=256):
    """Unguided setting (a) at the stored 256 px grid, to measure how much the 128 grid alone blocks.

    Returns the completion rate at the finer grid over the same boards, with the human path checks.
    """
    neigh = neighbour_table(grid, grid)
    n = done = connected_free = single = 0
    t0 = time.time()
    for b in boards:
        x, y, _ids, _mm = load_board(data_dir, b["board_id"], grid)
        for idx in range(len(x)):
            x6 = x[idx]
            obs = base_obstacles(x6, x6[5])
            res = route_net(x6, obs, None, 0.0, via_cost, neigh)
            if res["n_terminals"] < 2:
                single += 1
                continue
            human = human_reference(y[idx], x6, obs)
            n += 1
            done += int(res["completed"])
            connected_free += int(human["human_free_components"] <= 1)
    return {"grid": grid, "n_boards": len(boards), "n_nets": n, "completed": done,
            "completion_rate": done / n if n else None,
            "human_path_unblocked_rate": connected_free / n if n else None,
            "n_single_terminal_excluded": single, "seconds": time.time() - t0}


def print_table(title, groups):
    print(f"\n{title}")
    print(f"{'run':<34}{'nets':>7}{'done':>7}{'rate':>8}{'len ratio':>11}{'vias':>8}{'s/board':>9}")
    for name, s in groups:
        if not s:
            continue
        nets = s.get("n_nets", s.get("nets_attempted"))
        done = s.get("completed", s.get("nets_completed"))
        ratio = s.get("length_ratio_mean", s.get("length_ratio_of_sums"))
        vias = s.get("vias_mean_both_completed", s.get("vias"))
        rate = s.get("completion_rate")
        print(f"{name:<34}{nets:>7}{done:>7}{(rate if rate is not None else 0):>8.3f}"
              f"{(ratio if ratio is not None else 0):>11.3f}{(vias if vias is not None else 0):>8.2f}"
              f"{s.get('seconds_per_board', 0):>9.1f}")


# ------------------------------------------------------------------------------------------ main

def phase_sweep(args, model, device, sweep_boards, neigh):
    lams = [float(v) for v in args.lambdas.split(",")]
    app = CsvAppender(RESULTS / "route_grid_sweep_single_net.csv", SINGLE_NET_FIELDS)
    rows, t0 = [], time.time()
    for i, b in enumerate(sweep_boards, start=1):
        x, y, net_ids, mm = load_board(args.data_dir, b["board_id"])
        tb = time.time()
        new = run_single_net(b, x, y, net_ids, mm, model, device, lams, args.via_cost, "sweep", neigh)
        app.add(new)
        rows.extend(new)
        done = sum(r["completed"] for r in new if r["run"] == "unguided" and r["n_terminals"] >= 2)
        att = sum(1 for r in new if r["run"] == "unguided" and r["n_terminals"] >= 2)
        print(f"sweep {i}/{len(sweep_boards)} {b['board_id'][:40]:<40} nets {len(x):3d} unguided {done}/{att} "
              f"{time.time() - tb:6.1f}s", flush=True)
    app.close()
    ung = [r for r in rows if r["run"] == "unguided"]
    sweep = {
        "boards": [b["board_id"] for b in sweep_boards],
        "lambdas": lams, "via_cost": args.via_cost, "grid": GRID, "model": rel_path(args.model),
        "unguided": summarize_single(ung),
        "per_lambda": {str(lam): summarize_single([r for r in rows if r["run"] == "guided" and r["lam"] == lam], ung)
                       for lam in lams},
        "lambda0_check": lambda0_check(rows),
        "unguided_failure_diagnosis": diagnose_failures(ung),
        "seconds_total": time.time() - t0,
    }
    # a common set: nets completed by every run, so the length comparison is over the same nets
    common = None
    for name in ["unguided"] + [f"g{lam}" for lam in lams]:
        sel = ([r for r in rows if r["run"] == "unguided"] if name == "unguided"
               else [r for r in rows if r["run"] == "guided" and r["lam"] == float(name[1:])])
        done = {(r["board_id"], r["idx"]) for r in sel if r["completed"] and r["n_terminals"] >= 2
                and r["human_length_cells"] > 0}
        common = done if common is None else common & done
    sweep["common_completed_nets"] = len(common)
    sweep["length_ratio_mean_common"] = {
        "unguided": mean(r["length_cells"] / r["human_length_cells"] for r in ung if (r["board_id"], r["idx"]) in common),
        **{str(lam): mean(r["length_cells"] / r["human_length_cells"] for r in rows
                          if r["run"] == "guided" and r["lam"] == lam and (r["board_id"], r["idx"]) in common)
           for lam in lams}}
    sweep["vias_mean_common"] = {
        "unguided": mean(r["vias"] for r in ung if (r["board_id"], r["idx"]) in common),
        **{str(lam): mean(r["vias"] for r in rows if r["run"] == "guided" and r["lam"] == lam
                          and (r["board_id"], r["idx"]) in common) for lam in lams}}
    sweep["chosen_lambda_single_net"] = choose_lambda(sweep["per_lambda"])
    print_table("lambda sweep, setting (a), validation boards",
                [("unguided", sweep["unguided"])] + [(f"guided lambda {lam:g}", sweep["per_lambda"][str(lam)])
                                                    for lam in lams])
    print(f"lambda 0 check: {sweep['lambda0_check']}")
    print(f"setting (a) rule picks lambda {sweep['chosen_lambda_single_net']}", flush=True)

    # Setting (a) cannot separate lambdas on completion: the search is complete, so every lambda finds a
    # path whenever one exists, and the unguided path is the shortest by construction. The same rule
    # is therefore also applied to setting (b), where earlier nets change what later nets can do.
    fapp = CsvAppender(RESULTS / "route_grid_sweep_full_board.csv", FULL_BOARD_FIELDS)
    frows, tf = [], time.time()
    for i, b in enumerate(sweep_boards, start=1):
        x, y, net_ids, mm = load_board(args.data_dir, b["board_id"])
        tb = time.time()
        new = []
        for order_name in ("stored", "shortest"):
            new.append(run_full_board(b, x, y, net_ids, mm, model, device, 0.0, args.via_cost, order_name,
                                      False, "sweep", neigh))
            for lam in lams:
                new.append(run_full_board(b, x, y, net_ids, mm, model, device, lam, args.via_cost, order_name,
                                          True, "sweep", neigh))
        fapp.add(new)
        frows.extend(new)
        print(f"sweep (b) {i}/{len(sweep_boards)} {b['board_id'][:40]:<40} nets {len(x):3d} {time.time() - tb:6.1f}s",
              flush=True)
    fapp.close()
    def full_group(sel):
        group = {"unguided": summarize_full([r for r in sel if r["run"] == "unguided"])}
        for lam in lams:
            group[str(lam)] = summarize_full([r for r in sel if r["run"] == "guided" and r["lam"] == lam])
        return group

    fb = {"seconds_total": time.time() - tf,
          "per_order": {o: full_group([r for r in frows if r["order"] == o]) for o in ("stored", "shortest")},
          "pooled": full_group(frows)}
    per_lambda_b = {k: v for k, v in fb["pooled"].items() if k != "unguided"}
    fb["chosen_lambda"] = choose_lambda(per_lambda_b, "length_ratio_of_sums")
    nonzero = {k: v for k, v in per_lambda_b.items() if float(k) > 0}
    fb["best_nonzero_lambda"] = choose_lambda(nonzero, "length_ratio_of_sums") if nonzero else None
    sweep["full_board"] = fb
    sweep["chosen_lambda_full_board"] = fb["chosen_lambda"]
    # The lambda used on the held out boards: the rule applied to setting (b). When that rule also lands
    # on 0 (no guidance), the best nonzero lambda is used instead so the held out numbers measure the
    # size of the effect rather than repeating the unguided run; the flag records which case applied.
    sweep["rule_chose_zero"] = not fb["chosen_lambda"]
    sweep["chosen_lambda"] = fb["chosen_lambda"] if fb["chosen_lambda"] else fb["best_nonzero_lambda"]
    print_table("lambda sweep, setting (b) pooled over both orders (ratio of sums, total vias)",
                [(k, v) for k, v in fb["pooled"].items()])
    for order_name in ("stored", "shortest"):
        print_table(f"lambda sweep, setting (b), {order_name} order",
                    [(k, v) for k, v in fb["per_order"][order_name].items()])
    print(f"setting (b) rule picks lambda {fb['chosen_lambda']}; held out runs use {sweep['chosen_lambda']}",
          flush=True)

    if not args.no_resolution_check:
        sweep["resolution_check_256"] = resolution_check(sweep_boards, args.data_dir, args.via_cost)
        print(f"unguided setting (a) at 256: {sweep['resolution_check_256']}")
    with open(RESULTS / "route_grid_sweep.json", "w") as f:
        json.dump(sweep, f, indent=1)
    return sweep


def phase_held_out(args, model, device, held, lam, neigh):
    single = CsvAppender(RESULTS / "route_grid_single_net.csv", SINGLE_NET_FIELDS)
    full = CsvAppender(RESULTS / "route_grid_full_board.csv", FULL_BOARD_FIELDS)
    srows, frows, t0 = [], [], time.time()
    for i, b in enumerate(held, start=1):
        x, y, net_ids, mm = load_board(args.data_dir, b["board_id"])
        tb = time.time()
        new = run_single_net(b, x, y, net_ids, mm, model, device, [lam], args.via_cost, "held_out", neigh)
        single.add(new)
        srows.extend(new)
        ta = time.time() - tb
        newf = []
        for order_name in ("stored", "shortest"):
            for guided in (False, True):
                newf.append(run_full_board(b, x, y, net_ids, mm, model, device, lam, args.via_cost, order_name,
                                           guided, "held_out", neigh))
        full.add(newf)
        frows.extend(newf)
        print(f"held out {i}/{len(held)} {b['board_id'][:36]:<36} nets {len(x):3d} test {b['in_test_set']!s:<5} "
              f"(a) {ta:5.1f}s (b) {time.time() - tb - ta:5.1f}s  elapsed {(time.time() - t0) / 60:5.1f} min",
              flush=True)
    single.close()
    full.close()
    return srows, frows


def build_summary(args, sweep, srows, frows, lam, held_requested, held_total, elapsed):
    def single_groups(rows):
        ung = [r for r in rows if r["run"] == "unguided"]
        gd = [r for r in rows if r["run"] == "guided"]
        return {"unguided": summarize_single(ung), "guided": summarize_single(gd, ung),
                "lambda0_check": None, "unguided_failure_diagnosis": diagnose_failures(ung)}

    def full_groups(rows):
        out = {}
        for order_name in ("stored", "shortest"):
            for run in ("unguided", "guided"):
                out[f"{order_name}_{run}"] = summarize_full([r for r in rows if r["order"] == order_name and r["run"] == run])
        return out

    subsets = {"all": lambda r: True, "in_test_set": lambda r: bool(r["in_test_set"]),
               "not_in_test_set": lambda r: not bool(r["in_test_set"])}
    summary = {
        "grid": GRID, "via_cost": args.via_cost, "model": rel_path(args.model), "device": str(args.device_used),
        "chosen_lambda": lam,
        "sweep": {k: sweep.get(k) for k in ("boards", "lambdas", "unguided", "per_lambda", "lambda0_check",
                                            "unguided_failure_diagnosis", "common_completed_nets",
                                            "length_ratio_mean_common", "vias_mean_common",
                                            "chosen_lambda_single_net", "full_board", "chosen_lambda_full_board",
                                            "rule_chose_zero", "chosen_lambda", "resolution_check_256",
                                            "seconds_total")} if sweep else None,
        "held_out": {
            "boards_run": len({r["board_id"] for r in srows}),
            "boards_requested": held_requested,
            "boards_available": held_total,
            "truncated": held_requested < held_total,
            "seconds_total": elapsed,
            "single_net": {name: single_groups([r for r in srows if f(r)]) for name, f in subsets.items()},
            "full_board": {name: full_groups([r for r in frows if f(r)]) for name, f in subsets.items()},
        } if srows else None,
    }
    return summary


# ------------------------------------------------------------------------------------ arms phases

def arm_file(args, kind):
    return RESULTS / f"route_grid_{args.grid}_h{args.halo}_{kind}"


def arm_keys(args, board, setting, order, arm, lam):
    return {"setting": setting, "grid": args.grid, "halo": args.halo, "order": order, "arm": arm, "lam": lam,
            "board_id": board["board_id"], "split": board["_split"], "in_test_set": board.get("in_test_set", False)}


def read_arm_csv(path):
    """Read a per board arms CSV with typed columns; board ids stay strings."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out = {}
            for k, v in r.items():
                kind = ARM_TYPES.get(k, int)
                if kind is str:
                    out[k] = v
                elif v in ("True", "False"):
                    out[k] = v == "True"
                elif v == "":
                    out[k] = None
                else:
                    out[k] = kind(v)
            rows.append(out)
    return rows


def print_arm_table(title, groups):
    print(f"\n{title}")
    print(f"{'arm':<26}{'lam':>5}{'nets':>7}{'done':>7}{'rate':>8}{'boards':>8}{'vias':>7}{'ovl same':>10}"
          f"{'ovl any':>9}{'len/human':>11}")
    for name, g in groups:
        if not g:
            continue
        num = lambda v, spec: format(v, spec) if v is not None else "n/a"
        print(f"{name:<26}{g['lam']:>5g}{g['nets_attempted']:>7}{g['nets_completed']:>7}"
              f"{num(g['completion_rate'], '.4f'):>8}{g['boards_routed']:>4}/{g['n_boards']:<3}{g['vias']:>7}"
              f"{num(g['overlap_same_layer'], '.3f'):>10}{num(g['overlap_either_layer'], '.3f'):>9}"
              f"{num(g['length_ratio_human'], '.3f'):>11}")


def phase_arms_sweep(args, source, boards, neigh, guides):
    """Lambda per guide on the validation boards, full board setting, both orders."""
    lams = [v for v in (float(t) for t in args.lambdas.split(",")) if v > 0]
    app = CsvAppender(arm_file(args, "sweep_boards.csv"), ARM_BOARD_FIELDS)
    zero = {g: {"n_nets_compared": 0, "n_mismatches": 0} for g in guides}
    zero_keys = ("completed", "length_cells", "vias", "copper_crc", "expansions", "failed_connections")
    rows, t0 = [], time.time()
    for i, b in enumerate(boards, start=1):
        x, y, net_ids, mm = load_board(args.data_dir, b["board_id"], args.grid)
        human = human_nets(x, y, net_ids, human_geometry(args.geom_dir, b["board_id"]))
        tb, new = time.time(), []
        for order in args.orders:
            runs = [("none", 0.0)] + [(g, lam) for g in guides for lam in lams]
            if order == args.orders[0]:
                runs += [(g, 0.0) for g in guides]  # lambda 0 must reproduce the unguided run net by net
            base = None
            for guide, lam in runs:
                results = route_board_arm(x, y, source, guide, lam, args.via_cost, "full_board", order,
                                          args.halo, neigh)
                net_rows, brow = arm_rows(arm_keys(args, b, "full_board", order, guide, lam), results, y,
                                          net_ids, human, mm)
                if guide == "none":
                    base = net_rows
                elif lam == 0.0:
                    zero[guide]["n_nets_compared"] += len(net_rows)
                    zero[guide]["n_mismatches"] += sum(any(u[k] != g[k] for k in zero_keys)
                                                       for u, g in zip(base, net_rows))
                    continue
                new.append(brow)
        app.add(new)
        rows.extend(new)
        print(f"arms sweep {i}/{len(boards)} {b['board_id'][:40]:<40} nets {len(x):3d} {time.time() - tb:6.1f}s  "
              f"elapsed {(time.time() - t0) / 60:5.1f} min", flush=True)
    app.close()

    def table(sel):
        return {**{o: summarize_arm([r for r in sel if r["order"] == o]) for o in args.orders},
                "pooled": summarize_arm(sel)}

    sweep = {
        "grid": args.grid, "model_grid": args.model_grid, "halo": args.halo, "via_cost": args.via_cost,
        "model": rel_path(args.model), "heuristic_tau": source.tau, "device": str(args.device_used),
        "boards": [b["board_id"] for b in boards], "lambdas": lams, "orders": list(args.orders),
        "rule": LAMBDA_RULE,
        "none": table([r for r in rows if r["arm"] == "none"]),
        "per_guide": {g: {str(lam): table([r for r in rows if r["arm"] == g and r["lam"] == lam]) for lam in lams}
                      for g in guides},
        "lambda0_check": {g: dict(z, identical=z["n_nets_compared"] > 0 and z["n_mismatches"] == 0)
                          for g, z in zero.items()},
        "seconds_total": time.time() - t0,
    }
    sweep["chosen_lambda"] = {g: choose_lambda({k: v["pooled"] for k, v in sweep["per_guide"][g].items()}, "vias")
                              for g in guides}
    print_arm_table(f"arms sweep, grid {args.grid}, halo {args.halo}, both orders pooled, validation boards",
                    [("none", sweep["none"]["pooled"])]
                    + [(f"{g} lambda {lam:g}", sweep["per_guide"][g][str(lam)]["pooled"]) for g in guides for lam in lams])
    print(f"lambda 0 check: {sweep['lambda0_check']}")
    print(f"chosen lambda per guide: {sweep['chosen_lambda']}", flush=True)
    with open(arm_file(args, "sweep.json"), "w") as f:
        json.dump(sweep, f, indent=1)
    return sweep


def phase_arms_held_out(args, source, held, chosen, neigh, guides, second):
    """Every arm on the held out boards: full board in each order, and single net when asked for."""
    arms = [("none", 0.0, False)] + [(g, chosen[g], False) for g in guides]
    if second:
        arms.append((SECOND_ARM, chosen["unet"], True))  # the second model runs on the test boards only
    single = args.single_net == "yes" or (args.single_net == "auto" and args.halo == 0)
    settings = [("full_board", o) for o in args.orders] + ([("single_net", "na")] if single else [])
    bapp = CsvAppender(arm_file(args, "boards.csv"), ARM_BOARD_FIELDS)
    napp = CsvAppender(arm_file(args, "nets.csv"), ARM_NET_FIELDS)
    rows, t0 = [], time.time()
    for i, b in enumerate(held, start=1):
        x, y, net_ids, mm = load_board(args.data_dir, b["board_id"], args.grid)
        human = human_nets(x, y, net_ids, human_geometry(args.geom_dir, b["board_id"]))
        tb, new = time.time(), []
        for setting, order in settings:
            for arm, lam, test_only in arms:
                if test_only and not b.get("in_test_set"):
                    continue
                results = route_board_arm(x, y, source, arm, lam, args.via_cost, setting, order, args.halo, neigh)
                net_rows, brow = arm_rows(arm_keys(args, b, setting, order, arm, lam), results, y, net_ids,
                                          human, mm)
                napp.add(net_rows)
                new.append(brow)
        bapp.add(new)
        rows.extend(new)
        print(f"arms held out {i}/{len(held)} {b['board_id'][:36]:<36} nets {len(x):3d} test "
              f"{b.get('in_test_set', False)!s:<5} {time.time() - tb:6.1f}s  elapsed {(time.time() - t0) / 60:5.1f} min",
              flush=True)
    bapp.close()
    napp.close()
    return rows


def phase_arms_alone(args, source, held, neigh):
    """Every held out net alone on the empty board, unguided: the most this grid and halo can complete."""
    bapp = CsvAppender(arm_file(args, "alone_boards.csv"), ARM_BOARD_FIELDS)
    napp = CsvAppender(arm_file(args, "alone_nets.csv"), ARM_NET_FIELDS)
    rows, t0 = [], time.time()
    for i, b in enumerate(held, start=1):
        x, y, net_ids, mm = load_board(args.data_dir, b["board_id"], args.grid)
        human = human_nets(x, y, net_ids, human_geometry(args.geom_dir, b["board_id"]))
        results = route_board_arm(x, y, source, "none", 0.0, args.via_cost, "empty_board", "na", args.halo, neigh)
        net_rows, brow = arm_rows(arm_keys(args, b, "empty_board", "na", "none", 0.0), results, y, net_ids, human, mm)
        napp.add(net_rows)
        bapp.add([brow])
        rows.append(brow)
        if i % 20 == 0 or i == len(held):
            print(f"arms alone {i}/{len(held)}  elapsed {(time.time() - t0) / 60:5.1f} min", flush=True)
    bapp.close()
    napp.close()
    print_arm_table(f"held out, each net alone on the empty board, grid {args.grid}, halo {args.halo}",
                    [("none", summarize_arm(rows))])
    return rows


def arms_held_out_summary(rows, drop=()):
    """Tables per halo, setting, order and board subset, with the paired comparisons, from board rows.

    drop lists boards that repeat another board (see duplicate_boards). The tables and the paired blocks
    keep every board; the _distinct blocks hold the same paired comparisons without the dropped boards.
    """
    subsets = {"test": lambda r: bool(r["in_test_set"]), "other": lambda r: not r["in_test_set"],
               "all": lambda r: True}
    rank = {a: i for i, a in enumerate(GUIDES + (SECOND_ARM,))}
    drop = frozenset(drop)
    out = {}
    for halo in sorted({r["halo"] for r in rows}):
        block = {"full_board": {}, "paired_full_board": {}, "paired_full_board_distinct": {}, "single_net": {},
                 "paired_single_net": {}, "paired_single_net_distinct": {}, "empty_board": {}}
        for setting, table_key, pair_key in (("full_board", "full_board", "paired_full_board"),
                                             ("single_net", "single_net", "paired_single_net"),
                                             ("empty_board", "empty_board", None)):
            srows = [r for r in rows if r["halo"] == halo and r["setting"] == setting]
            for order in sorted({r["order"] for r in srows}, key=lambda o: (ORDERS + ("na",)).index(o)):
                tables, paired, distinct = {}, {}, {}
                for name, keep in subsets.items():
                    sel = [r for r in srows if r["order"] == order and keep(r)]
                    by_arm = {}
                    for r in sel:
                        by_arm.setdefault(r["arm"], []).append(r)
                    n_ref = len(by_arm.get("none", []))
                    # an arm that ran on part of the subset only (the second model) is left out of it
                    arms = sorted((a for a, v in by_arm.items() if len(v) == n_ref), key=lambda a: rank.get(a, 99))
                    tables[name] = {a: summarize_arm(by_arm[a]) for a in arms}
                    pairs = [(a, "none") for a in arms if a != "none"]
                    pairs += [("unet", "heuristic"), ("oracle", "unet"), (SECOND_ARM, "unet")]
                    pairs = [(a, b) for a, b in pairs if a in arms and b in arms]
                    paired[name] = {f"{a}_vs_{b}": paired_comparison(by_arm[a], by_arm[b]) for a, b in pairs}
                    distinct[name] = {f"{a}_vs_{b}": paired_comparison(by_arm[a], by_arm[b], drop) for a, b in pairs}
                if setting == "full_board":
                    block[table_key][order], block[pair_key][order] = tables, paired
                    block[pair_key + "_distinct"][order] = distinct
                elif pair_key:
                    block[table_key], block[pair_key], block[pair_key + "_distinct"] = tables, paired, distinct
                else:
                    block[table_key] = tables
        out[f"halo_{halo}"] = block
    return out


def arms_summary(args):
    """Write the tracked per board CSV and the summary JSON for one grid from the per halo result files.

    The held out tables are computed from the tracked CSV itself, so they can be rebuilt without the
    boards. The sweep tables come from the local sweep files, and the list of boards with byte identical
    rasters from the rasters; both stay as they are in the tracked summary when those files are not there.
    """
    tracked = DOC_RESULTS / f"route_grid_{args.grid}_boards.csv"
    summary_path = DOC_RESULTS / f"route_grid_{args.grid}_summary.json"
    rank = {a: i for i, a in enumerate(GUIDES + (SECOND_ARM,))}
    files = [f for f in sorted(RESULTS.glob(f"route_grid_{args.grid}_h*_boards.csv")) if "sweep" not in f.name]
    if files:
        rows = [r for f in files for r in read_arm_csv(f)]
        rows.sort(key=lambda r: (r["halo"], r["setting"], r["order"], rank.get(r["arm"], 99), r["board_id"]))
        write_csv(tracked, rows, TRACKED_BOARD_FIELDS)
    if not tracked.exists():
        raise SystemExit(f"no arms results for grid {args.grid}: run --phase arms-held-out first")
    rows = read_arm_csv(tracked)
    previous = {}
    if summary_path.exists():
        with open(summary_path) as f:
            previous = json.load(f)
    sweeps = dict(previous.get("sweep") or {})
    for halo in sorted({r["halo"] for r in rows}):
        path = RESULTS / f"route_grid_{args.grid}_h{halo}_sweep.json"
        if path.exists():
            with open(path) as f:
                sw = json.load(f)
            sweeps[f"halo_{halo}"] = {k: v for k, v in sw.items() if k not in ("seconds_total", "device")}
    first = next(iter(sweeps.values()), {})
    board_ids = sorted({r["board_id"] for r in rows})
    groups = duplicate_boards(args.data_dir, board_ids)
    if groups is None:
        print("rasters not found: the duplicate board list is taken from the summary that is already there")
        groups = [[m["board_id"] for m in g] for g in (previous.get("duplicate_boards") or {}).get("groups", [])]
    known = set(board_ids)
    groups = [g for g in ([b for b in g if b in known] for g in groups) if len(g) > 1]
    drop = sorted(b for g in groups for b in g[1:])
    in_test = {r["board_id"]: bool(r["in_test_set"]) for r in rows}
    summary = {
        "grid": args.grid,
        "model_grid": first.get("model_grid", args.model_grid),
        "via_cost": first.get("via_cost", args.via_cost),
        "model": first.get("model", rel_path(args.model)),
        "second_model": ({"arm": SECOND_ARM, "model": rel_path(args.second_model), "boards": "test boards only",
                          "lambda": "the lambda chosen for unet"}
                         if any(r["arm"] == SECOND_ARM for r in rows) else None),
        "heuristic_tau": first.get("heuristic_tau"),
        "lambda_rule": LAMBDA_RULE,
        "boards_file": rel_path(tracked),
        "n_boards": {"test": len({r["board_id"] for r in rows if r["in_test_set"]}),
                     "other": len({r["board_id"] for r in rows if not r["in_test_set"]})},
        "mm_per_cell_median": median({r["board_id"]: r["mm_per_cell"] for r in rows}.values()),
        "chosen_lambda": {k: v.get("chosen_lambda") for k, v in sweeps.items()},
        "duplicate_boards": {
            "rule": "boards whose stored rasters are byte identical in x and y; the first id of a group is "
                    "kept and the others are left out of the paired comparisons in the _distinct blocks",
            "groups": [[{"board_id": b, "in_test_set": in_test[b]} for b in g] for g in groups],
            "dropped": drop,
            "n_distinct": {"test": sum(in_test[b] for b in board_ids if b not in drop),
                           "other": sum(not in_test[b] for b in board_ids if b not in drop),
                           "all": len(board_ids) - len(drop)},
        },
        "held_out": arms_held_out_summary(rows, drop),
        "sweep": sweeps,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")
    for halo_key, block in summary["held_out"].items():
        for order, tables in block["full_board"].items():
            for name, table in tables.items():
                print_arm_table(f"{halo_key}, full board, {order} order, {name} boards", list(table.items()))
                for pair, c in block["paired_full_board"][order][name].items():
                    print(f"  {pair:<28} better {c['better']:3d} worse {c['worse']:3d} same {c['same']:3d} "
                          f"p {c['sign_test_p']:.3f} nets {c['net_delta']:+d}")
                    u = block["paired_full_board_distinct"][order][name][pair]
                    if drop and u and u["n_boards"] != c["n_boards"]:
                        print(f"  {'  on ' + str(u['n_boards']) + ' distinct boards':<28} better {u['better']:3d} "
                              f"worse {u['worse']:3d} same {u['same']:3d} p {u['sign_test_p']:.3f} "
                              f"nets {u['net_delta']:+d}")
        for name, table in block["single_net"].items():
            print_arm_table(f"{halo_key}, single net, {name} boards", list(table.items()))
        for name, table in block["empty_board"].items():
            print_arm_table(f"{halo_key}, each net alone on the empty board, {name} boards", list(table.items()))
    if args.figure:
        overlap_figure(summary, Path(args.figure_path))
    print(f"\n{'wrote' if files else 'read'} {rel_path(tracked)}, wrote {rel_path(summary_path)}")
    return summary


def overlap_figure(summary, path, halo_key="halo_0"):
    """Bars of the same layer overlap share per arm on the test boards, single net and full board."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    block = summary["held_out"].get(halo_key)
    if not block:
        return
    panels = []
    if block["single_net"].get("test"):
        panels.append(("Single net, human copper of other nets fixed", block["single_net"]["test"]))
    if block["full_board"].get("stored", {}).get("test"):
        panels.append(("Full board, stored order", block["full_board"]["stored"]["test"]))
    if not panels:
        return
    labels = {"none": "no guide", "heuristic": "distance\nheuristic", "unet": "UNet\nowner split",
              SECOND_ARM: "UNet\nrandom split", "oracle": "oracle\n(human copper)"}
    colors = {"none": "#8c8c8c", "heuristic": "#c9a227", "unet": "#1f6fb2", SECOND_ARM: "#7fb2dc", "oracle": "#2a7f3f"}
    order = ["none", "heuristic", "unet", SECOND_ARM, "oracle"]
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 3.7), sharey=True, squeeze=False)
    for ax, (title, table) in zip(axes[0], panels):
        arms = [a for a in order if a in table]
        values = [100.0 * table[a]["overlap_same_layer"] for a in arms]
        bars = ax.bar(range(len(arms)), values, color=[colors[a] for a in arms], width=0.65)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([labels[a] for a in arms], fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 100)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Routed cells on the same net's\nhuman copper, same layer (percent)", fontsize=9)
    halo = int(halo_key.split("_")[1])
    fig.suptitle(f"Overlap with the human route, {summary['n_boards']['test']} test boards, "
                 f"{summary['grid']} px grid, {'no halo' if not halo else f'halo {halo}'}", fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"wrote {rel_path(path)}")


def main_arms(args):
    """The arms phases: sweep, held out run and summary at the chosen grid and halo."""
    if args.phase == "arms-summary":
        arms_summary(args)
        return
    guides = [g for g in args.guide if g != "none"]
    device = tu.pick_device(args.device)
    args.device_used = device
    models = {}
    if "unet" in guides:
        models["unet"] = tu.load_checkpoint(args.model, device).eval()
    if args.phase == "arms-alone":
        guides = []
    second = bool(args.second_model) and "unet" in guides and args.phase in ("arms-held-out", "arms")
    if second:
        models[SECOND_ARM] = tu.load_checkpoint(args.second_model, device).eval()
    tau = args.heuristic_tau if args.heuristic_tau is not None else heuristic_tau()
    source = GuideSource(args.grid, args.model_grid, models, device, tau)
    sweep_boards, held = pick_boards(args.manifest, args.limit_boards, args.sweep_boards, args.max_held_out_boards)
    neigh = neighbour_table(args.grid, args.grid)
    sweep = None
    if args.phase in ("arms-sweep", "arms"):
        sweep = phase_arms_sweep(args, source, sweep_boards, neigh, guides)
    if args.phase in ("arms-held-out", "arms"):
        if args.lam is not None:
            chosen = {g: args.lam for g in guides}
        else:
            if sweep is None and arm_file(args, "sweep.json").exists():
                with open(arm_file(args, "sweep.json")) as f:
                    sweep = json.load(f)
            chosen = (sweep or {}).get("chosen_lambda", {})
            missing = [g for g in guides if chosen.get(g) is None]
            if missing:
                raise SystemExit(f"no lambda for {missing}: run --phase arms-sweep at this grid and halo or pass --lam")
        print(f"held out arms at grid {args.grid}, halo {args.halo}: lambda per guide {chosen}", flush=True)
        rows = phase_arms_held_out(args, source, held, chosen, neigh, guides, second)
        for order in args.orders:
            sel = [r for r in rows if r["setting"] == "full_board" and r["order"] == order]
            print_arm_table(f"held out, all boards each arm ran on, full board, {order} order",
                            [(a, summarize_arm([r for r in sel if r["arm"] == a]))
                             for a in dict.fromkeys(r["arm"] for r in sel)])
    if args.phase in ("arms-alone", "arms"):
        phase_arms_alone(args, source, held, neigh)


def main():
    global RESULTS, DOC_RESULTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", default="all",
                    choices=("sweep", "held-out", "all", "arms-sweep", "arms-held-out", "arms-alone", "arms",
                             "arms-summary"))
    ap.add_argument("--grid", type=int, choices=(128, 256), default=GRID, help="router grid in cells per side")
    ap.add_argument("--model-grid", type=int, default=MODEL_GRID,
                    help="grid the guide is computed at; inputs are pooled to it and probabilities repeated back")
    ap.add_argument("--halo", type=int, default=0, help="cells by which other nets' pads and copper are grown")
    ap.add_argument("--guide", default=None,
                    help="comma separated cost map sources out of none, heuristic, unet, oracle; the arms phases "
                         "default to all four, the other phases use unet")
    ap.add_argument("--orders", default=",".join(ORDERS), help="routing orders of the arms phases")
    ap.add_argument("--second-model", default=str(SECOND_MODEL),
                    help="a second UNet routed as one more arm on the test boards; empty to skip")
    ap.add_argument("--heuristic-tau", type=float, default=None,
                    help="tau of the heuristic guide; default from docs/results/baselines_owner_128.json")
    ap.add_argument("--single-net", choices=("auto", "yes", "no"), default="auto",
                    help="arms-held-out: also run the single net setting; auto runs it at halo 0 only")
    ap.add_argument("--geom-dir", default=str(GEOM_DIR), help="extracted board geometry, for human length and vias")
    ap.add_argument("--results-dir", default=str(RESULTS))
    ap.add_argument("--doc-results-dir", default=str(DOC_RESULTS))
    ap.add_argument("--figure", action="store_true", help="arms-summary: also draw docs/figures/route_overlap.png")
    ap.add_argument("--figure-path", default=str(ROOT / "docs/figures/route_overlap.png"),
                    help="arms-summary: where --figure writes the overlap figure")
    ap.add_argument("--lambdas", default=",".join(f"{v:g}" for v in LAMBDAS))
    ap.add_argument("--lam", type=float, default=None, help="lambda for the held out run; default from the sweep")
    ap.add_argument("--via-cost", type=float, default=10.0)
    ap.add_argument("--sweep-boards", type=int, default=30)
    ap.add_argument("--max-held-out-boards", type=int, default=0, help="0 runs every held out board")
    ap.add_argument("--limit-boards", type=int, default=0, help="cap both board lists, for quick runs")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-dir", default=str(tu.DEFAULT_DATA))
    ap.add_argument("--manifest", default=str(tu.DEFAULT_MANIFEST))
    ap.add_argument("--summarize-only", action="store_true", help="rebuild the summary from the CSV files")
    ap.add_argument("--no-resolution-check", action="store_true",
                    help="skip the unguided 256 px rerun of setting (a) on the sweep boards")
    args = ap.parse_args()

    RESULTS, DOC_RESULTS = Path(args.results_dir), Path(args.doc_results_dir)
    RESULTS.mkdir(parents=True, exist_ok=True)
    DOC_RESULTS.mkdir(parents=True, exist_ok=True)
    args.orders = [o for o in args.orders.split(",") if o]
    if args.phase.startswith("arms"):
        if args.summarize_only:
            raise SystemExit("--summarize-only belongs to the 128 px phases; use --phase arms-summary")
        args.guide = [g for g in (args.guide or ",".join(GUIDES)).split(",") if g]
        unknown = [g for g in args.guide if g not in GUIDES] + [o for o in args.orders if o not in ORDERS]
        if unknown:
            raise SystemExit(f"unknown guide or order: {unknown}")
        main_arms(args)
        return
    if args.grid != GRID or args.halo or args.model_grid != MODEL_GRID or args.guide not in (None, "unet"):
        raise SystemExit("--grid, --model-grid, --halo and --guide belong to the arms phases; the phases sweep, "
                         "held-out and all are the 128 px run with the unguided and the unet arm")
    device = tu.pick_device(args.device)
    args.device_used = device
    sweep_boards, held = pick_boards(args.manifest, args.limit_boards, args.sweep_boards, args.max_held_out_boards)
    held_total = len(pick_boards(args.manifest, 0, args.sweep_boards, 0)[1])

    sweep_path = RESULTS / "route_grid_sweep.json"
    sweep = None
    if sweep_path.exists():
        with open(sweep_path) as f:
            sweep = json.load(f)
    if args.summarize_only:
        srows = read_csv(RESULTS / "route_grid_single_net.csv")
        frows = read_csv(RESULTS / "route_grid_full_board.csv")
        lam = args.lam if args.lam is not None else (sweep["chosen_lambda"] if sweep else None)
        summary = build_summary(args, sweep, srows, frows, lam, len({r["board_id"] for r in srows}), held_total, None)
    else:
        model = tu.load_checkpoint(args.model, device)
        model.eval()
        neigh = neighbour_table(GRID, GRID)
        t0 = time.time()
        if args.phase in ("sweep", "all"):
            sweep = phase_sweep(args, model, device, sweep_boards, neigh)
        srows, frows, elapsed = [], [], None
        lam = args.lam if args.lam is not None else (sweep["chosen_lambda"] if sweep else None)
        if args.phase in ("held-out", "all"):
            if lam is None:
                raise SystemExit("no lambda: run the sweep first or pass --lam")
            th = time.time()
            srows, frows = phase_held_out(args, model, device, held, lam, neigh)
            elapsed = time.time() - th
        summary = build_summary(args, sweep, srows, frows, lam, len(held), held_total, elapsed)
        summary["seconds_total_this_run"] = time.time() - t0

    with open(RESULTS / "route_grid_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    shutil.copy(RESULTS / "route_grid_summary.json", DOC_RESULTS / "route_grid_summary.json")

    if summary.get("held_out"):
        for name in ("all", "in_test_set", "not_in_test_set"):
            s = summary["held_out"]["single_net"][name]
            print_table(f"held out {name}: setting (a) single net, lambda {lam}",
                        [("unguided", s["unguided"]), ("guided", s["guided"])])
            fb = summary["held_out"]["full_board"][name]
            print_table(f"held out {name}: setting (b) full board (ratio is of sums, vias are totals)",
                        [(k, v) for k, v in fb.items()])
            print(f"  (a) unguided failure diagnosis: "
                  f"{ {k: v['count'] for k, v in s['unguided_failure_diagnosis']['classes'].items()} }")
    print(f"\nwrote {RESULTS / 'route_grid_summary.json'} and {DOC_RESULTS / 'route_grid_summary.json'}")


if __name__ == "__main__":
    main()
