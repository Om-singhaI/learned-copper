"""Synthetic 16 by 16 checks for scripts/route_grid.py.

    .venv/bin/python -m pytest tests/test_route_grid.py -q
"""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import route_grid as rg

S = 16
SQ2 = math.sqrt(2.0)


def board(pads_f=(), pads_b=(), other_f=(), other_b=(), context=()):
    """A 16 by 16 input with a full outline and single cell pads at the given (r, c) positions."""
    x = np.zeros((6, S, S), np.uint8)
    x[0] = 1
    for ch, cells in ((1, pads_f), (2, pads_b), (3, other_f), (4, other_b), (5, context)):
        for r, c in cells:
            x[ch, r, c] = 1
    return x


def route(x, p=None, lam=0.0, via=10.0, own=None):
    obs = rg.base_obstacles(x, x[5], own)
    return rg.route_net(x, obs, p, lam, via)


def test_straight_path():
    res = route(board(pads_f=[(8, 2), (8, 13)]))
    assert res["completed"] and res["n_terminals"] == 2
    assert abs(res["length_cells"] - 11) < 1e-9
    assert res["vias"] == 0
    assert res["copper"][0, 8, 3:13].all() and res["copper"].sum() == 10  # pads are not copper


def test_diagonal_path():
    res = route(board(pads_f=[(2, 2), (10, 10)]))
    assert res["completed"]
    assert abs(res["length_cells"] - 8 * SQ2) < 1e-9


def test_wall_with_gap_known_optimum():
    # a wall on both layers down column 8 with one gap at row 14; the gap must be entered and left
    # straight because the diagonal squeeze rule forbids cutting past the wall cells
    wall = [(r, 8) for r in range(S) if r != 14]
    x = board(pads_f=[(2, 2), (2, 13)], other_f=wall, other_b=[(r, c) for r in range(S) for c in range(S)])
    res = route(x)
    assert res["completed"] and res["vias"] == 0
    expected = (5 * SQ2 + 7) + 2 + (4 * SQ2 + 8)
    assert abs(res["length_cells"] - expected) < 1e-9
    assert res["copper"][0, 14, 8]


def test_needs_a_via():
    # pads on different layers: one via, eleven steps
    res = route(board(pads_f=[(2, 2)], pads_b=[(2, 13)]))
    assert res["completed"]
    assert res["vias"] == 1
    assert abs(res["length_cells"] - 11) < 1e-9
    # eleven moves and one via touch twelve layer cells, one of which is the back pad
    assert res["copper"].sum() == 11


def test_front_wall_needs_two_vias():
    # both pads on the front with a full front wall between them: under the wall and back up
    wall = [(r, 8) for r in range(S)]
    x = board(pads_f=[(2, 2), (2, 13)], other_f=wall)
    res = route(x)
    assert res["completed"]
    assert res["vias"] == 2
    assert abs(res["length_cells"] - 11) < 1e-9
    assert res["copper"][1, 2, 8]


def test_diagonal_squeeze_is_refused():
    # pads at (7,7) and (8,8); the two cells between them are blocked and the back layer is full
    x = board(pads_f=[(7, 7), (8, 8)], other_f=[(7, 8), (8, 7)],
              other_b=[(r, c) for r in range(S) for c in range(S)])
    res = route(x)
    assert res["completed"]
    assert abs(res["length_cells"] - 6) < 1e-9


def test_multi_terminal_tree():
    res = route(board(pads_f=[(8, 2), (8, 8), (8, 14)]))
    assert res["completed"] and res["n_terminals"] == 3
    assert abs(res["length_cells"] - 12) < 1e-9


def test_enclosed_pad_fails_without_crash():
    ring = [(r, c) for r in range(11, 16) for c in range(11, 16) if (r, c) != (13, 13)]
    x = board(pads_f=[(2, 2), (13, 13)], other_f=ring, other_b=ring)
    res = route(x)
    assert not res["completed"]
    assert res["failed_connections"] == 1
    assert res["length_cells"] == 0


def test_lambda_zero_matches_unguided():
    rng = np.random.default_rng(3)
    for trial in range(5):
        x = board(pads_f=[(1, 1), (14, 14)], pads_b=[(14, 1)])
        obs_f = [(int(r), int(c)) for r, c in rng.integers(2, 13, size=(30, 2))]
        obs_b = [(int(r), int(c)) for r, c in rng.integers(2, 13, size=(30, 2))]
        for r, c in obs_f:
            x[3, r, c] = 1
        for r, c in obs_b:
            x[4, r, c] = 1
        p = rng.random((2, S, S))
        a, b = route(x), route(x, p=p, lam=0.0)
        assert a["completed"] == b["completed"]
        assert abs(a["length_cells"] - b["length_cells"]) < 1e-9
        assert a["vias"] == b["vias"] and a["expansions"] == b["expansions"]
        assert np.array_equal(a["copper"], b["copper"])


def test_guidance_steers_the_path():
    x = board(pads_f=[(8, 1), (8, 14)])
    p = np.full((2, S, S), 0.01)
    p[0, 3, :] = 0.99
    unguided, guided = route(x), route(x, p=p, lam=16.0)
    assert abs(unguided["length_cells"] - 13) < 1e-9
    assert guided["completed"]
    assert guided["copper"][0, 3].sum() >= 4
    assert guided["length_cells"] > unguided["length_cells"]


def test_guided_via_cost_uses_prediction():
    x = board(pads_f=[(2, 2)], pads_b=[(2, 13)])
    p = np.full((2, S, S), 0.0)
    p[:, 2, 5] = 1.0  # a cheap via only at (2, 5); everywhere else a via costs 90 and a step 9
    res = route(x, p=p, lam=8.0)
    assert res["completed"] and res["vias"] == 1
    assert res["copper"][0, 2, 5] and res["copper"][1, 2, 5]
    assert (res["copper"][0] & res["copper"][1]).sum() == 1  # the via occupies its cell on both layers


def test_own_copper_blocks_per_layer():
    own = np.zeros((2, S, S), bool)
    own[0, :, 8] = True  # an earlier net runs down column 8 on the front only
    x = board(pads_f=[(2, 2), (2, 13)])
    res = route(x, own=own)
    assert res["completed"] and res["vias"] == 2
    own[1, :, 8] = True  # on both layers the net cannot cross
    res = route(x, own=own)
    assert not res["completed"] and res["failed_connections"] == 1


def test_human_reference_counts():
    x = board(pads_f=[(8, 2), (8, 13)])
    y = np.zeros((2, S, S), np.uint8)
    y[0, 8, 2:14] = 1
    y[:, 8, 6] = 1  # one via cell
    obs = rg.base_obstacles(x, x[5])
    h = rg.human_reference(y, x, obs)
    assert h["human_length_cells"] == 13 and h["human_via_cells"] == 1 and h["human_via_blobs"] == 1
    assert h["human_connected"] and h["human_free_components"] == 1
    x[5, 8, 9] = 1  # other copper on the human path cuts it
    obs = rg.base_obstacles(x, x[5])
    h = rg.human_reference(y, x, obs)
    assert h["human_components"] == 1 and h["human_free_components"] == 2


def test_hpwl():
    assert rg.hpwl(board(pads_f=[(2, 3)], pads_b=[(7, 10)])) == 12


def test_heuristic_is_admissible_and_consistent():
    # h never exceeds the octile distance to the nearest goal cell, and neighbours differ by at most
    # the move length, so A star with a closed set stays exact
    H = W = 12
    bboxes = [(2, 3, 8, 9), (9, 9, 1, 1)]
    h = np.array(rg.heuristic_grid(bboxes, H, W)).reshape(H, W)
    goals = [(r, c) for r0, r1, c0, c1 in bboxes for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)]
    for r in range(H):
        for c in range(W):
            true = min(max(abs(r - gr), abs(c - gc)) + (SQ2 - 1) * min(abs(r - gr), abs(c - gc))
                       for gr, gc in goals)
            assert h[r, c] <= true + 1e-9
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W:
                    assert abs(h[r, c] - h[rr, cc]) <= (SQ2 if dr and dc else 1.0) + 1e-9


def test_choose_lambda_rule():
    per = {"0.0": {"completion_rate": 0.5, "length_ratio_mean": 0.7},
           "2.0": {"completion_rate": 0.6, "length_ratio_mean": 0.9},
           "4.0": {"completion_rate": 0.6, "length_ratio_mean": 0.8},
           "8.0": {"completion_rate": 0.6, "length_ratio_mean": None}}
    assert rg.choose_lambda(per) == 4.0
    assert rg.choose_lambda({k: v for k, v in per.items() if k != "4.0"}) == 2.0


def test_lambda0_check_detects_a_difference():
    base = {"board_id": "b", "idx": 0, "completed": True, "length_cells": 3.0, "vias": 0,
            "copper_crc": 1, "expansions": 5, "failed_connections": 0, "lam": 0.0}
    rows = [dict(base, run="unguided"), dict(base, run="guided")]
    assert rg.lambda0_check(rows)["identical"]
    rows[1]["copper_crc"] = 2
    out = rg.lambda0_check(rows)
    assert out["n_mismatches"] == 1 and out["mismatch_examples"][0]["fields"] == ["copper_crc"]


def test_terminal_labels_join_layers_at_the_same_cell():
    pads = np.zeros((2, S, S), bool)
    pads[0, 4, 4] = pads[1, 4, 4] = True  # a through hole pad
    pads[0, 4, 5] = True  # touching it on the front
    pads[1, 4, 6] = True  # diagonal to nothing it touches on the back
    _, n, cells, _bboxes = rg.label_terminals(pads)
    assert n == 2
    assert sorted(len(v) for v in cells.values()) == [1, 3]


# ------------------------------------------------------------------ halo, guides, overlap, pairing

class PadEcho(torch.nn.Module):
    """Stands in for the UNet: high logits exactly on this net's own pads; remembers its input shape."""

    def forward(self, x):
        self.seen = tuple(x.shape)
        return 20.0 * x[:, 1:3] - 10.0


def small_boards(n=4, G=32, seed=5):
    """n nets on one G by G board: three single cell pads each, consistent other pad channels, random y."""
    rng = np.random.default_rng(seed)
    cells = rng.permutation(G * G)[: 3 * n].reshape(n, 3)
    own = np.zeros((n, 2, G, G), np.uint8)
    for i in range(n):
        for j, cell in enumerate(cells[i]):
            own[i, j % 2, cell // G, cell % G] = 1
    x = np.zeros((n, 6, G, G), np.uint8)
    x[:, 0] = 1
    x[:, 1:3] = own
    x[:, 3:5] = own.sum(axis=0)[None] - own
    y = (rng.random((n, 2, G, G)) < 0.05).astype(np.uint8)
    return x, y


def test_halo_grows_other_pads_and_copper_but_not_the_outline():
    x = board(pads_f=[(8, 2), (8, 13)], other_f=[(4, 8)], context=[(12, 8)])
    x[0, 0, :] = 0  # the top row is outside the outline
    own = np.zeros((2, S, S), bool)
    own[1, 10, 3] = True  # copper of an earlier net on the back
    plain = rg.base_obstacles(x, x[5], own)
    grown = rg.base_obstacles(x, x[5], own, halo=1)
    assert np.array_equal(plain, rg.base_obstacles(x, x[5], own, halo=0))
    assert plain.sum() == 2 * S + 1 + 2 + 1
    assert grown[0, 3:6, 7:10].all() and not grown[1, 3:6, 7:10].any()  # a front pad grows on the front
    assert grown[:, 11:14, 7:10].all()  # context copper has no layer and grows on both
    assert grown[1, 9:12, 2:5].all() and not grown[0, 9:12, 2:5].any()  # earlier copper, its own layer
    assert grown[:, 0].all() and not grown[:, 1].any()  # the outline does not grow
    assert grown.sum() == 2 * S + 9 + 18 + 9
    assert rg.base_obstacles(x, x[5], own, halo=2)[0, 2:7, 6:11].all()


def test_halo_keeps_own_pads_as_terminals():
    # a neighbour pad right above the left pad: its halo covers that pad and the cells left and right of it
    full = [(r, c) for r in range(S) for c in range(S)]
    x = board(pads_f=[(8, 2), (8, 13)], other_f=[(7, 2)], other_b=full)
    obs = rg.base_obstacles(x, x[5], halo=1)
    assert obs[0, 8, 2] and obs[0, 8, 1] and obs[0, 8, 3]
    res = rg.route_net(x, obs, None, 0.0, 10.0)
    assert res["completed"]
    assert not (res["copper"] & obs).any()  # copper never enters a halo cell
    # one step down out of the pad, ten along row 9, one diagonal up into the right pad
    assert abs(res["length_cells"] - (11 + SQ2)) < 1e-9
    assert abs(route(x)["length_cells"] - 11) < 1e-9


def test_halo_closes_a_one_cell_gap():
    wall = [(r, 8) for r in range(S) if r != 14]
    full = [(r, c) for r in range(S) for c in range(S)]
    x = board(pads_f=[(2, 2), (2, 13)], other_f=wall, other_b=full)
    assert rg.route_net(x, rg.base_obstacles(x, x[5]), None, 0.0, 10.0)["completed"]
    res = rg.route_net(x, rg.base_obstacles(x, x[5], halo=1), None, 0.0, 10.0)
    assert not res["completed"] and res["failed_connections"] == 1


def test_upsample_nearest_shape_and_alignment():
    p = np.arange(2 * 4 * 4, dtype=np.float32).reshape(2, 4, 4)
    up = rg.upsample_nearest(p, 2)
    assert up.shape == (2, 8, 8)
    for r in range(4):
        for c in range(4):
            assert (up[:, 2 * r:2 * r + 2, 2 * c:2 * c + 2] == p[:, r, c][:, None, None]).all()
    q = (np.arange(3 * 2 * 4 * 4).reshape(3, 2, 4, 4) % 251).astype(np.uint8)
    assert np.array_equal(rg.tu.downsample(rg.upsample_nearest(q, 2), 2), q)  # the training pooling undoes it
    assert rg.upsample_nearest(p, 1) is p


def test_unet_guide_pools_the_input_and_upsamples_the_output():
    G = 32
    x = np.zeros((1, 6, G, G), np.uint8)
    x[0, 0] = 1
    x[0, 1, 5, 9] = 1  # front pad: fine cell (5, 9), coarse cell (2, 4), fine block rows 4 to 5, columns 8 to 9
    x[0, 2, 30, 31] = 1  # back pad: coarse cell (15, 15), the last fine block
    model = PadEcho()
    src = rg.GuideSource(G, model_grid=16, models={"unet": model}, device=torch.device("cpu"))
    p = src.probabilities("unet", x)
    assert model.seen == (1, 6, 16, 16)
    assert p.shape == (1, 2, G, G) and p.dtype == np.float32
    expect = np.zeros((1, 2, G, G), bool)
    expect[0, 0, 4:6, 8:10] = True
    expect[0, 1, 30:32, 30:32] = True
    assert np.array_equal(p > 0.5, expect)
    # a model at the router grid sees the input as it is
    native = rg.GuideSource(G, model_grid=G, models={"unet": model}, device=torch.device("cpu"))
    p = native.probabilities("unet", x)
    assert model.seen == (1, 6, G, G)
    assert (p > 0.5).sum() == 2 and p[0, 0, 5, 9] > 0.5 and p[0, 1, 30, 31] > 0.5
    with pytest.raises(ValueError):
        rg.GuideSource(16, model_grid=32)
    with pytest.raises(ValueError):
        src.probabilities("lightgbm", x)


def test_oracle_and_heuristic_guides():
    import baselines

    x, y = small_boards()
    src = rg.GuideSource(32, model_grid=16, tau=4.0)
    assert src.probabilities("none", x, y) is None
    assert np.array_equal(src.probabilities("oracle", x, y), (y > 0).astype(np.float32))
    h = src.probabilities("heuristic", x, y)
    assert h.shape == y.shape
    assert np.array_equal(h, rg.upsample_nearest(baselines.heuristic_predict(rg.tu.downsample(x, 2), 4.0), 2))
    one = np.zeros((1, 6, 32, 32), np.uint8)
    one[0, 0] = 1
    one[0, 1, 5, 9] = 1
    h = src.probabilities("heuristic", one)[0]
    assert h[0, 4, 8] == 1.0 and h[0, 5, 9] == 1.0  # the whole coarse cell of the pad
    assert 1.0 > h[0, 4, 14] > h[0, 4, 22] > 0.0  # decays with distance from the pad
    assert np.array_equal(h[0], h[1])  # a layer without a pad falls back to the pads of the other layer


def test_lambda_zero_matches_unguided_for_every_guide():
    x, y = small_boards()
    src = rg.GuideSource(32, model_grid=16, models={"unet": PadEcho()}, device=torch.device("cpu"), tau=4.0)
    keys = ("completed", "length_cells", "vias", "expansions", "failed_connections", "copper_crc")
    for setting, order, halo in (("full_board", "stored", 0), ("full_board", "shortest", 1), ("single_net", "na", 0)):
        base = rg.route_board_arm(x, y, src, "none", 0.0, 10.0, setting, order, halo)
        assert any(r["n_terminals"] >= 2 for r in base)
        for guide in ("heuristic", "unet", "oracle"):
            zero = rg.route_board_arm(x, y, src, guide, 0.0, 10.0, setting, order, halo)
            for a, b in zip(base, zero):
                assert all(a[k] == b[k] for k in keys)
                assert np.array_equal(a["copper"], b["copper"])


def test_oracle_guide_follows_the_human_copper():
    x = board(pads_f=[(8, 1), (8, 14)])[None]
    y = np.zeros((1, 2, S, S), np.uint8)
    y[0, 0, 3, 1:15] = 1  # the human route runs along row 3
    y[0, 0, 3:9, 1] = y[0, 0, 3:9, 14] = 1
    src = rg.GuideSource(S, model_grid=S)
    plain = rg.route_board_arm(x, y, src, "none", 0.0, 10.0, "full_board", "stored", 0)[0]
    guided = rg.route_board_arm(x, y, src, "oracle", 16.0, 10.0, "full_board", "stored", 0)[0]
    assert plain["completed"] and guided["completed"]
    assert rg.overlap_counts(plain["copper"], y[0])[1] == 0
    cells, same, either = rg.overlap_counts(guided["copper"], y[0])
    assert same == either and same / cells > 0.9


def test_overlap_counts_known_answer():
    copper = np.zeros((2, S, S), bool)
    copper[0, 8, 3:13] = True  # ten routed cells on the front
    y = np.zeros((2, S, S), np.uint8)
    y[0, 8, 3:8] = 1  # five of them on the human copper of the same layer
    y[1, 8, 8:10] = 1  # two more above human copper of the other layer
    y[1, 2, 2] = 1  # human copper the route never visits
    assert rg.overlap_counts(copper, y) == (10, 5, 7)
    copper[1, 8, 8] = True  # a via: the cell counts on both layers
    assert rg.overlap_counts(copper, y) == (11, 6, 8)
    assert rg.overlap_counts(np.zeros((2, S, S), bool), y) == (0, 0, 0)


def test_arm_rows_and_summary_on_a_known_board():
    # net 0: a straight run along row 8, ten copper cells between the pads; net 1: one pad, not attempted
    x = np.stack([board(pads_f=[(8, 2), (8, 13)], other_f=[(1, 1)]), board(pads_f=[(1, 1)], other_f=[(8, 2), (8, 13)])])
    y = np.zeros((2, 2, S, S), np.uint8)
    y[0, 0, 8, 2:8] = 1  # human copper under columns 3 to 7 of the route
    y[0, 1, 8, 8:11] = 1  # and on the other layer under columns 8 to 10
    src = rg.GuideSource(S, model_grid=S)
    results = rg.route_board_arm(x, y, src, "none", 0.0, 10.0, "full_board", "stored", 0)
    human = rg.human_nets(x, y, [7, 9], {7: (6.0, 2)})
    assert [h["human_connected"] for h in human] == [False, True]
    net_rows, row = rg.arm_rows({"board_id": "b", "lam": 0.0}, results, y, [7, 9], human, 0.5)
    assert [r["route_cells"] for r in net_rows] == [10, 0]
    assert (row["n_nets"], row["attempted"], row["completed"], row["board_routed"]) == (2, 1, 1, True)
    assert (row["route_cells"], row["on_human_same"], row["on_human_any"]) == (10, 5, 8)
    assert row["length_cells"] == 11 and row["length_mm"] == 5.5 and row["vias"] == 0
    assert row["ref_nets"] == 0  # the human copper of net 0 does not join its pads
    s = rg.summarize_arm([row])
    assert s["overlap_same_layer"] == 0.5 and s["overlap_either_layer"] == 0.8
    assert s["completion_rate"] == 1.0 and s["boards_routed"] == 1 and s["length_ratio_human"] is None
    # with human copper that joins the pads the net enters the comparison with the human route
    y[0, 0, 8, 2:14] = 1
    human = rg.human_nets(x, y, [7, 9], {7: (6.0, 2)})
    assert human[0]["human_connected"] and human[0]["human_length_mm"] == 6.0 and human[1]["human_vias"] is None
    _, row = rg.arm_rows({"board_id": "b", "lam": 0.0}, results, y, [7, 9], human, 0.5)
    assert (row["ref_nets"], row["ref_length_mm"], row["ref_human_length_mm"], row["ref_human_vias"]) == (1, 5.5, 6.0, 2)
    assert abs(rg.summarize_arm([row])["length_ratio_human"] - 5.5 / 6.0) < 1e-12


def test_human_geometry_lengths_and_vias(tmp_path):
    geom = {"tracks": [{"net": 3, "layer": "F.Cu", "w": 0.2, "a": [0, 0], "b": [3, 4]},
                       {"net": 3, "layer": "B.Cu", "w": 0.2, "a": [3, 4], "b": [3, 6]},
                       {"net": 5, "layer": "F.Cu", "w": 0.2, "a": [1, 1], "b": [2, 1]}],
            "vias": [{"net": 3, "box": [0, 0, 1, 1], "layers": ["F.Cu", "B.Cu"]}]}
    (tmp_path / "b.json").write_text(json.dumps(geom))
    assert rg.human_geometry(tmp_path, "b") == {3: (7.0, 1), 5: (1.0, 0)}
    assert rg.human_geometry(tmp_path, "missing") == {}


def test_sign_test_p():
    assert rg.sign_test_p(0, 0) == 1.0
    assert abs(rg.sign_test_p(3, 0) - 0.25) < 1e-12
    assert abs(rg.sign_test_p(10, 2) - 2 * (1 + 12 + 66) / 4096) < 1e-12
    assert rg.sign_test_p(2, 10) == rg.sign_test_p(10, 2)
    assert rg.sign_test_p(4, 4) == 1.0


def arm_row(board_id, arm, completed, in_test_set=True, vias=0, same=1, cells=10, order="stored", setting="full_board"):
    return {"setting": setting, "halo": 0, "order": order, "arm": arm, "lam": 0.0 if arm == "none" else 2.0,
            "board_id": board_id, "in_test_set": in_test_set, "attempted": 5, "completed": completed,
            "board_routed": completed == 5, "length_mm": 10.0, "vias": vias, "route_cells": cells,
            "on_human_same": same, "on_human_any": same, "ref_nets": 0, "ref_length_mm": 0.0,
            "ref_human_length_mm": 0.0, "ref_vias": 0, "ref_human_vias": 0}


def test_paired_comparison_counts():
    ref = [arm_row("a", "none", 3), arm_row("b", "none", 5), arm_row("c", "none", 4), arm_row("d", "none", 5)]
    arm = [arm_row("a", "unet", 5, vias=2, same=4), arm_row("b", "unet", 4, vias=1, same=1),
           arm_row("c", "unet", 5, same=3), arm_row("d", "unet", 5, same=0, cells=0), arm_row("e", "unet", 5)]
    c = rg.paired_comparison(arm, ref)
    assert (c["n_boards"], c["better"], c["worse"], c["same"]) == (4, 2, 1, 1)
    assert abs(c["sign_test_p"] - 1.0) < 1e-12  # two against one: 2 * (1 + 3) / 8
    assert (c["nets_arm"], c["nets_reference"], c["net_delta"]) == (19, 17, 2)
    assert (c["boards_routed_arm"], c["boards_routed_reference"]) == (3, 2)
    assert (c["vias_arm"], c["vias_reference"]) == (3, 0)
    # board d has no routed cells in the arm and is left out of the overlap comparison
    assert (c["overlap_boards_higher"], c["overlap_boards_lower"], c["overlap_boards_same"]) == (2, 0, 1)
    assert rg.paired_comparison([arm_row("z", "unet", 1)], ref) is None


def test_held_out_summary_keeps_a_partial_arm_out_of_other_subsets():
    rows = []
    for bid, test in (("a", True), ("b", True), ("c", False)):
        for order in ("stored", "shortest"):
            rows.append(arm_row(bid, "none", 4, test, order=order))
            rows.append(arm_row(bid, "unet", 5, test, order=order))
            if test:
                rows.append(arm_row(bid, rg.SECOND_ARM, 5, test, order=order))
        rows.append(arm_row(bid, "none", 3, test, order="na", setting="single_net"))
        rows.append(arm_row(bid, "oracle", 3, test, same=9, order="na", setting="single_net"))
    block = rg.arms_held_out_summary(rows)["halo_0"]
    tables = block["full_board"]["stored"]
    assert list(tables["test"]) == ["none", "unet", rg.SECOND_ARM]
    assert list(tables["other"]) == ["none", "unet"] and list(tables["all"]) == ["none", "unet"]
    assert tables["all"]["unet"]["nets_completed"] == 15 and tables["all"]["none"]["boards_routed"] == 0
    pair = block["paired_full_board"]["shortest"]["test"]
    assert set(pair) == {"unet_vs_none", f"{rg.SECOND_ARM}_vs_none", f"{rg.SECOND_ARM}_vs_unet"}
    assert pair["unet_vs_none"]["better"] == 2 and abs(pair["unet_vs_none"]["sign_test_p"] - 0.5) < 1e-12
    assert pair[f"{rg.SECOND_ARM}_vs_unet"]["same"] == 2
    single = block["single_net"]["all"]
    assert single["oracle"]["overlap_same_layer"] == 0.9 and single["none"]["overlap_same_layer"] == 0.1
    assert block["paired_single_net"]["all"]["oracle_vs_none"]["overlap_boards_higher"] == 3


def test_duplicate_boards_groups_byte_identical_rasters(tmp_path):
    rng = np.random.default_rng(3)
    x = (rng.random((2, 6, 8, 8)) < 0.3).astype(np.uint8)
    y = (rng.random((2, 2, 8, 8)) < 0.3).astype(np.uint8)
    y_other = y.copy()
    y_other[0, 0, 0, 0] ^= 1
    for bid, (xa, ya) in {"b": (x, y), "a": (x, y), "c": (x, y_other), "d": (x[:1], y[:1])}.items():
        np.savez(tmp_path / f"{bid}.npz", x=xa, y=ya, net_ids=np.arange(len(xa)), mm_per_px=0.1)
    assert rg.duplicate_boards(tmp_path, ["d", "c", "b", "a"]) == [["a", "b"]]
    assert rg.duplicate_boards(tmp_path, ["a", "c", "d"]) == []
    assert rg.duplicate_boards(tmp_path, ["a", "missing"]) is None  # no raster: the caller keeps what it had


def test_distinct_blocks_count_a_duplicate_board_once():
    # boards a and b are the same board twice and both gain a net; c, outside the test set, loses one
    rows = []
    for bid, gain in (("a", 1), ("b", 1), ("c", -1)):
        test = bid != "c"
        rows.append(arm_row(bid, "none", 3, test))
        rows.append(arm_row(bid, "unet", 3 + gain, test, same=3))
        rows.append(arm_row(bid, "none", 3, test, order="na", setting="single_net"))
        rows.append(arm_row(bid, "unet", 3, test, same=2, order="na", setting="single_net"))
    full = [r for r in rows if r["setting"] == "full_board"]
    c = rg.paired_comparison([r for r in full if r["arm"] == "unet"], [r for r in full if r["arm"] == "none"], {"b"})
    assert (c["n_boards"], c["better"], c["worse"], c["net_delta"]) == (2, 1, 1, 0)
    block = rg.arms_held_out_summary(rows, drop=["b"])["halo_0"]
    every = block["paired_full_board"]["stored"]["all"]["unet_vs_none"]
    once = block["paired_full_board_distinct"]["stored"]["all"]["unet_vs_none"]
    assert (every["n_boards"], every["better"], every["worse"], every["net_delta"]) == (3, 2, 1, 1)
    assert (once["n_boards"], once["better"], once["worse"], once["net_delta"]) == (2, 1, 1, 0)
    assert abs(once["sign_test_p"] - 1.0) < 1e-12
    assert block["paired_full_board_distinct"]["stored"]["test"]["unet_vs_none"]["n_boards"] == 1
    assert block["paired_single_net"]["all"]["unet_vs_none"]["overlap_boards_higher"] == 3
    assert block["paired_single_net_distinct"]["all"]["unet_vs_none"]["overlap_boards_higher"] == 2
    assert block["full_board"]["stored"]["all"]["unet"]["n_boards"] == 3  # the tables keep every board
    # without a drop list the distinct blocks repeat the plain ones
    plain = rg.arms_held_out_summary(rows)["halo_0"]
    assert plain["paired_full_board_distinct"] == plain["paired_full_board"]


def test_arms_summary_lists_duplicates_and_keeps_the_list_without_rasters(tmp_path, monkeypatch):
    doc, res, rasters = tmp_path / "doc", tmp_path / "res", tmp_path / "raster"
    for folder in (doc, res, rasters):
        folder.mkdir()
    monkeypatch.setattr(rg, "DOC_RESULTS", doc)
    monkeypatch.setattr(rg, "RESULTS", res)
    rows = []
    for bid, gain in (("a", 1), ("b", 1), ("c", -1)):
        x = np.zeros((1, 6, 8, 8), np.uint8)
        x[0, 1, 0, 0] = bid == "c"  # a and b are byte identical, c is not
        np.savez(rasters / f"{bid}.npz", x=x, y=np.zeros((1, 2, 8, 8), np.uint8), net_ids=np.arange(1), mm_per_px=0.1)
        rows.append({**arm_row(bid, "none", 3), "mm_per_cell": 0.2})
        rows.append({**arm_row(bid, "unet", 3 + gain), "mm_per_cell": 0.2})
    rg.write_csv(doc / "route_grid_256_boards.csv", rows, rg.TRACKED_BOARD_FIELDS)
    args = SimpleNamespace(grid=256, model_grid=128, via_cost=10.0, model=str(rg.DEFAULT_MODEL),
                           second_model=str(rg.SECOND_MODEL), data_dir=str(rasters), figure=False)
    first = rg.arms_summary(args)
    dup = first["duplicate_boards"]
    assert [[m["board_id"] for m in g] for g in dup["groups"]] == [["a", "b"]]
    assert dup["dropped"] == ["b"] and dup["n_distinct"] == {"test": 2, "other": 0, "all": 2}
    block = first["held_out"]["halo_0"]
    assert block["paired_full_board"]["stored"]["all"]["unet_vs_none"]["better"] == 2
    assert block["paired_full_board_distinct"]["stored"]["all"]["unet_vs_none"]["better"] == 1
    # without the rasters the list of the summary that is already on disk is kept
    args.data_dir = str(tmp_path / "gone")
    assert rg.arms_summary(args) == first


def test_base_obstacles_without_halo_is_the_plain_union():
    rng = np.random.default_rng(11)
    x = (rng.random((6, S, S)) < 0.2).astype(np.uint8)
    x[0] = rng.random((S, S)) < 0.9
    own = rng.random((2, S, S)) < 0.1
    outside, ctx = x[0] == 0, x[5] > 0
    plain = np.stack([outside | (x[3] > 0) | ctx, outside | (x[4] > 0) | ctx])
    assert np.array_equal(rg.base_obstacles(x, x[5]), plain)
    assert np.array_equal(rg.base_obstacles(x, x[5], own), plain | own)


def test_empty_board_setting_ignores_other_copper():
    # the context copper walls the net in on both layers; alone on the empty board nothing is in the way
    wall = [(r, 8) for r in range(S)]
    x = board(pads_f=[(8, 2), (8, 13)], other_f=[(1, 1)], context=wall)[None]
    y = np.zeros((1, 2, S, S), np.uint8)
    src = rg.GuideSource(S, model_grid=S)
    single = rg.route_board_arm(x, y, src, "none", 0.0, 10.0, "single_net", "na", 0)[0]
    alone = rg.route_board_arm(x, y, src, "none", 0.0, 10.0, "empty_board", "na", 0)[0]
    assert not single["completed"]
    assert alone["completed"] and abs(alone["length_cells"] - 11) < 1e-9
    # the halo still applies to the pads of other nets: a pad next to the left pad walls it in
    x[0, 3:5] = 0
    for r, c in ((7, 2), (9, 2)):
        x[0, 3, r, c] = x[0, 4, r, c] = 1
    assert rg.route_board_arm(x, y, src, "none", 0.0, 10.0, "empty_board", "na", 0)[0]["completed"]
    assert not rg.route_board_arm(x, y, src, "none", 0.0, 10.0, "empty_board", "na", 1)[0]["completed"]
