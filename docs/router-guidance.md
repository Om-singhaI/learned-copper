# Guided grid routing

I turn a copper prediction into a per cell cost for a maze router and compare routing with and without it. Numbers: `docs/results/route_grid_256_summary.json`, built from `docs/results/route_grid_256_boards.csv`.

## What I ran

The router is a two layer A star on the stored 256 px raster (0.20 mm per cell on the median board). A step costs 1 + lambda (1 minus p), a via ten times that at the larger p of the two layers.

Four arms supply p. None is unguided. Heuristic, the non learned control, lets p decay with distance from the net's own pads (tau 4). UNet is the owner split model, with input pooled to 128 px as in training and output repeated 2 by 2. Oracle is the net's own human copper, a reference for a perfect prediction of that copper.

I route the nets in sequence from an empty board, in stored order or shortest first, with no clearance or a one cell halo around other nets' pads and copper. I picked lambda per guide on 30 owner split validation boards by a rule fixed before the 256 px held out runs (most nets completed over both orders, ties to fewer vias): 4, 8 and 16 for heuristic, UNet and oracle without the halo, 4, 16 and 4 with it. Held out: 96 test boards and 72 other boards from their repositories. These boards have 2,703 nets with a sample. On the 256 px grid the pads of 33 of them already touch, so there is nothing to route, and 2,670 nets are left, 813 on the test boards and 1,857 on the others.

## Results

Stored order; vias and overlap (percent of routed cells on human copper of the same net and layer) over all 168 boards. A board counts as routed when every net sampled from it is completed. The rasters keep at most 60 nets per board, which leaves nets out on 7 of the 72 other boards and on none of the test boards.

| Halo | Arm | Test nets, of 813 | Test boards, of 96 | Other nets, of 1,857 | Other boards, of 72 | Vias | Overlap |
|---|---|---|---|---|---|---|---|
| 0 | none | 811 | 95 | 1,814 | 67 | 2,082 | 6.2 |
| 0 | heuristic | 813 | 96 | 1,814 | 68 | 2,297 | 6.1 |
| 0 | UNet | 813 | 96 | 1,825 | 68 | 2,539 | 10.7 |
| 0 | oracle | 813 | 96 | 1,823 | 69 | 2,353 | 88.6 |
| 1 | none | 797 | 90 | 1,716 | 55 | 2,010 | 6.2 |
| 1 | heuristic | 798 | 91 | 1,712 | 55 | 2,141 | 6.0 |
| 1 | UNet | 806 | 92 | 1,721 | 57 | 2,367 | 10.7 |
| 1 | oracle | 810 | 94 | 1,739 | 59 | 2,083 | 80.5 |

Shortest first, of 2,670 nets: none 2,651, heuristic 2,641, UNet 2,647, oracle 2,652 without the halo and 2,541, 2,531, 2,551, 2,561 with it.

## Paired test

Three pairs of held out boards have byte identical rasters (Inkjet, SmartLaserCO2, and RGBMatrixPanel with one twin in the test set), so the sign tests count each pair once: 165 boards.

Boards better, worse or the same by nets completed against unguided, exact two sided sign test:

| Halo | Order | Arm | Better | Worse | Same | p |
|---|---|---|---|---|---|---|
| 0 | stored | heuristic | 4 | 2 | 159 | 0.69 |
| 0 | stored | UNet | 5 | 0 | 160 | 0.06 |
| 0 | stored | oracle | 4 | 2 | 159 | 0.69 |
| 0 | shortest | heuristic | 0 | 4 | 161 | 0.125 |
| 0 | shortest | UNet | 0 | 3 | 162 | 0.25 |
| 0 | shortest | oracle | 1 | 2 | 162 | 1.0 |
| 1 | stored | heuristic | 9 | 8 | 148 | 1.0 |
| 1 | stored | UNet | 9 | 9 | 147 | 1.0 |
| 1 | stored | oracle | 14 | 4 | 147 | 0.03 |
| 1 | shortest | heuristic | 4 | 9 | 152 | 0.27 |
| 1 | shortest | UNet | 6 | 6 | 153 | 1.0 |
| 1 | shortest | oracle | 9 | 2 | 154 | 0.07 |

Nothing here separates the UNet from the unguided router. The validation boards had looked better (15 and 29 more nets of 1,782), but that was the best of five lambdas and did not repeat.

## Headroom

Without the halo every net routes alone on the empty board, the unguided router completes 2,625 and 2,651 of 2,670, and the oracle adds 11 and 1. With the halo 2,596 nets route alone and the oracle adds 36 and 20: at most 1.3 points in these four runs. The oracle with the halo in stored order has p = 0.03, the only value in the table under 0.05. That depends on how I count the duplicate boards. With all 168 boards that row gives 0.06 and the shortest first row gives 0.04.

The oracle is not a strict limit: the UNet passed it by 2 nets in one run. The strict limit is the empty board count, 19 to 83 nets above unguided.

## Learned against non learned

In the full board runs the heuristic does not raise overlap and ends between 10 nets below and 2 above unguided. The UNet has more overlap than the heuristic on 138 of 165 boards (no halo, stored order) and completes 6 to 20 more nets, with p from 0.10 to 0.375. So the model did learn to pull routes toward human copper. I cannot show that it finishes more nets than the distance heuristic.

The random split model, routed on the test boards with the owner split model's lambda, matches it: 813 of 813 for both without the halo, 808 against 806 and 810 against 808 with it. There is little room for a difference: unguided already completes 797 to 813.

## Single net

Each net alone against the human copper of the other nets, no halo: every arm completes the same 2,408 of 2,670 nets. Overlap is 16.8 percent unguided, 17.3 heuristic, 23.0 UNet and 79.8 oracle. The UNet is above unguided on 124 of 165 boards, with 760 vias against 404.

![Overlap](figures/route_overlap.png)

Figure: 96 test boards only, no halo, plus the random split model. On these boards the full board overlap is 5.6, 5.6, 11.2 and 95.0 percent against 6.2, 6.1, 10.7 and 88.6 on all 168.

## 128 px run

At 128 px the UNet arm completed 2,472 of 2,576 nets against 2,454 unguided in stored order and 2,483 against 2,474 shortest first (`docs/results/route_grid_summary.json`); pooling merges the pads of 94 nets, hence 2,576. That grid is too coarse to trust: the single net setting completes only 1,708 of 2,576 nets.

## Limitation and conclusion

This is a grid abstraction, and that is the main limitation: routes are not written back to KiCad, so there is no design rule check and no like for like comparison with Freerouting. The UNet is a 128 px model stretched to 256 px; p values are uncorrected.

The prediction pulls routes toward human copper (overlap 6.2 to 10.7 percent) and costs 18 to 35 percent more vias. Part of that cost is the lambda rule: vias grow with lambda (1,356 to 1,650 on the validation boards without the halo, for 1,769 to 1,774 of 1,782 nets), and the rule picked 8 and 16 on one net margins. I did not rerun a smaller lambda on held out boards, which would be choosing after seeing them. Completion does not change in any way I can separate from chance, and even the oracle added at most 1.3 points in these runs. I cannot claim that the model helps a router.

## Second run with the 256 px models

Everything above is the first run, with the 128 px model. After it I trained the UNet at 256 px and repeated the experiment with cost maps computed at 256 px. Completion stayed a tie and the vias rose further. That run is in [training at 256 px](training-at-256.md), with its numbers in `docs/results/model_grid_256/`.

## Commands

```
.venv/bin/python scripts/route_grid.py --phase arms --grid 256 --halo 0
.venv/bin/python scripts/route_grid.py --phase arms --grid 256 --halo 1
.venv/bin/python scripts/route_grid.py --phase arms-summary --grid 256 --figure
.venv/bin/python scripts/route_grid.py --phase all   # the 128 px run
.venv/bin/python -m pytest tests/test_route_grid.py -q
```

The first two need the local rasters, geometry and models; the third only the tracked CSV, keeping the sweep block and duplicate board list already in the JSON.
