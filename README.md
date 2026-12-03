# Learned Copper

Can a model trained on boards that people routed tell an autorouter where the copper should go?

Term project for CS57600 Machine Learning, Purdue University, Fall 2026. Solo project by Om Singhal.

## The question and the short answer

Routing is the slowest manual step in printed circuit board design, and thousands of boards routed by real engineers sit in public repositories. I trained a model on 410 of them.

A UNet looks at one net at a time. It sees the board outline, the pads of that net, every other pad and the copper of the other nets, and it predicts where that net's copper goes on the front and back layers. A grid router then uses the prediction as a cost map, so cells the model likes are cheaper to cross. Training uses two layer KiCad boards from the PCBench corpus. Testing uses the board lists published with PCBWorld, with every repository behind those boards kept out of training.

What came out:

1. The model learns part of where people put copper. On 168 boards from repositories it never saw it reaches 0.191 IoU, against 0.104 for gradient boosting and 0.089 for a distance rule.
2. That does not make the router finish more nets. Guided and unguided routing are a near tie in every setting I ran. Even routing with the human copper itself as the cost map added at most 36 of 2,670 nets, because the unguided router already completes 94 to 99 percent of them.
3. The Freerouting baseline showed that the clean pass, as I score it with the KiCad 10 design rule check, is capped before routing starts. 35 of the 97 clean test boards already fail the check with no track on them, so no router can get a clean pass there. I did not test whether the check PCBWorld used has the same cap.

## Results

### Copper prediction

IoU on copper pixels at 128 px, both layers together.

| Model | Validation, repository split | Validation, random split | Held out, 168 boards | Test, 96 boards |
|---|---|---|---|---|
| Distance heuristic | 0.084 | 0.090 | 0.089 | 0.089 |
| LightGBM, tuned threshold | 0.129 | 0.136 | 0.104 | 0.084 |
| UNet, 2.1 million parameters | 0.212 | 0.219 | 0.191 | 0.177 |

The last two columns use the models trained under the repository split. The held out boards are the 96 clean two layer test boards plus 72 other boards from their repositories. One clean test board has four layers, so it is in the Freerouting run but not here.

* The UNet scores 1.8 to 2 times the better baseline on boards it has never seen.
* Leakage matters little here. The random split puts nets of the same board on both sides and still raises validation IoU by only 0.007. On the held out boards, which neither model trained on, the two UNets score 0.195 and 0.191.
* Net span matters more than anything else I sliced by. Over the 168 held out boards IoU falls from 0.327 for nets that span under 10 mm to 0.150 for nets that span 45 mm and over. Recall drops from 0.62 to 0.22 while precision stays between 0.32 and 0.41, so on long nets the model mostly draws too little copper.
* About a quarter of the test score depends on seeing the human copper of the other nets. With that input emptied, which is what a router has for its first net, IoU on the 96 test boards falls from 0.177 to 0.133.
* The output ranks cells correctly but is not a probability. Over the same 168 boards, cells with a mean prediction of 0.98 hold copper 41 percent of the time.

![IoU by net span](docs/figures/error_by_net_span.png)

Figure: all 168 held out boards, 2,703 nets, models trained under the repository split. Net span is half the perimeter of the box around the net's pads.

Details: [error analysis](docs/error-analysis.md) and the [midway report](docs/midway-report.md).

### Guided routing

A two layer A* router on the 256 px grid routes the nets of each board one after another. A step costs 1 plus lambda times 1 minus p, where p is the prediction for that cell. I compare four sources of p: none, a distance heuristic, the UNet, and an oracle that uses the net's own human copper. I chose lambda per source on 30 validation boards before I routed any held out board at 256 px. An earlier run at 128 px had already routed the held out boards with the UNet cost map, and the router guidance document reports it.

Nets completed out of 2,670 on the 168 held out boards, stored net order. The boards have 2,703 nets, but the pads of 33 already touch on the grid and need no route. Vias and overlap are for the run without clearance.

| Cost map | Nets, no clearance | Nets, one cell clearance | Vias | Overlap with human copper |
|---|---|---|---|---|
| None | 2,625 | 2,513 | 2,082 | 6.2 percent |
| Distance heuristic | 2,627 | 2,510 | 2,297 | 6.1 percent |
| UNet | 2,638 | 2,527 | 2,539 | 10.7 percent |
| Oracle | 2,636 | 2,549 | 2,353 | 88.6 percent |

* Completion is a tie. A paired sign test of UNet against no guidance gives p from 0.06 to 1.0 across the four runs, which are the two clearance settings in two net orders. The test uses 165 boards, because three pairs of held out boards are copies of each other and count once.
* There was little to win. The oracle added at most 36 nets, which is 1.3 points. The hard limit, the nets that route alone on an empty board, is 19 to 83 nets above the unguided router.
* The prediction does change the routes. Overlap with the human copper rises from 6.2 to 10.7 percent, and the distance heuristic does not produce that rise, so the pull is learned. It costs 18 to 35 percent more vias.
* Routes stay on the grid. I did not write them back to KiCad, so there is no design rule check and no like for like comparison with Freerouting. This is the main limitation of the experiment.

![Overlap with the human route](docs/figures/route_overlap.png)

Figure: the 96 test boards only, without clearance, which the figure calls no halo. Its bars differ a little from the table, which covers all 168 held out boards. The left panel routes each net alone against the human copper of the other nets. Owner split is the name of the repository split in the code, and the random split bar is the UNet trained under the random split.

Details: [router guidance](docs/router-guidance.md).

### Freerouting baseline

Freerouting 2.1.0 on all 119 test boards, three attempts per board, scored with the KiCad 10 design rule check after refilling zones. Complete means no open connections. The clean pass adds zero copper errors. The routing clean pass counts only errors that involve a track or a via.

| Boards | Run | Complete | Clean pass | Routing clean pass |
|---|---|---|---|---|
| 97 clean | Attempt 1 | 84 | 45 | 68 |
| 97 clean | Best of three | 89 | 50 | 73 |
| 97 clean | Every attempt | 77 | 35 | 56 |
| 97 clean | Human boards | 97 | 36 | 69 |
| All 119 | Attempt 1 | 99 | 54 | 79 |
| All 119 | Best of three | 108 | 62 | 88 |

* The clean pass is capped before routing starts. 35 of the 97 unrouted clean boards already carry copper errors, mostly pads closer to the board edge than KiCad's default clearance, so 62 of the 97 is the best any router can do. On all 119 boards it is 77. The human boards of the clean set pass only 36 times.
* That is why I report the routing clean pass next to it.
* PCBWorld publishes a Freerouting clean pass of 0.80 on its 99 easy boards at five attempts. On the same 99 boards, which are not a row of the table above, my best of three gives 55 boards, or 0.56, under the clean pass and 77, or 0.78, under the routing clean pass. This is not a reproduction: the KiCad version, the rule severities and the number of attempts differ, and I do not know which Freerouting build they used.

Details: [Freerouting baseline](docs/freerouting-baseline.md).

## What I would do next

* Train with a random share of the other nets' copper hidden, so the model does not lean on context a router lacks.
* Calibrate the output on the validation boards before it becomes a cost.
* Train at 256 px on a cloud GPU. The procedure is in [cloud training](docs/cloud-training.md).
* Write the grid routes back to KiCad and score them with the same design rule check as Freerouting.
* Test on boards where the unguided router fails more often, since these leave almost no room to improve.

## Data

The boards are the PCBench corpus of KiCad boards routed by people, taken from the mirror the Freerouting project keeps for benchmarking. The test set is the D3 test lists of PCBWorld: 99 easy, 10 medium and 10 hard boards.

| Stage | Count |
|---|---|
| Boards in the mirror | 1,157 from 823 repositories |
| Design rule filter, all 1,157 boards | 633 clean, 68 flagged, 456 rejected |
| Two layer boards | 1,037 |
| Test boards | 119 from 94 repositories, 97 of them clean, 96 of those with two layers |
| Boards rasterised | 645 two layer boards that are clean or flagged, 477 for training and 168 held out |
| Samples, one per net, at most 60 per board | 17,718 |
| Repository split | 410 training boards, 67 validation boards |

I use no board from the 94 test repositories for training or validation. The files in `splits/` list boards by id, and the test set file also holds the file hash of each of its 119 boards. [splits/README.md](splits/README.md) explains them. The training and validation boards are not stored as a file. `train_unet.py` draws them from the raster manifest by repository with a fixed seed, and the 67 validation boards are listed in `docs/results/unet_owner_128.json`.

The PCBench boards carry mixed licenses or none, so I use them for research only. No board file, raster file or model is in this repository. The split and result files name boards by id, repository and hash and hold counts, measurements and scores, not geometry. The one picture of real boards is the example figure of the midway report, which draws four of them at 128 px.

### Notes on the midway report

Three statements in the [midway report](docs/midway-report.md) were wrong. I correct them here.

* It says the 1,157 boards come from 846 repositories. The mirror pool has 823.
* It says the board inventory agrees with the mirror's ground truth on every board. Via and layer counts do, and so do open connection counts on the 1,156 boards that have one, but segment counts and track lengths differ on 12 boards.
* It says 22 test boards are lost because refilling zones breaks their connectivity. That is not what happens to any of them. 14 are rejected because the human board has open connections, and the inventory shows they were open before the refill as well. The other 8 are rejected for shorts or crossing tracks, a missing outline or no tracks.

## Repository layout

```
docs/        reports, notes, figures and result files
scripts/     the pipeline, one script per step
splits/      frozen test set, board pool and raster manifest
tests/       tests for the grid router
src/         package stub
notebooks/   Kaggle notebook for training at 256 px
data/        boards, rasters, models and logs, local only
tools/       the Freerouting jar, local only
```

Scripts in pipeline order:

| Script | What it does |
|---|---|
| `freeze_test_split.py` | Maps the PCBWorld test lists onto the mirror and writes the frozen test set |
| `inventory.py` | Loads every board with KiCad and counts its contents |
| `drc_batch.py` | Runs the KiCad design rule check on many boards |
| `filter_boards.py` | Sorts boards into clean, flagged and rejected |
| `extract_geometry.py` | Dumps pads, tracks, vias, zones and outline as JSON |
| `rasterize.py` | Turns each net into a six channel input and a two channel target |
| `baselines.py` | Distance heuristic and LightGBM |
| `train_unet.py` | Trains and scores the UNet |
| `error_analysis.py` | Slices the scores by net and board and tests the context input |
| `route_grid.py` | Grid router with and without a cost map |
| `freerouting_batch.py` | Runs Freerouting on the test boards and scores each attempt |
| `freerouting_report.py` | Builds every number of the Freerouting write up |
| `metrics.py` | Routing metrics for any board file |

## Reproduce

Requirements: macOS, Python 3.11 or newer, KiCad 10 installed as an app for its Python module and design rule checker, Java 21 from Homebrew and the Freerouting 2.1.0 jar in `tools/`. `scripts/check_toolchain.sh` looks for each of them and prints the versions it finds. On another system, change the tool paths at the top of the scripts.

```
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q
```

These rebuild the Freerouting report, the routing summary and the three result figures from the result files in this repository, with no board data:

```
.venv/bin/python scripts/freerouting_report.py --from-tracked
.venv/bin/python scripts/route_grid.py --phase arms-summary --grid 256 --figure
.venv/bin/python scripts/error_analysis.py --figures-only
```

The full pipeline needs two things under `data/`. The first is a partial clone of the Freerouting repository at `data/mirror/freerouting`, at the commit recorded as `mirror_commit` in `splits/test_d3.json`. The boards are in its folder `scripts/benchmark/fixtures/PCBench`. The second is the PCBWorld file `configs/datasets/d3.json` saved as `data/splits/pcbworld_d3.json`. The [Sprint 1 notes](docs/sprint-1.md) describe the clone and the [data plan](docs/data-plan.md) says where both come from.

```
.venv/bin/python scripts/freeze_test_split.py
.venv/bin/python scripts/inventory.py
.venv/bin/python scripts/drc_batch.py --refill
.venv/bin/python scripts/filter_boards.py
.venv/bin/python scripts/extract_geometry.py
.venv/bin/python scripts/rasterize.py
.venv/bin/python scripts/baselines.py --split owner --size 128 --out data/models/baselines_owner_128 --eval-held-out
.venv/bin/python scripts/baselines.py --split random --size 128 --out data/models/baselines_random_128 --eval-held-out
.venv/bin/python scripts/train_unet.py --split owner --size 128 --epochs 10 --out data/models/unet_owner_128 --eval-held-out
.venv/bin/python scripts/train_unet.py --split random --size 128 --epochs 10 --out data/models/unet_random_128 --eval-held-out
.venv/bin/python scripts/error_analysis.py
.venv/bin/python scripts/route_grid.py --phase arms --grid 256 --halo 0
.venv/bin/python scripts/route_grid.py --phase arms --grid 256 --halo 1
.venv/bin/python scripts/route_grid.py --phase arms-summary --grid 256 --figure
.venv/bin/python scripts/freerouting_batch.py --repeats 3
.venv/bin/python scripts/freerouting_batch.py --compare-mirror
.venv/bin/python scripts/freerouting_report.py
```

Some files are copied by hand between these steps.

* `inventory.py` writes `data/inventory.csv` and `drc_batch.py --refill` writes `data/drc_summary_refill.csv`. The copies in `splits/` are `mirror_inventory.csv` and `mirror_drc_refill.csv`, and the filter reads the first of them from there.
* Each of the four model runs writes `metrics.json` and `held_out_metrics.json` into its folder. The files `docs/results/*_128_held_out.json` are copies of the second. The files `docs/results/*_128.json` are the first with the two local paths in the arguments shortened.
* `error_analysis.py` checks its counts against those held out copies and stops if a retrained model differs, so the new copies have to be in place first.

The repository split is called the owner split in the code. Training one UNet for ten epochs at 128 px took about four and a half hours on a laptop GPU, and the two routing runs about two and a half hours together. The Freerouting run took several hours. The laptop slept during it, so I have no exact figure.

## Documents

* [Proposal](docs/proposal.md)
* [Data plan](docs/data-plan.md)
* [Related work](docs/related-work.md)
* [Limits of the model](docs/limits.md)
* [Sprint 1 notes](docs/sprint-1.md)
* [Midway report](docs/midway-report.md)
* [Error analysis](docs/error-analysis.md)
* [Router guidance](docs/router-guidance.md)
* [Freerouting baseline](docs/freerouting-baseline.md)
* [Cloud training](docs/cloud-training.md)

The proposal, data plan, related work, limits and Sprint 1 notes were written before the results and describe what I planned. Where they differ from this page, this page is right.

I track progress on the [project board](https://github.com/users/Om-singhaI/projects/2).

## License

Code is released under the MIT License. The boards belong to their authors and are not redistributed here.
