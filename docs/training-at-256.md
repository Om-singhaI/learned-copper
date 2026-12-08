# Training at 256 px

The first models ran at 128 px on my laptop. Here I train the same UNet at 256 px on a cloud GPU, score it next to the two baselines and route with it. Numbers: `docs/results/unet_*_256.json`, `docs/results/baselines_*_256.json`, `docs/results/held_out_scores_128.json`, `docs/results/held_out_scores_256.json` and, for the routing, `docs/results/model_grid_256/`.

I use the names from the code on this page. The owner split is the repository split, which keeps every board of a source repository on one side. An arm is one choice of cost map for the router: none, heuristic, UNet or oracle. Halo 0 means no clearance and halo 1 means one cell of clearance around the pads and copper of other nets. Channel 5 counts from zero, so it is the sixth of the six input channels, the copper of the other nets.

## What I ran

The rasters are stored at 256 px. The 128 px models pooled them by 2 and the 256 px models read them as they are. Nothing else changes: the same six input channels, the same UNet with 2,143,170 parameters, the same loss, splits and seed.

* The UNet, under both splits: 30 epochs on a Kaggle T4 with mixed precision and batch 16, about four minutes per epoch and two hours per model. The 128 px models had 10 epochs. [Cloud training](cloud-training.md) has the run log.
* The baselines, under both splits, on the laptop. `baselines.py` chose tau 4 for the distance heuristic, as it did at 128 px. That is the smallest value it tries, so a shorter decay might score higher at 256 px. LightGBM chose a threshold of 0.97 on both layers under the owner split.
* `score_held_out.py` scores every model on the 96 test boards, the 72 other held out boards and all 168, at both sizes. Its all boards row reproduces the score of each training run. The pixel counts are identical for the baselines and for the random split UNets. For the owner split UNets the counts differ by one pixel at each size and IoU moves by less than 0.000001. The training runs scored on a GPU and this script on the CPU, which I take to be the cause.

Copper covers 0.25 percent of the held out pixels at 256 px against 0.37 percent at 128 px, where pooling thickens the tracks.

## Copper prediction

IoU on copper pixels, both layers, models trained under the owner split.

| Model | Raster | Validation | 96 test boards | 72 other boards | All 168 |
|---|---|---|---|---|---|
| Heuristic | 128 px | 0.084 | 0.089 | 0.089 | 0.089 |
| LightGBM | 128 px | 0.129 | 0.084 | 0.118 | 0.104 |
| UNet | 128 px | 0.212 | 0.177 | 0.203 | 0.191 |
| Heuristic | 256 px | 0.072 | 0.084 | 0.081 | 0.083 |
| LightGBM | 256 px | 0.101 | 0.073 | 0.101 | 0.089 |
| UNet | 256 px | 0.298 | 0.213 | 0.281 | 0.250 |

![Figure 1. IoU of the three predictors at both sizes, on the test boards and on all held out boards.](figures/model_comparison.png)

The UNet scores 0.059 higher on the held out boards at 256 px and both baselines score lower. It is now 2.8 times the better baseline there, against 1.8 at 128 px, and 2.5 times on the test boards. The baselines draw a band around the pads, and on the finer grid a track fills less of that band. At a threshold of 0.5 LightGBM keeps a recall near 0.85 at both sizes, while its precision falls from 0.046 to 0.036.

![Figure 2. Precision and recall of the three predictors at the thresholds used for the scores, all 168 held out boards.](figures/model_precision_recall.png)

At 256 px the UNet has a precision of 0.457 and a recall of 0.355. LightGBM has 0.156 and 0.171 and the heuristic 0.101 and 0.307. Only the UNet is higher on both measures at 256 px.

![Figure 3. The owner split UNet by layer, and its precision, recall and F1, all 168 held out boards.](figures/model_layers.png)

The back layer gains most, from 0.139 to 0.237, and the front goes from 0.229 to 0.257. Precision rises from 0.357 to 0.457 and recall from 0.292 to 0.355.

![Figure 4. Share of the LightGBM gain by feature, front and back boosters at 256 px, owner split.](figures/lightgbm_features.png)

The distance to the box around the pads of the net carries 64.7 percent of the gain of the front booster and 66.0 percent of the back one. The distance to the net's own pads on the same layer is second, with 21.2 and 15.1 percent. The distance to other copper carries 5.3 and 6.0 percent. So LightGBM learns where a net is and little about which path it takes.

The random split models score 0.310 on validation against 0.298, a gap of 0.012 where it was 0.007 at 128 px. On the held out boards, which neither model trained on, they score 0.254 against 0.250, and on the test boards 0.221 against 0.213.

## Grid or epochs

![Figure 5. Validation IoU by epoch for the four UNet runs, and the loss of the two owner split runs.](figures/model_training_curves.png)

Two things changed at once, the grid and the number of epochs. After 10 epochs the 256 px run was at 0.258 on validation, where the 128 px run ended at 0.212. At that point the 256 px run was still on the high part of its cosine schedule, so the two are not the same training. From epoch 28 to epoch 30 its validation IoU moved by only 0.0002, but the cosine schedule had taken the learning rate close to zero by then, so the flat end does not show what a longer run would add. I did not train a 128 px model for 30 epochs, so I cannot say how much of the gain of 0.086 the grid alone gives.

## Context

Channel 5 holds the human copper of every other net, which a router does not have. I scored both owner split UNets again with that channel set to zero, which is what a router has for its first net.

| Model | Other nets' copper | 96 test boards | 72 other boards | All 168 |
|---|---|---|---|---|
| UNet, 128 px | as stored | 0.177 | 0.203 | 0.191 |
| UNet, 128 px | emptied | 0.133 | 0.161 | 0.148 |
| UNet, 256 px | as stored | 0.213 | 0.281 | 0.250 |
| UNet, 256 px | emptied | 0.088 | 0.123 | 0.106 |

The 128 px model keeps three quarters of its test score. The 256 px model keeps two fifths of it and ends level with the distance heuristic, which scores 0.084 on the test boards. Without the channel the 128 px model is still 1.5 times the heuristic of its size, 0.133 against 0.089, and the 256 px model is not. So its lead is there only when the copper of the other nets is in the input. On all 168 boards the 256 px model keeps a little more, 0.106 against 0.083 for the heuristic.

![Figure 6. The owner split UNets with the copper of the other nets as stored and emptied. The dashed line is the distance heuristic at the same size.](figures/model_context.png)

The random split UNets behave the same way. Emptied, they score 0.152 on the test boards at 128 px and 0.092 at 256 px.

An empty channel is an input neither model saw in training, because every board in the training pool has at least four nets with copper of their own. So this measures how each model behaves at the start of routing. It does not measure how much information the channel holds.

## Guided routing with the 256 px models

The protocol is the one of [router guidance](router-guidance.md): the same 256 px grid, boards, arms and rule for lambda. The only change is the cost map. p comes from the 256 px model at 256 px, with no pooling and no stretching, and the heuristic uses tau 4 again. The rule picked lambda 1, 4 and 16 for heuristic, UNet and oracle without the halo and 4, 8 and 4 with it. The none, oracle and empty board rows do not depend on the model, and they match the first run board by board.

Stored order, all 168 held out boards, of 2,670 nets. Overlap is the percent of routed cells on the human copper of the same net and layer. 128 px and 256 px name the size the cost map is computed at.

| Halo | Arm | Nets, 128 px | Nets, 256 px | Vias, 128 px | Vias, 256 px | Overlap, 128 px | Overlap, 256 px |
|---|---|---|---|---|---|---|---|
| 0 | none | 2,625 | 2,625 | 2,082 | 2,082 | 6.2 | 6.2 |
| 0 | heuristic | 2,627 | 2,628 | 2,297 | 2,190 | 6.1 | 5.9 |
| 0 | UNet | 2,638 | 2,624 | 2,539 | 3,147 | 10.7 | 10.0 |
| 0 | oracle | 2,636 | 2,636 | 2,353 | 2,353 | 88.6 | 88.6 |
| 1 | none | 2,513 | 2,513 | 2,010 | 2,010 | 6.2 | 6.2 |
| 1 | heuristic | 2,510 | 2,515 | 2,141 | 2,150 | 6.0 | 5.9 |
| 1 | UNet | 2,527 | 2,497 | 2,367 | 3,010 | 10.7 | 9.6 |
| 1 | oracle | 2,549 | 2,549 | 2,083 | 2,083 | 80.5 | 80.5 |

Shortest first with the 256 px cost maps, of 2,670 nets: none 2,651, heuristic 2,642, UNet 2,644, oracle 2,652 without the halo and 2,541, 2,536, 2,538, 2,561 with it. On the 96 test boards in stored order every guided arm completes all 813 nets without the halo, against 811 unguided. With the halo it is 797 unguided, 797 heuristic, 796 UNet, 794 for the random split UNet and 810 oracle.

![Figure 7. The router with cost maps from both sizes, stored order, all 168 held out boards.](figures/route_guide_resolution.png)

Boards better or worse than unguided by nets completed with the 256 px UNet cost map, 165 distinct boards, exact two sided sign test:

| Halo | Order | Better | Worse | Same | p | Nets against unguided, 165 boards |
|---|---|---|---|---|---|---|
| 0 | stored | 3 | 2 | 160 | 1.0 | 1 fewer |
| 0 | shortest | 0 | 4 | 161 | 0.125 | 7 fewer |
| 1 | stored | 7 | 13 | 145 | 0.26 | 12 fewer |
| 1 | shortest | 6 | 8 | 151 | 0.79 | 3 fewer |

The last column counts nets on these 165 boards. Three pairs of held out boards are copies of each other, so each pair counts once. On all 168 boards the halo 1 stored difference is 16 fewer, as in the table above, and the other three differences are the same.

Nothing separates the UNet from the unguided router, and the sign is now the other way: it ends below unguided in all four halo and order settings, where the 128 px cost map ended above it in three. The oracle beats the 256 px UNet with the halo in stored order, 16 boards better and 3 worse, p 0.004, 49 nets on the same 165 boards and 52 on all 168.

The validation boards agree. Over the five lambdas the 256 px UNet completes 1,752 to 1,761 of 1,782 nets without the halo, against 1,759 unguided, where the 128 px cost map had 1,769 to 1,774. Its vias run from 1,725 to 2,997 against 1,360 unguided.

The cost is higher than before. The 256 px UNet places 50 to 85 percent more vias than the unguided router in the four halo and order settings. The 128 px cost map placed 18 to 35 percent more. The routes of the 256 px UNet are also longer. Without the halo in stored order they come to 0.81 of the human length, against 0.76 unguided.

## Single net

Each net alone against the human copper of the other nets, no halo: every arm completes the same 2,408 of 2,670 nets. Overlap is 16.8 percent unguided, 17.4 heuristic, 30.4 UNet and 79.8 oracle. With the 128 px cost map the UNet had 23.0. The UNet is above unguided on 151 of 165 boards, up from 124, with 721 vias against 404.

![Figure 8. Overlap with the human copper, 96 test boards, no halo, cost maps computed at 256 px.](figures/route_overlap_model_256.png)

Figure 8 shows the test boards only. In the single net setting the overlap is 13.5, 14.3, 29.7 and 90.4 percent for none, heuristic, UNet and oracle, and 30.9 for the random split UNet. On the full board in stored order the same four arms have 5.6, 5.5, 10.7 and 95.0.

## What it means

With the context as stored, the 256 px model scores higher on every pixel measure I have, and the single net setting shows that the router follows it. With the human copper of the other nets in place, close to a third of the routed cells land on the human track, against 16.8 percent unguided. On the full board its lead over the 128 px cost map does not carry over. Overlap is 10.0 percent against 6.2 unguided and 10.7 with the 128 px cost map, completion does not move, and the routes take more vias and more length.

The context test gives a reason that fits. The 256 px model does its best work when the human copper of the other nets is in the input, and a router never has that. In the single net setting that copper is in place and the model leads. On the full board the channel holds only what the router has laid so far, and with the channel empty the model loses most of its lead over the distance heuristic. It scores 0.088 against 0.084 on the test boards and 0.106 against 0.083 on all 168. The single net setting also differs in its obstacles, because the human copper of the other nets blocks the router there too. I did not test this directly, for example by training with part of the context hidden, so it is an explanation that fits the numbers and not a shown cause. It also cannot explain the tie alone. The 128 px model depends less on that input and tied too, and the oracle needs no context and added at most 36 nets.

So a better pixel score did not make a better router here. The first run ended a few nets above unguided in three of its four settings, and this run ends a few nets below in all four. No test separates either from unguided, so I cannot claim that the model helps the router complete nets.

## Commands

```
.venv/bin/python scripts/train_unet.py --split owner --size 256 --epochs 30 --amp --workers 4 --out data/models/unet_owner_256 --eval-held-out
.venv/bin/python scripts/baselines.py --split owner --size 256 --out data/models/baselines_owner_256 --eval-held-out
.venv/bin/python scripts/score_held_out.py --size 256
.venv/bin/python scripts/route_grid.py --phase arms --grid 256 --halo 0 --model-grid 256 --heuristic-tau 4 --model data/models/unet_owner_256/model.pt --second-model data/models/unet_random_256/model.pt --results-dir data/results_model_grid_256
.venv/bin/python scripts/route_grid.py --phase arms-summary --grid 256 --results-dir data/results_model_grid_256 --doc-results-dir docs/results/model_grid_256 --second-model data/models/unet_random_256/model.pt --figure --figure-path docs/figures/route_overlap_model_256.png
.venv/bin/python scripts/plot_models.py
```

The first two run once per split, the third once per size, with `--size 128` for the 128 px rows, and the routing command once per halo. The first four need the local rasters and models. The fifth reads the local run files, and the summary can also be rebuilt from the tracked CSV alone. `plot_models.py` reads only tracked files.
