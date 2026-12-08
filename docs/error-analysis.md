# Error analysis of the copper predictor

The midway report gives one IoU per model. Here I split it by net and board and measure how much depends on context a router lacks.

## What I measured

I ran both UNets, LightGBM at its tuned thresholds and the distance heuristic on the 168 held out boards at 128 px. I keep pixel counts per net and sum them per slice; over all 2,703 nets they match the tracked held out files exactly.

| Boards | Nets | UNet, owner split | UNet, random split | LightGBM | Heuristic |
|---|---|---|---|---|---|
| 96 test boards | 821 | 0.177 | 0.185 | 0.084 | 0.089 |
| 72 other boards | 1,882 | 0.203 | 0.203 | 0.118 | 0.089 |
| All 168 | 2,703 | 0.191 | 0.195 | 0.104 | 0.089 |

IoU is on copper pixels, both layers. Over all 168 boards the owner split UNet scores 0.229 on the front, 0.139 on the back and 0.247 with layers merged, so placement is a larger error than layer choice.

Neither UNet trained on these boards, so a gap here is not leakage. The random split model leads on the test boards by 0.008 (board bootstrap 95 percent interval 0.002 to 0.013), and by 0.019 with empty context (0.152 against 0.133, interval 0.009 to 0.030). On the other boards both intervals include zero.

## Where it works

![Figure 1. IoU by net span, all 168 held out boards.](figures/error_by_net_span.png)

| Net span | Nets | IoU | Precision | Recall |
|---|---|---|---|---|
| Under 10 mm | 521 | 0.327 | 0.408 | 0.621 |
| 10 to 15 mm | 494 | 0.231 | 0.358 | 0.396 |
| 15 to 25 mm | 613 | 0.215 | 0.380 | 0.331 |
| 25 to 45 mm | 549 | 0.171 | 0.359 | 0.247 |
| 45 mm and over | 526 | 0.150 | 0.321 | 0.220 |

As at midway, short nets are predicted well and long nets are not; the UNet beats both baselines in every bucket. It never returns an empty map (0 of 2,703 nets): it draws a median of 28 to 62 cells per net whatever the span, while the human median grows from 15 to 128.5. Recall collapses while precision only slips: copper on long nets is nearly as accurate, there is just too little.

Span in grid cells separates nets more than span in mm: IoU runs from 0.405 at up to 14 cells to 0.159 at 80 or more. The test boards are small (347 of 821 nets have cells under 0.30 mm, against 186 of 1,882): a smaller share of their nets is long in mm (111 at 45 mm and over, against 415) but a larger share is long in cells (336 at 80 or more, against 416). In every mm bucket they score below the other boards (under 10 mm: 0.274 against 0.403), so the table flatters their short nets. In cell buckets the two groups differ by under 0.04.

Elsewhere IoU moves less: 0.180 to 0.217 across pad counts, 0.189 to 0.201 across cell sizes, 0.179 to 0.209 across layers used and 0.169 to 0.225 across board sizes, lowest on boards with up to 15 nets, where 558 of the 821 test nets sit. Ground nets score 0.156 (108 nets), power 0.190 (170), signals 0.200 (2,425); the first two are long (median span 48 and 42 mm against 18) and few, since zone only nets have no sample.

## Context

![Figure 2. Owner split UNet IoU with full, half and empty context.](figures/error_context.png)

In training, channel 5 held the human copper of every other net. A sequential router fills it only with what it has routed, nothing for the first net. Emptying it takes IoU from 0.177 to 0.133 on the test boards (paired drop 0.043, interval 0.033 to 0.054, 82 of 96 boards worse) and from 0.203 to 0.161 on the others; a random half of the other nets gives 0.159 and 0.185 (rebuilding the whole channel the same way moves IoU by under 0.001). Longer nets lose IoU, most at 15 to 25 mm (0.215 to 0.153). Short nets keep their IoU (under 10 mm: 0.327 to 0.323) but get 40 percent fewer predicted cells (27,215 to 16,363), and their recall falls from 0.621 to 0.467.

About a quarter of the test board number comes from context the router lacks at the start.

## Calibration

The observed copper rate rises with every bin of p, so the ranking is right, but p is not a probability: from 0.2 to 0.9 the rate moves only from 0.17 to 0.25, and the top bin (mean p 0.98) has 0.41. Cells with p under 0.1 hold 65.7 percent of all human copper.

## Next

Train with context dropout (a random share of the other nets per sample, none to all) and recalibrate p on the validation boards before it becomes a cost.

Not measured: context made of the router's own copper and LightGBM under a changed context. Everything here is the 128 px model. At 256 px I repeated only the empty context test, which is in [training at 256 px](training-at-256.md).

## Reproduce

```
.venv/bin/python scripts/error_analysis.py --no-cache
```

Numbers: `docs/results/error_analysis.json` and `error_analysis_slices.csv`. Span edges are rounded quintiles of the owner split validation boards.
