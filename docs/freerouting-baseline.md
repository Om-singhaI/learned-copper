# Freerouting baseline on the test boards

Full run of 5 November 2026: all 119 PCBWorld test boards, three attempts each, 357 attempts. Numbers: `docs/results/freerouting_test_report.json`.

## Protocol

The problem is the mirror's unrouted.dsn: the human board with every track, via and copper zone removed. Freerouting 2.1.0 (jar built 12 April 2025) runs headless under a 600 second cap. It has no seed, so I route each board three times: attempt 1 is the single shot number and best of three is the closest I have to PCBWorld's five attempts.

I import each session into unrouted.kicad_pcb, which means pcbnew loads the board and saves it again. Then `scripts/metrics.py` refills the zones and runs the design rule check of KiCad 10.0.4. Complete means zero unconnected items. The clean pass adds zero error severity violations on the copper whitelist of `scripts/drc_batch.py`. The human raw.kicad_pcb gets the same load, save and check.

The clean set is the 97 test boards whose human board passes `scripts/filter_boards.py`: fully connected after refill, valid outline, no shorts, crossing tracks or clearance errors. I chose these 97 boards because their human board passes the filter, so the human row for them is complete by construction. The rows for all 119 boards do not have that bias.

## Results

Best of three takes the best attempt under its own column's definition; an attempt with no session fails every column.

| Boards and row | Complete | Clean pass | Clean pass, no edge rule | Routing clean pass | Routing clean pass, no edge rule |
|---|---|---|---|---|---|
| 97 clean, attempt 1 | 84 | 45 | 70 | 68 | 80 |
| 97 clean, best of three | 89 | 50 | 75 | 73 | 85 |
| 97 clean, every attempt | 77 | 35 | 64 | 56 | 74 |
| 97 clean, human reference | 97 | 36 | 67 | 69 | 96 |
| All 119, attempt 1 | 99 | 54 | 82 | 79 | 93 |
| All 119, best of three | 108 | 62 | 90 | 88 | 103 |
| All 119, every attempt | 92 | 43 | 75 | 65 | 86 |
| All 119, human reference | 105 | 38 | 70 | 74 | 103 |

The batch summary scored the human boards as they are in the mirror, without the load and save. Scored that way, the last row has 36 and 68 in the two clean pass columns instead of 38 and 70, because two boards fail only on outline errors that the save removes.

## A ceiling set before routing

Routing is not the main reason the clean pass is low. I checked every unrouted board after the same load and save: 35 of the 97 clean boards carry copper errors before any track exists, so 62 is the ceiling for any router. 27 have pads or copper text inside KiCad's default 0.5 mm copper to edge clearance (130 errors), 10 have pads under the default 0.1 mm annular width (50 errors) and one has 2 holes under its own 0.508 mm minimum; three boards carry two types. No board file holds an edge or annular setting. In all 349 scored attempts the errors with no track or via are exactly the unrouted board's.

Attempt 1 on the clean set has 275 copper errors: 182 present before routing and 93 that involve a track or a via (77 edge clearance, 9 clearance, 5 shorts, 1 annular width, 1 hole clearance). The DSN files carry no edge rule, so Freerouting never sees it.

From here on I report the routing clean pass: complete, and zero copper errors that involve a track or a via. I give it with and without `copper_edge_clearance`, and on the passable boards, whose unrouted board has no copper error: 45, 50 and 35 of the 62 in the clean set. With zones counted as routed copper the human boards score 54 and 76 of 97, not 69 and 96.

## Against PCBWorld

PCBWorld reports a Freerouting clean pass of 0.80 on its 99 easy boards and 0.78 on its 10 medium boards at five attempts, under a KiCad 9 engine with patched severities. The 0.78 is not a whole number of 10 boards, so either a board is left out or the rate is taken over attempts. I did not check which. Only the board lists are the same, and I do not know their Freerouting build, so I quote their numbers and claim no reproduction.

On the 99 easy boards best of three gives 55 (0.56) under the original clean pass, 81 (0.82) without the edge rule, 77 (0.78) as routing clean pass, 89 (0.90) with both, and 55 of the 64 passable boards (0.86; 52 of 61 without the load and save). On the 10 medium boards: 4, 5, 7, 8 and 4 of 6. I only get close to 0.80 when I leave out the errors that were on the board before routing. Maybe their check leaves them out too. The KiCad engine, the severities or the way the five attempts are counted could also explain the gap. I did not test any of these.

## Caveats

* This old build ignores the pass limit without its GUI: 51 of 357 attempts ran past the requested 20 passes and 23 reached 999. 8 attempts on 4 boards hit the cap and left no session.
* Zones are removed from the problem, so 69 of the 97 human boards are not like for like. Where attempt 1 completed, median length is 0.975 of human with 26 vias against 36 on 26 of the 28 boards without zones, and 1.041 with 152 against 514 on 84 of all 97.
* In 39 of 349 scored attempts the session differs from the report Freerouting printed when it stopped (track length by more than 0.01 mm, or via count), including all 14 that Freerouting called complete and KiCad found open.
* The median runtime is 4.1 seconds per attempt. The laptop slept during the run (7 attempts read longer than the cap without being killed), so ignore mean, max and total under `freerouting_runtime_s` in the summary file and the `fr_runtime_total_s` column.
* One note outside this run: the Uart programmer board from the Sprint 1 smoke test, which is not a test board, exported a DSN only after three logo footprints sharing the reference G*** were renamed.

## Regenerating the numbers

```
.venv/bin/python scripts/freerouting_batch.py --repeats 3          # the run itself, not repeated for this report
.venv/bin/python scripts/freerouting_batch.py --compare-mirror     # mirror block of the summary
.venv/bin/python scripts/freerouting_report.py                     # rebuilds docs/results/ from data/, about ten minutes the first time
.venv/bin/python scripts/freerouting_report.py --from-tracked      # rebuilds the report from docs/results/ alone
```
