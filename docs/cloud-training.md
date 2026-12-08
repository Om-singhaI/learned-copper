# Training at 256 px on a free cloud GPU

Written November 5, 2026. At 128 px the laptop needs about 23 minutes per epoch, so the 256 px runs go to Kaggle first and Colab second.

## The bundle

`.venv/bin/python scripts/make_raster_bundle.py --tag 2026-11-05` writes `data/bundles/learned-copper-rasters-2026-11-05.tar.gz` with the 645 rasters, the two split files and a README with the terms, and prints size and sha256; the November 5 bundle is 50.2 MB. The rasters derive from PCBench boards through the Freerouting mirror, so the bundle is never committed or published, and the Kaggle dataset and notebook stay private.

## Kaggle

1. Datasets, New Dataset: upload the archive and keep it private. Kaggle may unpack it on upload; the notebook accepts both forms.
2. Code, New Notebook, File, Import Notebook: upload `notebooks/kaggle_train_unet.ipynb`. The notebook clones the public repository at main, so any change to `train_unet.py` must be committed and pushed before the run.
3. Side panel: Add Input, pick the dataset; Accelerator GPU T4 x2 (the script uses one GPU; Kaggle no longer offers the P100 this note first named); Internet on.
4. Check the settings cell (`EPOCHS` 30, `WORKERS` 4, `RUN_OWNER` true, `RUN_RANDOM` false), then Save Version, Save & Run All. A saved version runs unattended for up to 12 hours.
5. The finished version's Output tab holds `models/unet_owner_256/` and `unet_256_outputs.zip`; download the zip and keep the version so its output can feed the next one.
6. The random split is a second version with `RUN_OWNER` false and `RUN_RANDOM` true.

## Colab

Put the archive in `MyDrive/learned-copper/`, upload the notebook, choose a T4 runtime and run all cells. The settings cell detects Colab, mounts Drive and writes the models to `MyDrive/learned-copper/models/`, so checkpoints survive a disconnect. Free sessions are shorter and end without warning; the settings cell gives them a lower time limit.

## Resuming after a disconnect

`train_unet.py` writes `last.pt` after every epoch (model, optimizer, scheduler, epoch, best metric, RNG state) and rewrites `metrics.json` at the same time, so a dead session loses at most one epoch. The notebook always passes `--resume`: an existing `last.pt` continues the run with the cosine schedule at the same step, otherwise the run starts fresh. A new Kaggle version starts empty, so attach the previous version's output (Add Input, Your Work) and the runner cell copies `last.pt` from it. `--time-limit-minutes` stops the script after the last epoch that fits, so the final evaluation and the zip cell still run inside the session. On the laptop, a 40 epoch fixture run stopped after epoch 9 and resumed matched the uninterrupted run exactly.

## Time and budget

Epochs 2 to 10 of the 128 px owner run on the laptop took 1,345 to 1,431 seconds each over 12,961 training samples. At 256 px each sample has four times the pixels, so roughly 90 minutes per epoch on the laptop. A T4 runs these convolutions several times faster than the M3 GPU in float32 and faster again with float16 autocast (`--amp`). If the T4 is four times faster, an epoch is about 23 minutes in float32 and perhaps 10 to 15 with autocast. These were estimates; the measured times are in the last section. Kaggle allows 30 GPU hours per week. One 12 hour session per split uses 24 of them; at 15 minutes per epoch, 30 epochs fit in one session with time left for the held out evaluation.

## Workers and memory

`--workers 4` forks four loader processes on Linux, one per CPU core of a Kaggle session, each with its own board cache. At 256 px over all boards the cache holds four boards per process, so memory stays small and a miss costs an npz load of about 6 ms. On macOS workers are spawned instead, so `--workers 0` stays the laptop default.

## What the notebook guards against

* It stops at once when the session has no GPU, so a wrong accelerator setting does not burn hours on a CPU.
* The clone and the extracted rasters live under `/tmp` on Kaggle, outside the folder that is saved as output, so the rasters never end up in a saved version.
* A run that fails is written to a list and printed at the end. The summary and zip cell still runs, so the files of a run that did finish are kept.
* A training loss that is not a number stops the run, and the best model saved before it is scored.
* The trainer is terminated 40 minutes after the time limit. Kaggle kills a session at 12 hours and a killed session saves nothing.

## The runs of December 3, 2026

Both splits ran on Kaggle with the T4 x2 accelerator, mixed precision and four workers. A first trial on 60 boards (`EXTRA_ARGS` with `--limit-boards 60`) checked the whole path, including a resume on the GPU, before the full runs.

| Split | Seconds per epoch | 30 epochs | Session | Best epoch |
|---|---|---|---|---|
| Repository | 236 to 249 | 120 minutes | 123 minutes | 30 |
| Random | 239 to 254 | 121 minutes | 124 minutes | 30 |

That is about a sixth of the 23 minutes per epoch the laptop needs at 128 px, on four times the pixels. The two sessions used a little over four of the 30 GPU hours Kaggle allows per week, so neither needed a resume. The results are in [training at 256 px](training-at-256.md).

