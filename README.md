# Wind Power Forecasting with Chronos-2 and LoRA / QLoRA

ELG5255, Group 17.

This project fine-tunes [Chronos-2](https://huggingface.co/amazon/chronos-2), a pretrained time-series
model, with LoRA or QLoRA to predict the active power of a wind turbine. The results are compared with:

> Karaman, Ö.A. *Prediction of Wind Power with Machine Learning Models.* Appl. Sci. 2023, 13, 11455.
> https://doi.org/10.3390/app132011455

The paper's models are not re-implemented. Its published test results (Table 5) are stored in
`src/windfc/paper.py` and shown next to ours in the report.

## Overview

The pipeline has five steps:

1. Download the Esenköy SCADA data (Kaggle) and MERRA-2 weather (NASA POWER).
2. Prepare it: kNN imputation, hourly samples and cleaning rules.
3. Score Chronos-2 zero-shot, plus two simple baselines (persistence and the turbine power curve).
4. Fine-tune Chronos-2 with LoRA or QLoRA and score it on the same test months.
5. Write tables and figures, including the comparison with the paper.

The split is chronological: train Jan–Aug, validation Sep–Oct, test Nov–Dec. Three input variants are
compared (`univariate`, `past_covariates`, `paper_inputs`), each at 1 and 24 hours ahead. Metrics are
MAE, MSE, RMSE and R². The code runs on Apple Silicon (MPS), NVIDIA GPUs (CUDA) and CPU.

## Setup

Requires Python 3.10–3.14 and git. The setup script creates a virtual environment in the repo and installs
the right PyTorch build for the machine.

macOS (zsh):

```bash
./setup_env.zsh --download
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_env.ps1 -Download
```

Windows (cmd.exe):

```bat
setup_env.bat --download
```

`--download` (`-Download` in PowerShell) also fetches the dataset. Other options: `--recreate`, `--cpu`,
`--cuda cu128`, `--python python3.13`. To install manually, install PyTorch, then run
`pip install -e ".[dev]"` (add `,qlora` on an NVIDIA machine).

## Run

Quick check on synthetic data (a few minutes, no download needed):

```bash
./run_pipeline.zsh --config configs/smoke.yaml
```

Full pipeline (download, prepare, zero-shot, fine-tune, report):

```bash
./run_pipeline.zsh
```

On Windows use `run_pipeline.ps1` or `run_pipeline.bat` instead. Options:

```bash
./run_pipeline.zsh --skip download           # data is already in data/raw
./run_pipeline.zsh --only finetune report    # run only these stages
./run_pipeline.zsh --method qlora            # QLoRA instead of LoRA (NVIDIA GPU only)
./run_pipeline.zsh --no-grid                 # one training run per variant (faster)
```

Results are written to `results/` (`metrics.csv`, `tables/`, `figures/`). Trained adapters go to
`checkpoints/`.

### Individual steps

Activate the environment first (`source venvMac/bin/activate` on macOS, `.\venvWin\Scripts\Activate.ps1`
on Windows PowerShell), then:

```bash
python scripts/00_download_data.py       # data/raw/
python scripts/01_prepare_data.py        # data/processed/hourly_clean.parquet
python scripts/02_zero_shot.py           # baselines and Chronos-2 zero-shot
python scripts/03_finetune.py            # LoRA fine-tuning and test scores
python scripts/04_make_report.py         # tables and figures
```

Fine-tuning options:

```bash
python scripts/03_finetune.py --method qlora
python scripts/03_finetune.py --variants paper_inputs
python scripts/03_finetune.py --no-grid --set finetune.num_steps=300
python scripts/03_finetune.py --eval-only      # re-score saved adapters without training
```

### Data

If the automatic download fails, place these two files in `data/raw/`:

* `T1.csv` from the Kaggle dataset [`berkerisen/wind-turbine-scada-dataset`](https://www.kaggle.com/datasets/berkerisen/wind-turbine-scada-dataset)
* `weather_merra2_2018.csv` from the [NASA POWER](https://power.larc.nasa.gov) hourly API
  (40.58545 N, 28.99035 E, year 2018)

`python scripts/00_download_data.py` downloads both. `--only scada|weather`, `--force` and `--synthetic`
are available.

## Tests

```bash
pytest -m "not slow"     # fast suite, no downloads
pytest -m slow           # downloads Chronos-2 and trains for a few steps
ruff check .
```

## Cleanup

```bash
./cleanup.zsh --dry-run --all      # show what would be removed
./cleanup.zsh --results --checkpoints
```

Without options it removes only caches and temporary files. Other options: `--data`, `--raw-data`,
`--hf-cache`, `--pip-cache`, `--venv`, `--gpu-kill`, `--all`. Windows has `cleanup.ps1` and `cleanup.bat`.

## Layout

```
configs/    default.yaml (experiment), smoke.yaml (fast check)
scripts/    pipeline steps 00-04, run_all.py, check_env.py, gpu_cleanup.py
src/windfc/ data, splits, Chronos-2 inference and fine-tuning, metrics, report
tests/      pytest suite
results/    metrics, tables, figures
```
