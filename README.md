# CoReXNet

Code and data for **CoReXNet: Multivariate Time Series Forecasting via Common Response Reconstruction and Exchange**.

## Quick start

Python 3.10+ and CUDA-enabled PyTorch are required for training.

```bash
pip install -r requirements.txt
python download_data.py
python run.py --dataset PEMS04 --horizon 96 --seed 2026
```

The command trains CoReXNet, selects the checkpoint by validation MSE and evaluates it on the test set. Checkpoints and results are saved in `runs/`.

## Data

[Download all seven preprocessed datasets](https://github.com/thienbaov51-bot/CoReXNet/releases/tag/data-v1.1.0) · [Data format and splits](data/README.md)

The archive includes standardized arrays, normalization statistics, chronological splits and forecasting indices for Electricity, PEMS03, PEMS04, PEMS07, PEMS08, Solar and AEMO5.

## Experiments

- Input length: 96
- Forecast horizons: 96, 192, 336, 720
- Random seeds: 2026, 2027, 2028
- Settings: `configs/corexnet.json` and `configs/baselines.json`
- Model and training code: `original_core/`
- Ablation experiments: [ablations/](ablations/README.md)
- Reported per-seed results: `results/`

To run PEMS07, use `python run.py --dataset PEMS07 --horizon 96 --seed 2026`. Change `--horizon` and `--seed` for the other settings. [Dataset and baseline sources](THIRD_PARTY_NOTICES.md).

## Results

[Main table Word](results/main_results.docx) · [Three-seed means and standard deviations](results/main_mean_sd.csv) · [Per-seed test results](results/main_all_seed_raw.csv)

The main results cover seven datasets, eight models and four horizons, with 224 three-seed settings and 672 per-seed test records. [PEMS07 results](results/pems07_mean_sd.csv).
