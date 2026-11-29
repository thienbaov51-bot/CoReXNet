# CoReXNet Reproducibility Repository

Official implementation and preprocessed benchmark datasets for **CoReXNet: Multivariate Time Series Forecasting via Common Response Reconstruction and Exchange**.

## Quick start

Reference environment: Python 3.12.3, PyTorch 2.8.0 with CUDA 12.8 and NumPy 1.26.4. Training uses a CUDA GPU.

```bash
git clone https://github.com/thienbaov51-bot/CoReXNet.git
cd CoReXNet
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python download_data.py
python run.py --dataset PEMS04 --horizon 96 --seed 2026
```

The command trains CoReXNet, selects the checkpoint by validation MSE and evaluates it on the test set. Checkpoints, configurations and metrics are saved in `runs/`.

## Data

[Download prepared benchmark datasets](https://github.com/thienbaov51-bot/CoReXNet/releases/tag/data-v1.1.0) · [Data format and splits](data/README.md)

One archive contains ready-to-use arrays, training normalization statistics, chronological splits and forecasting indices for Electricity, PEMS03, PEMS04, PEMS07, PEMS08, Solar and AEMO5. `python download_data.py` verifies and installs these files in `data/processed/`.

## Experiments

- Input length: 96
- Forecast horizons: 96, 192, 336, 720
- Random seeds: 2026, 2027, 2028
- Settings: `configs/corexnet.json` and `configs/baselines.json`
- Model and training code: `original_core/`
- Ablation experiments: [ablations/](ablations/README.md)
- Reported per-seed results: `results/`

Run three seeds for one setting with:

```bash
python reproduce.py --datasets PEMS07 --horizons 96 --seeds 2026 2027 2028
```

`python reproduce.py` runs all 84 CoReXNet settings. Add `--dry-run` to inspect the commands. `python smoke_test.py` checks the model on CPU, and `python run.py --dataset PEMS07 --check-data` checks the prepared inputs. [Dataset and baseline sources](THIRD_PARTY_NOTICES.md).

## Results

[Main experimental results](results/main_results.docx) · [Three-seed summary statistics](results/main_mean_sd.csv) · [Per-seed test metrics](results/main_all_seed_raw.csv)

The main results cover seven datasets, eight models and four horizons, with 224 three-seed settings and 672 per-seed test records. [PEMS07 results](results/pems07_mean_sd.csv).
