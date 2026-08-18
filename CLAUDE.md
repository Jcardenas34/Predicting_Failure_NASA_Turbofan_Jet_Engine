# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Predicts the **Remaining Useful Life (RUL)** of NASA turbofan jet engines using LSTM neural networks. The system processes time-series sensor data from the NASA CMAPS dataset (4 datasets: FD001–FD004) and trains models to output the number of operational cycles remaining before failure.

## Common Commands

### Installation
```bash
pip install -e .          # runtime only
pip install -e ".[dev]"   # plus pytest, pytest-cov, ruff, build, twine
```
All dependencies are declared in `pyproject.toml` (hatchling backend). There is no
`setup.py` and no `requirements.txt` — `pyproject.toml` is the single source of truth.

### Full Pipeline

**Step 1 — Preprocess raw data into HDF5:**
```bash
python scripts/create_data.py \
    --data_path CMaps/train_FD001.txt \
    --output_path data/train_engine_data.h5 \
    --n_engines 100

python scripts/create_data.py \
    --data_path CMaps/test_FD001.txt \
    --true_rul_path CMaps/RUL_FD001.txt \
    --output_path data/test_engine_data.h5 \
    --n_engines 100
```

**Step 2 — Train:**
```bash
python scripts/train_recurrent.py \
    --data_path data/train_engine_data.h5 \
    --epochs 100 \
    --n_samples -1
```
Saves checkpoints to `models/RUL_regressor_unit1_epoch_N.pth` and the fitted scaler to `scalars/scalar_FD001.pkl`.

**Step 3 — Evaluate:**
```bash
python scripts/evaluate_recurrent.py \
    --data_path data/test_engine_data.h5 \
    --model_path models/RUL_regressor_unit1_epoch_18.pth \
    --n_samples -1
```

### Tests
The automated suite is pytest-based and needs no data files or checkpoints — it
builds everything it needs in `tmp_path`:
```bash
pytest
pytest --cov=predicting_failure --cov-report=term-missing
```

Legacy standalone check scripts live in `tests/manual/` and are excluded from
collection (`norecursedirs` in `pyproject.toml`). They require large local `.h5`
datasets and a trained checkpoint, and still contain hardcoded absolute paths:
```bash
python tests/manual/test_load_data.py
python tests/manual/test_eval_data.py --data_path data/test_engine_data.h5 --model_path models/RUL_regressor_unit1_epoch_18.pth
```

### Lint
```bash
ruff check .
ruff format --check .
```

### CI
`.github/workflows/ci.yml` runs on push/PR to `main`: a `lint` job (ruff), a
`test` job across Python 3.11 and 3.12 (CPU-only torch wheel + pip cache, pytest
with coverage), and a `build` job (`python -m build` + `twine check`). Coverage is
reported as an artifact but not gated.

## Architecture

### Source Package (`src/predicting_failure/`)

| File | Responsibility |
|------|---------------|
| `data_creation.py` | Loads raw NASA CMAPS CSVs, computes RUL per cycle, creates sliding windows, saves to HDF5 |
| `helpers.py` | PyTorch `Dataset`, `DataLoader` creation, `EarlyStopping`, `StandardScaler` persistence |
| `models.py` | `Recurrent` (seq-to-seq) and `SingleRUL` (single-value, active) LSTM model classes |
| `core_train_models.py` | Training loop, evaluation, auto device selection (CUDA/MPS/CPU) |

### Data Flow

```
CMaps/train_FD001.txt (raw CSV)
    → data_creation.create_train_data()
    → data/train_engine_data.h5 — shape (N, 150, 32)
        [unit, cycle, 3 settings, 24 sensors+RUL per time step]
    → helpers.load_data()
        - Splits 80/20 train/val
        - Fits StandardScaler on train features; saved to scalars/scalar_FD001.pkl
        - Returns (train_loader, val_loader)
    → SingleRUL model: LSTM(24→128, 2-layer) → Dense(64) → Dense(32) → Dense(1) → Sigmoid×256
    → core_train_models.train_model()
    → models/RUL_regressor_unit1_epoch_N.pth
```

For evaluation, `helpers.load_eval_data_singleRUL()` reloads the saved scaler from `scalars/scalar_FD001.pkl` to transform test features identically.

### Key Design Details

- **Window size:** 150 cycles; short sequences are zero-padded at the front.
- **Features:** 24 columns (unit, cycle, 3 operational settings, 21 sensors — sensors 22–23 dropped as low quality).
- **RUL label:** Only the RUL at the final time step of each window is used as the training target.
- **Output cap:** `SingleRUL` applies `torch.sigmoid(x) * 256` to bound predictions to [0, 256] cycles.
- **Scaler persistence:** `persistify_scaling_object` / `load_scaling_object` in `helpers.py` use pickle to save/load the fitted `StandardScaler`. `persistify_scaling_object(obj, name, output_dir="./scalars")` creates `output_dir` if missing and returns the written `Path`; the default keeps the historical CWD-relative `./scalars/` behavior.
- **Training loss:** MSE; evaluation also reports L1 loss.
- **Model save path:** hardcoded in `train_recurrent.py` as `models/RUL_regressor_unit1_epoch_{epoch}.pth`.
