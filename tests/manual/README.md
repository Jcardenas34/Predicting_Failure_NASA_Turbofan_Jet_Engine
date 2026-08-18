# Manual test scripts

These are the original standalone check scripts. They are **not** part of the
automated pytest suite — they require large local `.h5` datasets and trained
`.pth` checkpoints that are not committed to the repo, so they cannot run in CI.

`norecursedirs = ["manual"]` in `pyproject.toml` keeps pytest from collecting them.

Run them directly instead:

```bash
python tests/manual/test_load_data.py
python tests/manual/test_eval_data.py \
    --data_path data/test_engine_data.h5 \
    --model_path models/RUL_regressor_unit1_epoch_18.pth
```

Note: both scripts still contain hardcoded absolute paths from a previous machine
and need editing before they will run.
