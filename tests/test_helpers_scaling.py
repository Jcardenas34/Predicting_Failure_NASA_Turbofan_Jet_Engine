"""Happy-path tests for the scaler persistence helpers.

Everything is written under pytest's `tmp_path`, so the committed
`scalars/scalar_FD001.pkl` is never read or overwritten by these tests.
"""

import numpy as np
from sklearn.preprocessing import StandardScaler

from predicting_failure.helpers import load_scaling_object, persistify_scaling_object

SCALER_NAME = "scalar_test.pkl"


def test_persistify_writes_file(fitted_scaler, tmp_path):
    saved_path = persistify_scaling_object(fitted_scaler, SCALER_NAME, output_dir=tmp_path)

    assert saved_path == tmp_path / SCALER_NAME
    assert saved_path.is_file()
    assert saved_path.stat().st_size > 0


def test_persistify_creates_missing_directory(fitted_scaler, tmp_path):
    nested = tmp_path / "does" / "not" / "exist"
    assert not nested.exists()

    saved_path = persistify_scaling_object(fitted_scaler, SCALER_NAME, output_dir=nested)

    assert nested.is_dir()
    assert saved_path.is_file()


def test_persistify_default_dir(fitted_scaler, tmp_path, monkeypatch):
    """With no output_dir, the scaler lands in ./scalars relative to the CWD."""
    monkeypatch.chdir(tmp_path)

    saved_path = persistify_scaling_object(fitted_scaler, SCALER_NAME)

    assert (tmp_path / "scalars" / SCALER_NAME).is_file()
    assert saved_path.name == SCALER_NAME


def test_load_returns_standardscaler(fitted_scaler, tmp_path):
    saved_path = persistify_scaling_object(fitted_scaler, SCALER_NAME, output_dir=tmp_path)

    loaded = load_scaling_object(str(saved_path))

    assert isinstance(loaded, StandardScaler)


def test_roundtrip_preserves_fitted_state(fitted_scaler, tmp_path):
    saved_path = persistify_scaling_object(fitted_scaler, SCALER_NAME, output_dir=tmp_path)

    loaded = load_scaling_object(str(saved_path))

    assert loaded.n_features_in_ == fitted_scaler.n_features_in_
    np.testing.assert_allclose(loaded.mean_, fitted_scaler.mean_)
    np.testing.assert_allclose(loaded.var_, fitted_scaler.var_)
    np.testing.assert_allclose(loaded.scale_, fitted_scaler.scale_)


def test_roundtrip_transform_is_identical(fitted_scaler, sample_features, tmp_path):
    """The property that actually matters downstream.

    `load_eval_data_singleRUL` scales test data with the reloaded scaler, so the
    reloaded object must transform identically to the one fitted during training.
    """
    saved_path = persistify_scaling_object(fitted_scaler, SCALER_NAME, output_dir=tmp_path)

    loaded = load_scaling_object(str(saved_path))

    np.testing.assert_allclose(
        loaded.transform(sample_features),
        fitted_scaler.transform(sample_features),
    )
