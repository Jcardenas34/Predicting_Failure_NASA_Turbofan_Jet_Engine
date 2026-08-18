import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

# A realistic feature-column count for the scaler. The exact width depends on
# which FD00x file produced the HDF5, so this is representative, not pinned.
N_FEATURES = 24


@pytest.fixture
def sample_features() -> np.ndarray:
    """Synthetic sensor-like features with a non-trivial mean and spread.

    Seeded so the fitted scaler's mean_/scale_ are identical on every run,
    which keeps the assertions deterministic in CI.
    """
    rng = np.random.default_rng(0)
    return rng.normal(loc=50.0, scale=10.0, size=(200, N_FEATURES))


@pytest.fixture
def fitted_scaler(sample_features: np.ndarray) -> StandardScaler:
    """A StandardScaler already fitted on `sample_features`."""
    return StandardScaler().fit(sample_features)
