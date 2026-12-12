import numpy as np
import pytest

from ssl_doa.estimators import Localizer


@pytest.fixture(scope="session")
def loc():
    return Localizer()


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
