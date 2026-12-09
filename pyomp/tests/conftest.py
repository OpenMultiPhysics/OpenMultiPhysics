import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "examples"))


@pytest.fixture(scope="session")
def po():
    """The pyomp package, or a skip when the native extension is not built (maturin develop -m pyomp/Cargo.toml)."""
    pytest.importorskip("pyomp._native", reason="the native extension pyomp._native is not built")
    import pyomp

    return pyomp
