import importlib
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "examples"))


def _env_flag(name):
    """True when the environment variable is 1, true, yes or on (any letter case)."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


@pytest.fixture(scope="session")
def po():
    """The pyomp package, or a skip when the native extension is not built (maturin develop -m pyomp/Cargo.toml).

    With OMP_REQUIRE_PYOMP_NATIVE=1 (set in CI and wheel verification) a missing extension fails the tests instead of
    skipping them, so a build that silently loses the extension cannot leave the suite green.
    """
    reason = "the native extension pyomp._native is not built"
    if _env_flag("OMP_REQUIRE_PYOMP_NATIVE"):
        try:
            importlib.import_module("pyomp._native")
        except ImportError as e:
            pytest.fail(f"{reason}, but OMP_REQUIRE_PYOMP_NATIVE is set ({e})", pytrace=False)
    else:
        pytest.importorskip("pyomp._native", reason=reason)
    import pyomp

    return pyomp
